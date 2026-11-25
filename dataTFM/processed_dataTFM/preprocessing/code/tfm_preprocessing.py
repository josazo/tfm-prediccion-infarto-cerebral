"""Recetas de preprocesamiento y modelado del TFM de ictus.

Fuente única del código: este archivo se edita a mano y se versiona.
El notebook preprocessed_data_TFM.ipynb lo importa y, al final, copia
este archivo a dataTFM/processed_dataTFM/preprocessing/code/ y registra
su SHA-256 en el manifiesto. No se genera desde una cadena de texto.

Ninguna función ajusta objetos sobre la muestra completa: las recetas se
devuelven sin ajustar y se ajustan después dentro de cada pliegue.

1.2.0: añade métricas fuera de muestra (incluida calibración) y la
comparación pareada por pliegue externo para las preguntas 3 a 6.
1.3.0: añade el modelo nulo (referencia), la receta elastic net, las rejillas
de hiperparámetros y los umbrales ilustrativos, fijados antes de evaluar.
"""

from pathlib import Path
import copy

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.utils.validation import check_is_fitted

MODULE_VERSION = "1.3.0"

NUMERIC_VARIABLES = ["age", "avg_glucose_level", "bmi"]
CATEGORICAL_VARIABLES = [
    "gender", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "smoking_status",
]
ALL_FEATURES = NUMERIC_VARIABLES + CATEGORICAL_VARIABLES
FEATURE_SETS = {
    "all": ALL_FEATURES,
    "age_only": ["age"],
    "age_social": ["age", "ever_married", "work_type"],
    "no_social": [x for x in ALL_FEATURES if x not in ["ever_married", "work_type"]],
    "no_bmi": [x for x in ALL_FEATURES if x != "bmi"],
    "no_glucose": [x for x in ALL_FEATURES if x != "avg_glucose_level"],
    "no_smoking": [x for x in ALL_FEATURES if x != "smoking_status"],
}

# Rejillas para el bucle interno (métrica: neg_log_loss). Fijadas antes de
# cualquier evaluación externa. Recetas sin rejilla usan sus valores fijos.
HYPERPARAMETER_GRIDS = {
    "null": {},
    "logistic_median": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "logistic_elasticnet": {"model__C": [0.01, 0.1, 1.0, 10.0],
                            "model__l1_ratio": [0.25, 0.5, 0.75, 1.0]},
    "logistic_multiple": {},
    "logistic_splines": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "random_forest": {"model__min_samples_leaf": [5, 20, 50],
                      "model__max_features": ["sqrt", 0.5]},
    "boosting": {"model__learning_rate": [0.03, 0.1],
                 "model__max_iter": [100, 300],
                 "model__max_leaf_nodes": [7, 15]},
    "logistic_smotenc": {"model__C": [0.01, 0.1, 1.0, 10.0]},
}

# Catálogo de recetas: fuente única para notebooks y recipes.json.
# complexity_rank alimenta la regla de 1 error estándar; role distingue la
# referencia y la sensibilidad de los candidatos elegibles.
RECIPES = {
    "null": {"model": "null", "imputation": "median", "splines": False, "smote": False,
             "complexity_rank": 0, "role": "reference", "eligible_for_selection": False},
    "logistic_median": {"model": "logistic", "imputation": "median", "splines": False, "smote": False,
                        "complexity_rank": 1, "role": "candidate", "eligible_for_selection": True},
    "logistic_elasticnet": {"model": "elasticnet", "imputation": "median", "splines": False, "smote": False,
                            "complexity_rank": 1, "role": "candidate", "eligible_for_selection": True},
    "logistic_multiple": {"model": "logistic", "imputation": "multiple", "splines": False, "smote": False,
                          "complexity_rank": 2, "role": "candidate", "eligible_for_selection": True},
    "logistic_splines": {"model": "logistic", "imputation": "median", "splines": True, "smote": False,
                         "complexity_rank": 3, "role": "candidate", "eligible_for_selection": True},
    "random_forest": {"model": "rf", "imputation": "median", "splines": False, "smote": False,
                      "complexity_rank": 4, "role": "candidate", "eligible_for_selection": True},
    "boosting": {"model": "boosting", "imputation": "median", "splines": False, "smote": False,
                 "complexity_rank": 4, "role": "candidate", "eligible_for_selection": True},
    "logistic_smotenc": {"model": "logistic", "imputation": "median", "splines": False, "smote": True,
                         "complexity_rank": 5, "role": "sensitivity", "eligible_for_selection": False},
}
EXCLUDED_MODELS = {
    "svm_rbf": ("Sin probabilidades nativas: SVC(probability=True) añade un escalado de Platt "
                "con validación cruzada interna propia, y la métrica principal es la log-loss; "
                "menos interpretable; la planificación ya lo marcaba como opcional."),
}

# Umbrales de probabilidad ilustrativos (no clínicos). Se informan todos;
# no se elige ninguno con el test externo ni se optimiza (p. ej., Youden).
ILLUSTRATIVE_THRESHOLDS = (0.05, 0.10, 0.20)


# ---------------------------------------------------------------------------
# Imputación
# ---------------------------------------------------------------------------

def writable_numeric_copy(X):
    """Copia numérica independiente y modificable; conserva los NaN."""
    if hasattr(X, "to_numpy"):
        return X.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    return np.array(X, dtype=np.float64, copy=True)


class WritableIterativeImputer(IterativeImputer):
    """IterativeImputer que trabaja siempre sobre una copia modificable.

    Evita el error de matrices de solo lectura que aparece con algunas
    combinaciones de pandas (copy-on-write) y scikit-learn.
    """

    def fit_transform(self, X, y=None, **params):
        return super().fit_transform(writable_numeric_copy(X), y, **params)

    def transform(self, X, **params):
        return super().transform(writable_numeric_copy(X), **params)


def make_numeric_pipeline(imputation="median", scaled=False, splines=False, seed=42):
    if imputation == "median":
        imputer = SimpleImputer(strategy="median")
    elif imputation == "posterior":
        imputer = WritableIterativeImputer(
            sample_posterior=True, random_state=seed,
            max_iter=10, min_value=0, keep_empty_features=True,
        )
    else:
        raise ValueError("Usar median o posterior.")
    steps = [("impute", imputer)]
    if splines:
        steps.append(("splines", SplineTransformer(n_knots=4, degree=3, include_bias=False)))
    if scaled:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


# ---------------------------------------------------------------------------
# Recetas
# ---------------------------------------------------------------------------

def make_estimator(model="logistic", seed=42, class_weight=None):
    if model == "null":
        # Referencia: predice la prevalencia del entrenamiento para todos.
        return DummyClassifier(strategy="prior")
    if model == "elasticnet":
        # saga admite l1_ratio en (0, 1]; requiere variables escaladas.
        return LogisticRegression(
            solver="saga", C=1.0, l1_ratio=0.5, max_iter=5000,
            class_weight=class_weight, random_state=seed,
        )
    if model == "logistic":
        # l1_ratio=0.0 (número, no texto) equivale a penalización L2 pura.
        return LogisticRegression(
            C=1.0, l1_ratio=0.0, max_iter=3000,
            class_weight=class_weight, random_state=seed,
        )
    if model == "rf":
        return RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5,
            class_weight=class_weight, random_state=seed, n_jobs=1,
        )
    if model == "boosting":
        if class_weight is not None:
            raise ValueError("Esta receta de boosting no implementa class_weight.")
        return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=seed)
    raise ValueError("Modelo desconocido.")


def make_pipeline(feature_set="all", model="logistic", imputation="median",
                  splines=False, smote=False, seed=42, class_weight=None):
    if model == "null":
        if smote or splines:
            raise ValueError("El modelo nulo no admite SMOTENC ni splines.")
        return Pipeline([("model", make_estimator("null"))])
    features = FEATURE_SETS[feature_set]
    nums = [x for x in NUMERIC_VARIABLES if x in features]
    cats = [x for x in CATEGORICAL_VARIABLES if x in features]
    estimator = make_estimator(model, seed, class_weight)
    scale = model in ("logistic", "elasticnet")

    if smote and (not nums or not cats):
        raise ValueError("SMOTENC requiere variables continuas y categóricas; no usar con age_only.")
    if smote and class_weight is not None:
        raise ValueError("No combinar automáticamente sobremuestreo y ponderación de clases.")

    if not smote:
        transforms = []
        if nums:
            transforms.append((
                "numeric",
                make_numeric_pipeline(imputation, scale, splines, seed),
                nums,
            ))
        if cats:
            transforms.append((
                "nominal",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cats,
            ))
        return Pipeline([
            ("preprocess", ColumnTransformer(transforms, remainder="drop")),
            ("model", estimator),
        ])

    from imblearn.over_sampling import SMOTENC
    from imblearn.pipeline import Pipeline as ImbPipeline

    pre = ColumnTransformer([
        ("numeric", make_numeric_pipeline(imputation, True, False, seed), nums),
        ("nominal", "passthrough", cats),
    ], remainder="drop")
    n = len(nums)
    cat_positions = list(range(n, n + len(cats)))
    num_post = []
    if splines:
        num_post.append(("splines", SplineTransformer(n_knots=4, include_bias=False)))
    if scale:
        num_post.append(("scale", StandardScaler()))
    post_transforms = [
        ("numeric", Pipeline(num_post) if num_post else "passthrough", list(range(n))),
        ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_positions),
    ]
    return ImbPipeline([
        ("pre_sample", pre),
        ("smotenc", SMOTENC(categorical_features=cat_positions,
                            sampling_strategy=0.25, k_neighbors=3, random_state=seed)),
        ("post_sample", ColumnTransformer(post_transforms, remainder="drop")),
        ("model", estimator),
    ])


def make_recipe(name, feature_set="all", seed=42):
    """Receta sin ajustar a partir de su nombre en RECIPES."""
    spec = RECIPES[name]
    if spec["imputation"] == "multiple":
        return MultipleImputationClassifier(feature_set=feature_set, model=spec["model"],
                                            splines=spec["splines"], smote=spec["smote"],
                                            random_state=seed)
    return make_pipeline(feature_set=feature_set, model=spec["model"], imputation=spec["imputation"],
                         splines=spec["splines"], smote=spec["smote"], seed=seed)


class MultipleImputationClassifier(ClassifierMixin, BaseEstimator):
    """Ensamble predictivo de imputaciones posteriores; no aplica reglas de Rubin."""

    def __init__(self, feature_set="all", model="logistic", splines=False,
                 smote=False, n_imputations=5, random_state=42):
        self.feature_set = feature_set
        self.model = model
        self.splines = splines
        self.smote = smote
        self.n_imputations = n_imputations
        self.random_state = random_state

    def fit(self, X, y):
        if self.n_imputations < 2:
            raise ValueError("Se necesitan al menos dos realizaciones.")
        self.models_ = []
        for i in range(self.n_imputations):
            fitted = make_pipeline(self.feature_set, self.model, "posterior",
                                   self.splines, self.smote, seed=self.random_state + i)
            fitted.fit(X, y)
            self.models_.append(fitted)
        self.classes_ = self.models_[0].classes_
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "models_")
        # Copias: las llamadas repetidas no avanzan el RNG de los imputadores guardados.
        return np.mean([copy.deepcopy(m).predict_proba(X) for m in self.models_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------

def dataset_paths(base_dir, cohort="adult"):
    """Nombres de archivo por cohorte: única convención del proyecto."""
    folder = Path(base_dir) / "datasets" / cohort
    return {
        "eda": folder / f"{cohort}_eda_unimputed.csv",
        "X": folder / f"X_{cohort}_unimputed.csv",
        "y": folder / f"y_{cohort}.csv",
        "trace": folder / f"{cohort}_traceability.csv",
    }


def load_dataset(base_dir, cohort="adult"):
    paths = dataset_paths(base_dir, cohort)
    missing = [str(p) for k, p in paths.items() if k != "eda" and not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Faltan archivos de la cohorte {cohort}: {missing}")
    X = pd.read_csv(paths["X"])
    for col in CATEGORICAL_VARIABLES:
        if col in X:
            X[col] = X[col].astype(str)
    y = pd.read_csv(paths["y"])["stroke"].astype(int)
    trace = pd.read_csv(paths["trace"], dtype={"id": "string"})
    if len(X) != len(y) or len(y) != len(trace) or trace.id.duplicated().any():
        raise ValueError("Trazabilidad o alineación inválida.")
    assert "id" not in X and "stroke" not in X
    return X, y, trace


# ---------------------------------------------------------------------------
# Evaluación fuera de muestra y comparaciones pareadas (preguntas 3 a 6)
# ---------------------------------------------------------------------------

METRIC_DIRECTION = {
    # +1: mayor es mejor; -1: menor es mejor. Las diferencias se expresan
    # siempre como B - A; el signo de mejora depende de esta dirección.
    "log_loss": -1, "brier": -1, "roc_auc": +1, "average_precision": +1,
    "calibration_intercept": 0, "calibration_slope": 0,
}


def _logit(p, eps=1e-12):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def calibration_intercept_slope(y, p):
    """Calibración logística (Van Calster et al., BMC Med 2019;17:230).

    Pendiente: coeficiente de logit(p) en logit(P(y=1)) = a + b*logit(p).
    Intercepto (calibración en promedio): a en logit(P(y=1)) = a + logit(p),
    con logit(p) como offset. Valores ideales: intercepto 0, pendiente 1.
    """
    import statsmodels.api as sm

    y = np.asarray(y, dtype=float)
    lp = _logit(p)
    family = sm.families.Binomial()
    if np.ptp(lp) < 1e-10:
        # Predicción constante (p. ej., modelo nulo): la pendiente no está definida.
        slope = np.nan
    else:
        slope = sm.GLM(y, sm.add_constant(lp), family=family).fit().params[1]
    intercept = sm.GLM(y, np.ones((len(y), 1)), family=family, offset=lp).fit().params[0]
    return float(intercept), float(slope)


def performance_metrics(y, p):
    from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, average_precision_score

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    intercept, slope = calibration_intercept_slope(y, p)
    return {
        "n": int(len(y)), "events": int(y.sum()),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def threshold_metrics(y, p, thresholds=ILLUSTRATIVE_THRESHOLDS):
    """Sensibilidad, especificidad, VPP y VPN en umbrales FIJADOS de antemano.

    Ilustrativo: el proyecto no define un uso clínico, así que ningún umbral
    tiene justificación de daños y beneficios. VPP y VPN dependen de la
    prevalencia de la cohorte evaluada.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    rows = []
    for threshold in thresholds:
        pred = p >= threshold
        tp_, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
        fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
        rows.append({
            "threshold": threshold, "tp": tp_, "fp": fp, "fn": fn, "tn": tn,
            "positive_fraction": (tp_ + fp) / len(y),
            "sensitivity": tp_ / (tp_ + fn) if tp_ + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "ppv": tp_ / (tp_ + fp) if tp_ + fp else np.nan,
            "npv": tn / (tn + fn) if tn + fn else np.nan,
        })
    return pd.DataFrame(rows)


def outer_fold_predictions(X, y, trace, splits, pipeline_factory):
    """Probabilidades fuera de muestra del bucle externo.

    pipeline_factory: función sin argumentos que devuelve una receta nueva
    sin ajustar (p. ej. lambda: make_pipeline(feature_set='no_social')).
    Se ajusta solo con el entrenamiento externo de cada pliegue; el test
    externo no interviene en ningún ajuste.
    """
    rows = []
    for fold in splits:
        tr, te = fold["train"], fold["test"]
        model = pipeline_factory()
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict_proba(X.iloc[te])[:, 1]
        rows.append(pd.DataFrame({
            "id": trace["id"].iloc[te].to_numpy(),
            "outer_fold": fold["outer_fold"],
            "y": y.iloc[te].to_numpy(),
            "p": p,
        }))
    return pd.concat(rows, ignore_index=True)


def paired_fold_comparison(pred_a, pred_b, metrics=("log_loss", "brier", "roc_auc", "calibration_slope"),
                           n_folds=None):
    """Compara B frente a A sobre las MISMAS personas y los MISMOS pliegues.

    pred_a, pred_b: salidas de outer_fold_predictions. Se emparejan por id;
    si las cohortes difieren (pregunta 3), solo se evalúan las personas
    comunes (p. ej., los adultos). Diferencia por pliegue d_k = B - A.

    IC: t con la corrección de varianza de Nadeau y Bengio (Mach Learn
    2003;52:239-281) para validación cruzada K-fold, donde
    n_test/n_train = 1/(K-1): var = (1/K + 1/(K-1)) * s^2, gl = K-1.
    Con K=5 y una sola repetición los IC son anchos: es una limitación
    del diseño, no un error de cálculo.
    """
    from scipy import stats

    merged = pred_a.merge(pred_b, on="id", suffixes=("_a", "_b"), validate="one_to_one")
    if not (merged["y_a"] == merged["y_b"]).all():
        raise ValueError("El desenlace no coincide entre A y B para el mismo id.")
    if not (merged["outer_fold_a"] == merged["outer_fold_b"]).all():
        raise ValueError("Una misma persona está en pliegues externos distintos en A y B.")

    fold_rows = []
    for fold, part in merged.groupby("outer_fold_a"):
        m_a = performance_metrics(part["y_a"], part["p_a"])
        m_b = performance_metrics(part["y_a"], part["p_b"])
        row = {"outer_fold": int(fold), "n": m_a["n"], "events": m_a["events"]}
        for metric in metrics:
            row[f"{metric}_a"] = m_a[metric]
            row[f"{metric}_b"] = m_b[metric]
            row[f"{metric}_diff"] = m_b[metric] - m_a[metric]
        fold_rows.append(row)
    per_fold = pd.DataFrame(fold_rows)

    k = len(per_fold) if n_folds is None else n_folds
    correction = 1 / k + 1 / (k - 1)
    critical = stats.t.ppf(0.975, k - 1)
    summary_rows = []
    for metric in metrics:
        d = per_fold[f"{metric}_diff"].to_numpy()
        mean = float(d.mean())
        se = float(np.sqrt(correction * d.var(ddof=1)))
        t_stat = mean / se if se > 0 else np.nan
        summary_rows.append({
            "metric": metric,
            "mean_a": float(per_fold[f"{metric}_a"].mean()),
            "mean_b": float(per_fold[f"{metric}_b"].mean()),
            "mean_diff_b_minus_a": mean,
            "se_corrected": se,
            "ci_low": mean - critical * se,
            "ci_high": mean + critical * se,
            "p_value": float(2 * stats.t.sf(abs(t_stat), k - 1)) if np.isfinite(t_stat) else np.nan,
            "better_if": {1: "diff > 0", -1: "diff < 0", 0: "más cerca del ideal"}[METRIC_DIRECTION[metric]],
            "k_folds": k,
            "n_common": int(len(merged)),
        })
    return pd.DataFrame(summary_rows), per_fold
