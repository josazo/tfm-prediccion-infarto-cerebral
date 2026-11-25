"""Recetas y métricas de la fase 4 del TFM (exportado desde entrenamiento_modelos_TFM.ipynb).

Requiere definir PROJECT_ROOT, PREPROCESS_DIR, SPLIT_DIR, MODEL_DIR y PREDICTION_DIR antes de usar
load_cohort/run_nested_cv, o usar las funciones de recetas y métricas de forma independiente.
"""
import json
import time
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import joblib
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.proportion import proportion_confint
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

SEED = 42
ALPHA = 0.05
EPS = 1e-06
N_JOBS = 2
OUTCOME = 'stroke'
NUMERIC_VARIABLES = ['age', 'avg_glucose_level', 'bmi']
CATEGORICAL_VARIABLES = ['gender', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
ALL_FEATURES = ['age', 'avg_glucose_level', 'bmi', 'gender', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
LOWESS_DELTA = 0.002
MIN_LOGIT_SD_FOR_SLOPE = 0.05
FEATURE_SETS = {'all': ['age', 'avg_glucose_level', 'bmi', 'gender', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 'Residence_type', 'smoking_status'], 'no_social': ['age', 'avg_glucose_level', 'bmi', 'gender', 'hypertension', 'heart_disease', 'Residence_type', 'smoking_status'], 'age_only': ['age'], 'age_social': ['age', 'ever_married', 'work_type']}
MODEL_ORDER = ['null_prevalence', 'logit_spline_l2', 'elastic_net', 'random_forest', 'hist_gb']
MODEL_LABELS = {'null_prevalence': 'Nulo (prevalencia)', 'logit_spline_l2': 'Logística splines L2 (principal)', 'elastic_net': 'Elastic net', 'random_forest': 'Random forest', 'hist_gb': 'Gradient boosting (hist.)'}
PRINCIPAL = 'logit_spline_l2'
THRESHOLDS = [0.05, 0.1, 0.2]
TUNING_METRIC = 'neg_log_loss'
EXPECTED_CATEGORIES = {'gender': {'Male', 'Female'}, 'hypertension': {'1', '0'}, 'heart_disease': {'1', '0'}, 'ever_married': {'No', 'Yes'}, 'work_type': {'Never_worked', 'Self-employed', 'Govt_job', 'Private', 'children'}, 'Residence_type': {'Rural', 'Urban'}, 'smoking_status': {'smokes', 'formerly smoked', 'Unknown', 'never smoked'}}
REFERENCE_SHA256 = {'stroke.csv': '644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420', 'adult/X': 'bdb54ebd881e9560e3344e90609760b632329c26be50e11bd01d0a07abb38b6c', 'adult/y': '2e04d40c742f5c41d701f5d1add5be1cf7c94700f7ab9436bb74fb8ebc863484', 'adult/trace': '27f79d9b6a8932394828bc3e456e553919b9abe415e83b9ba1120fe46e448301', 'adult/splits': '93c812f3cea8b45a203964e448b5aae9df38c7144eef213d26d5ad470c46e2c6', 'adult/membership': 'cb88d8b3e762cdfbd4662f93eacb122a7d8e51533a295a2b0e1c72e68b7327bd', 'full/X': '5265f8cbe98061dfa10783a62ec9143f0b48cd0b83aa4d0dc0c0bc72b47407c2', 'full/y': 'cb380e557c1617cdebc5f38ef92c463e821edbd2067a8bf882eb93e830f76c3f', 'full/trace': '5aea670055388bcd2a20d43ae45293eea69291f873c10fd37f1d8aa89ccbf20c', 'full/splits': '72c4dec8503d5f544f25b927951fba18b00477b9da687806d31d50cdeab1fa3e', 'full/membership': '41536ae2f6100331316841fc7e9c88d3761d2c0e7bf936556eab633dea0b352d', 'age40/X': '989bc77e5a3d9f1e94e86de2092f466bd6ce5b0550173de51ce2245b044fc888', 'age40/y': '151e80f2fe0026f899fa2fb465b1bd30bdb08f81516c5b5a2e8f811109b310db', 'age40/trace': '97cf6e99150b7adc344dbfde19bba2b2043055331b6794ab93e94ccd6fd6fef7', 'age40/splits': 'aeff0c8f7b7f20560ab78b64e8135db7089952bc149851455d2e3feaed6a2890', 'age40/membership': '6a0fc5006d755853afb77bf907eb5b0f04f527749887139a25ee0cc50c5d4128'}
sources = []


def find_project_root(start=None):
    start = Path.cwd() if start is None else Path(start)
    for base in (start.resolve(), *start.resolve().parents):
        if (base / "dataTFM" / "stroke.csv").is_file():
            return base
    raise FileNotFoundError("No se encontró dataTFM/stroke.csv desde el directorio de ejecución.")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_file(folder, candidates):
    for name in candidates:
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"No se encontró ninguno de {candidates} en {folder}")


def make_preprocessor(feature_set="all", splines=False, scale=False):
    features = FEATURE_SETS[feature_set]
    nums = [v for v in NUMERIC_VARIABLES if v in features]
    cats = [v for v in CATEGORICAL_VARIABLES if v in features]
    steps = [("impute", SimpleImputer(strategy="median"))]
    if splines:
        steps.append(("splines", SplineTransformer(n_knots=4, degree=3, knots="quantile", include_bias=False)))
    if scale:
        steps.append(("scale", StandardScaler()))
    transformers = []
    if nums:
        transformers.append(("numeric", Pipeline(steps), nums))
    if cats:
        transformers.append(("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def build_model_specs(feature_set="all", seed=SEED):
    return {
        "null_prevalence": {
            "role": "referencia",
            "estimator": Pipeline([("preprocess", make_preprocessor(feature_set)),
                                   ("model", DummyClassifier(strategy="prior"))]),
            "grid": {},
        },
        "logit_spline_l2": {
            "role": "principal",
            "estimator": Pipeline([("preprocess", make_preprocessor(feature_set, splines=True, scale=True)),
                                   ("model", LogisticRegression(l1_ratio=0.0, solver="lbfgs", max_iter=5000))]),
            "grid": {"model__C": list(np.logspace(-3, 1, 9))},
        },
        "elastic_net": {
            "role": "comparador lineal sparse",
            "estimator": Pipeline([("preprocess", make_preprocessor(feature_set, scale=True)),
                                   ("model", LogisticRegression(solver="saga", max_iter=10000, tol=1e-4,
                                                                random_state=seed))]),
            "grid": {"model__C": list(np.logspace(-3, 1, 7)), "model__l1_ratio": [0.1, 0.25, 0.5, 0.75, 1.0]},
        },
        "random_forest": {
            "role": "comparador árboles (bagging)",
            "estimator": Pipeline([("preprocess", make_preprocessor(feature_set)),
                                   ("model", RandomForestClassifier(n_estimators=300, random_state=seed,
                                                                    n_jobs=1))]),
            "grid": {"model__min_samples_leaf": [20, 40, 80, 160], "model__max_features": ["sqrt", 0.5]},
        },
        "hist_gb": {
            "role": "comparador árboles (boosting)",
            "estimator": Pipeline([("preprocess", make_preprocessor(feature_set)),
                                   ("model", HistGradientBoostingClassifier(
                                       max_iter=500, early_stopping=True, validation_fraction=0.2,
                                       n_iter_no_change=20, scoring="loss", random_state=seed))]),
            "grid": {"model__learning_rate": [0.01, 0.03, 0.1], "model__max_leaf_nodes": [2, 4, 8],
                     "model__min_samples_leaf": [50, 100, 200]},
        },
    }


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration_intercept_slope(y, p):
    lp = _logit(p)
    y = np.asarray(y, dtype=float)
    intercept = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    if np.std(lp) < MIN_LOGIT_SD_FOR_SLOPE:
        return float(intercept), np.nan
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    return float(intercept), float(slope)


def integrated_calibration_index(y, p, frac=0.75):
    p = np.asarray(p, dtype=float)
    if np.std(p) < 1e-10:
        return float(abs(np.mean(y) - p.mean()))
    smoothed = lowess(np.asarray(y, dtype=float), p, frac=frac, it=0, delta=LOWESS_DELTA, return_sorted=False)
    return float(np.mean(np.abs(smoothed - p)))


def probability_metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    prevalence = y.mean()
    brier = brier_score_loss(y, p)
    intercept, slope = calibration_intercept_slope(y, p)
    return {
        "n": len(y), "events": int(y.sum()),
        "auroc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
        "brier": brier, "scaled_brier": 1 - brier / (prevalence * (1 - prevalence)),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "calibration_intercept": intercept, "calibration_slope": slope,
        "expected_observed": p.mean() / prevalence,
        "ici": integrated_calibration_index(y, p),
    }


def net_benefit(y, p, threshold):
    y = np.asarray(y, dtype=int)
    flagged = np.asarray(p) >= threshold
    n = len(y)
    tp = np.sum(flagged & (y == 1))
    fp = np.sum(flagged & (y == 0))
    return tp / n - fp / n * threshold / (1 - threshold)


def threshold_metrics(y, p, threshold, alpha=ALPHA):
    y = np.asarray(y, dtype=int)
    flagged = np.asarray(p) >= threshold
    tp = int(np.sum(flagged & (y == 1))); fp = int(np.sum(flagged & (y == 0)))
    fn = int(np.sum(~flagged & (y == 1))); tn = int(np.sum(~flagged & (y == 0)))

    def prop(k, n):
        if n == 0:
            return np.nan, np.nan, np.nan
        low, high = proportion_confint(k, n, alpha=alpha, method="wilson")
        return k / n, low, high

    sens = prop(tp, tp + fn); spec = prop(tn, tn + fp)
    ppv = prop(tp, tp + fp); npv = prop(tn, tn + fn)
    prevalence = y.mean()
    return {
        "threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "flagged_fraction": flagged.mean(),
        "sensitivity": sens[0], "sensitivity_ci_low": sens[1], "sensitivity_ci_high": sens[2],
        "specificity": spec[0], "specificity_ci_low": spec[1], "specificity_ci_high": spec[2],
        "ppv": ppv[0], "ppv_ci_low": ppv[1], "ppv_ci_high": ppv[2],
        "npv": npv[0], "npv_ci_low": npv[1], "npv_ci_high": npv[2],
        "alerts_per_detected_case": (tp + fp) / tp if tp > 0 else np.nan,
        "net_benefit": net_benefit(y, p, threshold),
        "net_benefit_treat_all": prevalence - (1 - prevalence) * threshold / (1 - threshold),
    }


def _fit_info(estimator):
    model = estimator.named_steps["model"]
    if isinstance(model, LogisticRegression):
        n_iter = int(np.max(model.n_iter_))
        return {"n_iter": n_iter, "converged": n_iter < model.max_iter}
    if isinstance(model, HistGradientBoostingClassifier):
        return {"n_iter": int(model.n_iter_), "converged": True}
    return {"n_iter": None, "converged": True}


def record_source(path, role, expected=None):
    path = Path(path)
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ValueError(f"El hash de {path.name} no coincide con el manifiesto de preprocesamiento.")
    sources.append({"role": role, "path": str(path.relative_to(PROJECT_ROOT)), "bytes": path.stat().st_size,
                    "sha256": digest, "matches_reference": None if expected is None else True})
    return path


def load_cohort(cohort):
    folder = PREPROCESS_DIR / "datasets" / cohort
    x_path = record_source(resolve_file(folder, [f"X_{cohort}_unimputed.csv", "X_unimputed.csv"]),
                           f"{cohort}_X", REFERENCE_SHA256[f"{cohort}/X"])
    y_path = record_source(resolve_file(folder, [f"y_{cohort}.csv", "y.csv"]),
                           f"{cohort}_y", REFERENCE_SHA256[f"{cohort}/y"])
    t_path = record_source(resolve_file(folder, [f"{cohort}_traceability.csv", "traceability.csv"]),
                           f"{cohort}_trace", REFERENCE_SHA256[f"{cohort}/trace"])
    s_path = record_source(SPLIT_DIR / f"{cohort}_nested_splits.json", f"{cohort}_splits",
                           REFERENCE_SHA256[f"{cohort}/splits"])
    m_path = record_source(SPLIT_DIR / f"{cohort}_fold_membership.csv", f"{cohort}_membership",
                           REFERENCE_SHA256[f"{cohort}/membership"])

    X = pd.read_csv(x_path)
    for col in CATEGORICAL_VARIABLES:
        X[col] = X[col].astype(str)
    for col in NUMERIC_VARIABLES:
        X[col] = X[col].astype(float)
    y = pd.read_csv(y_path)[OUTCOME].astype(int).to_numpy()
    trace = pd.read_csv(t_path, dtype={"id": "string"})
    membership = pd.read_csv(m_path, dtype={"id": "string"})
    splits = json.loads(s_path.read_text(encoding="utf-8"))

    n = len(X)
    if not (len(y) == len(trace) == len(membership) == n):
        raise ValueError(f"{cohort}: X, y, trazabilidad y pertenencia no tienen el mismo número de filas.")
    if "id" in X or OUTCOME in X or list(X.columns) != ALL_FEATURES:
        raise ValueError(f"{cohort}: columnas de X inesperadas o con identificador/resultado.")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"{cohort}: stroke no es binario.")
    if trace["id"].duplicated().any() or not trace["id"].equals(membership["id"]):
        raise ValueError(f"{cohort}: identificadores duplicados o desalineados con la pertenencia a pliegue.")
    if not np.array_equal(trace["row_position"].to_numpy(), np.arange(n)):
        raise ValueError(f"{cohort}: row_position no coincide con el orden de filas.")
    for col, allowed in EXPECTED_CATEGORIES.items():
        unexpected = set(X[col].unique()) - allowed
        if unexpected:
            raise ValueError(f"{cohort}: categorías no previstas en {col}: {unexpected}")
    if X[["age", "avg_glucose_level"]].isna().any().any():
        raise ValueError(f"{cohort}: ausencias inesperadas en edad o glucosa.")

    seen_test = np.zeros(n, dtype=int)
    for spec in splits:
        tr, te = np.asarray(spec["train"]), np.asarray(spec["test"])
        if set(tr) & set(te) or len(tr) + len(te) != n:
            raise ValueError(f"{cohort}: pliegue externo {spec['outer_fold']} no es una partición válida.")
        if not np.all(membership["outer_fold"].to_numpy()[te] == spec["outer_fold"]):
            raise ValueError(f"{cohort}: test del pliegue {spec['outer_fold']} no coincide con outer_fold.")
        seen_test[te] += 1
        for inner in spec["inner_relative_to_outer_train"]:
            itr, iva = np.asarray(inner["train"]), np.asarray(inner["validation"])
            if set(itr) & set(iva) or len(itr) + len(iva) != len(tr) or max(itr.max(), iva.max()) >= len(tr):
                raise ValueError(f"{cohort}: partición interna inválida en el pliegue {spec['outer_fold']}.")
            if len(set(y[tr][itr])) != 2 or len(set(y[tr][iva])) != 2:
                raise ValueError(f"{cohort}: un pliegue interno no contiene ambas clases.")
    if not np.all(seen_test == 1):
        raise ValueError(f"{cohort}: cada fila debe aparecer exactamente una vez en test externo.")

    return {"cohort": cohort, "X": X, "y": y, "trace": trace, "membership": membership, "splits": splits}


def run_nested_cv(cohort_data, feature_set="all", model_names=MODEL_ORDER, tuning_metric=TUNING_METRIC,
                  save_models=True, tag=None):
    X, y, splits = cohort_data["X"], cohort_data["y"], cohort_data["splits"]
    tag = tag or f"{cohort_data['cohort']}_{feature_set}_{tuning_metric}"
    model_specs = build_model_specs(feature_set)
    oof = pd.DataFrame({"id": cohort_data["trace"]["id"], "row_position": cohort_data["trace"]["row_position"],
                        "outer_fold": cohort_data["membership"]["outer_fold"], OUTCOME: y})
    records = []
    if save_models:
        (MODEL_DIR / tag).mkdir(parents=True, exist_ok=True)
    for name in model_names:
        oof[name] = np.nan
        for spec in splits:
            k = spec["outer_fold"]
            tr, te = np.asarray(spec["train"]), np.asarray(spec["test"])
            inner = [(np.asarray(s["train"]), np.asarray(s["validation"]))
                     for s in spec["inner_relative_to_outer_train"]]
            search = GridSearchCV(model_specs[name]["estimator"], model_specs[name]["grid"] or {},
                                  scoring={"neg_log_loss": "neg_log_loss", "average_precision": "average_precision"},
                                  refit=tuning_metric, cv=inner, n_jobs=N_JOBS, error_score="raise")
            start = time.perf_counter()
            search.fit(X.iloc[tr], y[tr])
            elapsed = time.perf_counter() - start
            best = search.best_estimator_
            oof.loc[te, name] = best.predict_proba(X.iloc[te])[:, 1]
            i = search.best_index_
            records.append({
                "tag": tag, "model": name, "outer_fold": k,
                "best_params": json.dumps({p.replace("model__", ""): (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
                                           for p, v in search.best_params_.items()}),
                "inner_neg_log_loss": search.cv_results_["mean_test_neg_log_loss"][i],
                "inner_average_precision": search.cv_results_["mean_test_average_precision"][i],
                "seconds": round(elapsed, 2), **_fit_info(best),
            })
            if save_models:
                joblib.dump(best, MODEL_DIR / tag / f"{name}_fold{k}.joblib", compress=3)
    if oof[list(model_names)].isna().any().any():
        raise ValueError("Quedan pacientes sin predicción fuera de muestra.")
    oof.to_csv(PREDICTION_DIR / f"oof_{tag}.csv", index=False, encoding="utf-8-sig")
    return oof, pd.DataFrame(records)
