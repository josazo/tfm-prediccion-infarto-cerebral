"""Prueba de importación y ajuste del módulo tfm_preprocessing en un proceso limpio.

Uso (desde la raíz del proyecto, con el .venv activado):
    python srcTFM/test_tfm_preprocessing.py

Al ejecutarse como script, Python arranca sin estado previo: es el
equivalente a un kernel recién reiniciado. Si alguna receta depende de
algo definido solo en un notebook, aquí falla.

No calcula métricas ni compara modelos: solo comprueba que cada receta
se ajusta con el entrenamiento de un pliegue, predice probabilidades
finitas y no modifica el test.
"""

from pathlib import Path
import json
import sys
import warnings

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

import tfm_preprocessing as tp  # noqa: E402

PREPROCESS_DIR = PROJECT_ROOT / "dataTFM" / "processed_dataTFM" / "preprocessing"
SPLITS = PREPROCESS_DIR / "splits" / "adult_nested_splits.json"

results = []


def check(name, func):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            func()
        relevant = [str(w.message) for w in caught
                    if issubclass(w.category, (FutureWarning, DeprecationWarning, UserWarning))]
        results.append((name, "OK", "; ".join(relevant[:2])))
    except Exception as error:  # se registra cualquier fallo para verlos todos
        results.append((name, "FALLO", f"{type(error).__name__}: {error}"))


X, y, trace = tp.load_dataset(PREPROCESS_DIR, "adult")
fold = json.loads(SPLITS.read_text(encoding="utf-8"))[0]
X_train, y_train = X.iloc[fold["train"]].copy(), y.iloc[fold["train"]].copy()
X_test = X.iloc[fold["test"]].copy()
X_test_original = X_test.copy(deep=True)
print(f"Módulo {tp.MODULE_VERSION} | adultos={len(X)} | train={len(X_train)} | test={len(X_test)}")


def fit_and_check(pipe):
    pipe.fit(X_train, y_train)
    p = pipe.predict_proba(X_test)
    assert p.shape == (len(X_test), 2), p.shape
    assert np.isfinite(p).all()
    pd.testing.assert_frame_equal(X_test, X_test_original)


def median_learned_from_train():
    pipe = tp.make_pipeline()
    pipe.fit(X_train, y_train)
    learned = (pipe.named_steps["preprocess"].named_transformers_["numeric"]
               .named_steps["impute"].statistics_)
    np.testing.assert_allclose(learned, X_train[tp.NUMERIC_VARIABLES].median().to_numpy())


def multiple_imputation():
    model = tp.MultipleImputationClassifier(n_imputations=2)
    model.fit(X_train, y_train)
    p1 = model.predict_proba(X_test.iloc[:20])
    p2 = model.predict_proba(X_test.iloc[:20])
    np.testing.assert_allclose(p1, p2)
    assert np.isfinite(p1).all()


check("median_learned_only_from_training", median_learned_from_train)
for name, kwargs in [
    ("logistic_median", dict(model="logistic")),
    ("logistic_splines", dict(model="logistic", splines=True)),
    ("random_forest", dict(model="rf")),
    ("boosting", dict(model="boosting")),
    ("logistic_posterior_single", dict(model="logistic", imputation="posterior")),
    ("logistic_smotenc", dict(model="logistic", smote=True)),
]:
    check(name, lambda kw=kwargs: fit_and_check(tp.make_pipeline(**kw)))
for feature_set in tp.FEATURE_SETS:
    check(f"feature_set_{feature_set}",
          lambda fs=feature_set: fit_and_check(tp.make_pipeline(feature_set=fs)))
check("multiple_imputation_two_draws", multiple_imputation)


# --- 1.2.0: métricas y comparaciones pareadas (no se interpretan aquí) -----

def calibration_ideal_on_perfect_model():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.6, 20000)
    yy = rng.binomial(1, p)
    a, b = tp.calibration_intercept_slope(yy, p)
    assert abs(a) < 0.05 and abs(b - 1) < 0.07, (a, b)


def paired_same_cohort():
    splits_all = json.loads(SPLITS.read_text(encoding="utf-8"))
    pa = tp.outer_fold_predictions(X, y, trace, splits_all, lambda: tp.make_pipeline(feature_set="age_only"))
    pb = tp.outer_fold_predictions(X, y, trace, splits_all, lambda: tp.make_pipeline(feature_set="age_social"))
    assert len(pa) == len(X) and pa["id"].is_unique
    summary, per_fold = tp.paired_fold_comparison(pa, pb)
    assert len(per_fold) == 5 and summary["n_common"].iloc[0] == len(X)
    assert np.isfinite(summary[["mean_diff_b_minus_a", "ci_low", "ci_high"]].to_numpy()).all()


def paired_across_cohorts():
    Xf, yf, tf = tp.load_dataset(PREPROCESS_DIR, "full")
    sf = json.loads((PREPROCESS_DIR / "splits" / "full_nested_splits.json").read_text(encoding="utf-8"))
    sa = json.loads(SPLITS.read_text(encoding="utf-8"))
    p_full = tp.outer_fold_predictions(Xf, yf, tf, sf, lambda: tp.make_pipeline())
    p_adult = tp.outer_fold_predictions(X, y, trace, sa, lambda: tp.make_pipeline())
    summary, _ = tp.paired_fold_comparison(p_full, p_adult)
    assert summary["n_common"].iloc[0] == len(X)  # solo adultos comunes


# --- 1.3.0: modelo nulo, elastic net, rejillas y umbrales -------------------

def null_model_reference():
    pipe = tp.make_recipe("null")
    pipe.fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    assert np.allclose(p, y_train.mean())
    m = tp.performance_metrics(y.iloc[fold["test"]], p)
    assert np.isnan(m["calibration_slope"]) and abs(m["roc_auc"] - 0.5) < 1e-12


def every_recipe_and_grid_point():
    # Cada receta se construye y cada valor de su rejilla es un parámetro válido.
    assert set(tp.RECIPES) == set(tp.HYPERPARAMETER_GRIDS)
    for name, grid in tp.HYPERPARAMETER_GRIDS.items():
        if name == "logistic_multiple":
            continue  # ya probada arriba; sin rejilla
        for param, values in grid.items():
            for value in (values[0], values[-1]):
                pipe = tp.make_recipe(name)
                pipe.set_params(**{param: value})
                fit_and_check(pipe)


def thresholds_consistent():
    p = tp.make_recipe("logistic_median").fit(X_train, y_train).predict_proba(X_test)[:, 1]
    table = tp.threshold_metrics(y.iloc[fold["test"]], p)
    assert list(table["threshold"]) == list(tp.ILLUSTRATIVE_THRESHOLDS)
    assert (table[["tp", "fp", "fn", "tn"]].sum(axis=1) == len(X_test)).all()
    assert table["sensitivity"].is_monotonic_decreasing


check("null_model_reference", null_model_reference)
check("every_recipe_and_grid_point", every_recipe_and_grid_point)
check("illustrative_thresholds_consistent", thresholds_consistent)
check("calibration_ideal_on_perfect_model", calibration_ideal_on_perfect_model)
check("paired_same_cohort_age_only_vs_age_social", paired_same_cohort)
check("paired_across_cohorts_full_vs_adult_on_adults", paired_across_cohorts)

report = pd.DataFrame(results, columns=["check", "status", "detail"])
with pd.option_context("display.max_colwidth", 90, "display.width", 160):
    print(report.to_string(index=False))

n_fail = int((report["status"] == "FALLO").sum())
print(f"\n{len(report) - n_fail}/{len(report)} comprobaciones superadas.")
sys.exit(1 if n_fail else 0)
