"""Training primitives shared by the paired measurement experiment."""

import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LOGISTIC = {"solver": "lbfgs", "C": 1.0, "max_iter": 2500, "tol": 1e-7}
TREE = {
    "max_iter": 150,
    "learning_rate": 0.1,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 20261221,
}
SPECIFICITY_PERCENT = 90


def select_threshold(scores, labels):
    negative = np.sort(scores[labels == 0])
    if not len(negative) or not np.isfinite(scores).all():
        raise ValueError(
            "Threshold selection requires finite scores and at least one negative"
        )
    allowed = len(negative) * (100 - SPECIFICITY_PERCENT) // 100
    return float(np.nextafter(negative[len(negative) - allowed - 1], np.inf))


NAMES = [
    "qrs_ms",
    "pr_ms",
    "qt_ms",
    "rr_ms",
    "max_R_mV",
    "min_S_mV",
    "median_RS_span_mV",
    "V1_net_mV",
    "V6_net_mV",
    "p_support",
    "pr_absent",
]
ALGOS = ("LR", "HGB")
SEED = 20261222


def train_classifier(k, x, y, val, truth):
    steps = [SimpleImputer(strategy="median")]
    if k != "HGB":
        steps.append(StandardScaler())
    steps.append(
        {
            "LR": LogisticRegression(**LOGISTIC),
            "HGB": HistGradientBoostingClassifier(**TREE),
            "MLP": MLPClassifier(
                hidden_layer_sizes=(16,),
                random_state=SEED,
                max_iter=150,
                early_stopping=False,
            ),
        }[k]
    )
    model = make_pipeline(*steps).fit(x, y)
    return model, select_threshold(score(model, val), truth)


def score(model, x):
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return logit(np.clip(model.predict_proba(x)[:, 1], 1.0e-12, 1 - 1.0e-12))


def predictors(x, p):
    r = x[:, 4:16]
    s = x[:, 16:28]
    # Require at least one observed lead for each summary.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.column_stack(
            [
                x[:, :4],
                np.nanmax(r, axis=1),
                np.nanmin(s, axis=1),
                np.nanmedian(r - s, axis=1),
                r[:, 6] + s[:, 6],
                r[:, 11] + s[:, 11],
                p,
                np.isnan(x[:, 1]),
            ]
        )


def full(x, p):
    return np.column_stack([x, np.isnan(x), p])


def fit_map(a, b, p):
    ok = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
    delta = a[ok, 0] - b[ok, 0]
    z = predictors(b, p)[ok]
    maps = {"median": float(np.median(delta))}
    for name, n in [("affine", 1), ("compact", len(NAMES))]:
        sub = z[:, :n]
        med = np.nanmedian(sub, axis=0)
        assert np.isfinite(med).all()
        val = np.where(np.isfinite(sub), sub, med)
        norm = StandardScaler().fit(val)
        hub = HuberRegressor(epsilon=1.35, max_iter=1000, tol=1.0e-8).fit(
            norm.transform(val), delta
        )
        assert hub.n_iter_ < 1000
        beta = hub.coef_ / norm.scale_
        intercept = float(hub.intercept_ - beta @ norm.mean_)
        np.testing.assert_allclose(
            hub.predict(norm.transform(val)), intercept + val @ beta, atol=1.0e-10
        )
        maps[name] = dict(
            features=NAMES[:n],
            coefficients=beta.tolist(),
            median=med.tolist(),
            intercept=intercept,
            ms_limits=[20, 300],
            target="first QRS minus replacement QRS in ms",
            n_training_pairs=len(delta),
        )
    maps["ridge"] = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0)
    ).fit(full(b, p), SimpleImputer(strategy="median").fit_transform(a))
    return maps


def apply_map(b, p, maps, kind):
    if kind == "raw":
        return b.copy()
    spec = maps[kind]
    if kind == "ridge":
        return spec.predict(full(b, p))
    if kind == "median":
        delta = spec
    else:
        z = predictors(b, p)[:, : len(spec["features"])]
        delta = spec["intercept"] + np.where(
            np.isfinite(z), z, spec["median"]
        ) @ np.asarray(spec["coefficients"])
    out = b.copy()
    out[:, 0] = np.clip(b[:, 0] + delta, 20, 300)
    return out
