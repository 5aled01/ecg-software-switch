"""Inference and paired audit. All scores are margins. No diagnostic probability is returned."""

import json
from pathlib import Path

import numpy as np

from compact import corrected_qrs
from tiny_numpy import Tiny

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"


def read(name):
    return json.loads((WEIGHTS / (name + ".json")).read_text())


SOURCE = read("source")
FIELDS = SOURCE["features"]
FLAG = SOURCE["flag"]
COMPACT = read("compact")


def original(x):
    """Apply the same ECGdeli-fitted logistic model to either set of measurements."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 40 or np.isinf(x).any():
        raise ValueError(
            "Expected n x 40 measurements with missing values encoded as NaN"
        )
    m = SOURCE
    z = (np.where(np.isnan(x), m["median"], x) - m["mean"]) / m["scale"]
    return z @ m["coef"] + m["intercept"] - m["threshold"]


def predict(x, flag, wave=None, *, ensembles=False):
    """Ranker inputs are replacement features and optional median beats, never labels or source scores."""
    x, flag = np.asarray(x, float), np.asarray(flag, float)
    if not len(x) or flag.shape != (len(x),) or not np.isin(flag, [0, 1]).all():
        raise ValueError("One binary P-support indicator required per ECG")
    out = {"raw": original(x)}
    patched = x.copy()
    for j in range(len(x)):
        row = dict(zip(FIELDS, x[j]))
        row[FLAG] = flag[j]
        patched[j, 0] = corrected_qrs(row, COMPACT)
    out["compact"] = original(patched)
    tiny = Tiny()
    v = tiny.standardize(x, flag)
    if wave is not None:
        wave = np.asarray(wave, dtype="float32")
        if wave.shape != (len(v), 192, 12) or not np.isfinite(wave).all():
            raise ValueError("Expected n x 192 x 12 median beat templates")
        out["tiny"] = np.concatenate(
            [
                tiny.forward(v[j : j + 128], wave[j : j + 128])
                for j in range(0, len(x), 128)
            ]
        )
    if ensembles:
        from networks import SEEDS, inp, net

        for kind in ["tab"] if wave is None else ["tab", "cnn"]:
            model = net(81, kind)
            scores = []
            for seed in SEEDS:
                with np.load(
                    WEIGHTS / f"LR_{kind}_{seed}.npz", allow_pickle=False
                ) as f:
                    model.set_weights([f[key] for key in f.files])
                batches = []
                for j in range(0, len(v), 256):
                    inputs = inp(
                        v[j : j + 256],
                        None if wave is None else wave[j : j + 256],
                        kind,
                    )
                    batches.append(model(inputs, training=False).numpy().ravel())
                scores.append(np.concatenate(batches).astype(float))
            out[kind] = np.mean(scores, axis=0)
    return out


def order(ids, replacement, estimate=None):
    """Return row indices sorted by predicted change, absolute raw margin and ID."""
    ids = np.asarray(ids)
    replacement = np.asarray(replacement, float)
    if (
        len(np.unique(ids)) != len(ids)
        or ids.shape != replacement.shape
        or not np.isfinite(replacement).all()
    ):
        raise ValueError("Require unique IDs and finite margins")
    if estimate is None:
        return np.lexsort((ids, np.abs(replacement)))
    estimate = np.asarray(estimate, float)
    if estimate.shape != replacement.shape or not np.isfinite(estimate).all():
        raise ValueError("Estimated margins must match the replacement vector")
    predicted = (estimate >= 0) != (replacement >= 0)
    return np.lexsort((ids, np.abs(replacement), ~predicted))


def evaluate(ids, source, estimates, labels=None):
    """Use source decisions and optional codes only after computing the rankings."""
    n = len(ids)
    k = n // 10
    raw = estimates["raw"]
    orders = {
        key: order(ids, raw, None if key == "raw" else v)
        for key, v in estimates.items()
    }
    if np.shape(source) != (n,) or not np.isfinite(source).all():
        raise ValueError("Require a source margin for every eligible row")
    first = np.asarray(source) >= 0
    changed = first != (raw >= 0)
    report = {}
    for method, ranking in orders.items():
        mismatch = first != (estimates[method] >= 0)
        hit = ranking[:k]
        rec = dict(
            n=n,
            events=int(changed.sum()),
            slots=k,
            changed=int(mismatch.sum()),
            captured=int(changed[hit].sum()),
            removed=int((changed & ~mismatch).sum()),
            created=int((~changed & mismatch).sum()),
        )
        if labels is not None:
            y = np.asarray(labels)
            if y.shape != (n,) or not np.isin(y, [0, 1]).all():
                raise ValueError("Expected binary codes")
            rec["captured_loss"] = int((changed & (first == y))[hit].sum())
        report[method] = rec
    return report


def bootstrap(ids, source, estimates, draws=5000, seed=20261222):
    """External record bootstrap only. Refill slots after resampling, including repeats."""
    ids = np.asarray(ids)
    n = len(ids)
    if n < 10:
        raise ValueError("A 10% queue requires at least 10 records")
    ix = np.argsort(ids)
    source = np.asarray(source)[ix] >= 0
    est = {key: np.asarray(value)[ix] for key, value in estimates.items()}
    raw = est["raw"]
    ranks = {k: order(ids[ix], raw, None if k == "raw" else v) for k, v in est.items()}
    change = source != (raw >= 0)
    delta = (source != (est["tab"] >= 0)).astype(int) - (
        source != (est["compact"] >= 0)
    ).astype(int)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        total = w @ change

        def capture(r):
            slots = np.clip(n // 10 - w[r].cumsum() + w[r], 0, w[r])
            return slots @ change[r] / total if total else np.nan

        base = capture(ranks["raw"])
        values.append(
            [w @ delta / n]
            + [capture(r) - base for k, r in ranks.items() if k != "raw"]
        )
    names = ["tab_minus_compact"] + [k + "_vs_proximity" for k in ranks if k != "raw"]
    return dict(
        zip(names, np.nanpercentile(np.asarray(values), [2.5, 97.5], axis=0).T.tolist())
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--ensembles", action="store_true")
    p.add_argument("--intervals", action="store_true")
    args = p.parse_args()
    with np.load(args.file, allow_pickle=False) as a:
        pred = predict(
            a["replacement"],
            a["flag"],
            a.get("wave"),
            ensembles=args.ensembles or args.intervals,
        )
        src = original(a["source"])
        print(json.dumps(evaluate(a["ids"], src, pred, a.get("labels")), indent=2))
        if args.intervals:
            print(json.dumps(bootstrap(a["ids"], src, pred), indent=2))
