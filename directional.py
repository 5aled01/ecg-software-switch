"""Post hoc review rankings. This analysis does not refit a classifier or set thresholds."""

import argparse
import json
from pathlib import Path
import numpy as np
from audit import order, original, predict


def negative_first(ids, margin):
    """Visit replacement negatives closest to zero first, then positives. Break ties by ID."""
    margin = np.asarray(margin, float)
    ids = np.asarray(ids)
    if (
        ids.shape != margin.shape
        or ids.ndim != 1
        or len(np.unique(ids)) != len(ids)
        or not np.isfinite(margin).all()
    ):
        raise ValueError("Expected unique IDs and finite replacement margins")
    return np.lexsort((ids, np.abs(margin), margin >= 0))


def capture_draws(ranks, changed, lost, draws, seed):
    """Resample paired ECGs. Duplicates occupy slots. Refill the queue every draw."""
    n = len(changed)
    rng = np.random.default_rng(seed)
    estimates = {k: np.empty((draws, 2)) for k in ranks}
    for i in range(draws):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        counts = np.array([w @ changed, w @ lost], float)
        counts[counts == 0] = np.nan
        for k, ix in ranks.items():
            freq = w[ix]
            before = freq.cumsum() - freq
            slots = np.clip(n // 10 - before, 0, freq)
            estimates[k][i] = np.array([slots @ changed[ix], slots @ lost[ix]]) / counts
    return estimates


def analyse(ids, source, estimates, labels, draws=5000, seed=20261222):
    ix = np.argsort(ids)
    ids = np.asarray(ids)[ix]
    n = len(ids)
    if n < 10:
        raise ValueError("No review slots")
    raw = np.asarray(estimates["raw"])[ix]
    ranks = {
        k: order(ids, raw, None if k == "raw" else np.asarray(value)[ix])
        for k, value in estimates.items()
    }
    ranks["negative_first"] = negative_first(ids, raw)
    # Source scores and codes enter the evaluation only after all lists are fixed.
    source = np.asarray(source)[ix]
    y = np.asarray(labels)[ix]
    if (
        source.shape != (n,)
        or not np.isfinite(source).all()
        or y.shape != (n,)
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Expected valid reference margins and binary labels")
    changed = (source >= 0) != (raw >= 0)
    lost = changed & ((source >= 0) == y)
    if not np.any(lost):
        raise ValueError("No losses of agreement in this sample")
    table = {}
    for k, rank in ranks.items():
        counts = {}
        for pct in (1, 5, 10, 20):
            selected = rank[: n * pct // 100]
            counts[str(pct)] = dict(
                slots=len(selected),
                captured=int(changed[selected].sum()),
                captured_losses=int(lost[selected].sum()),
            )
        table[k] = counts
    dist = capture_draws(ranks, changed, lost, draws, seed)
    contrasts = {}
    for x in ["tiny", "cnn"]:
        for b in ["raw", "negative_first", "tab"]:
            z = 100 * (dist[x] - dist[b])
            item = {}
            for j, (field, denom) in enumerate(
                [("captured", changed.sum()), ("captured_losses", lost.sum())]
            ):
                delta = table[x]["10"][field] - table[b]["10"][field]
                item[field] = dict(
                    net=delta,
                    points=float(100 * delta / denom),
                    interval=np.nanpercentile(z[:, j], [2.5, 97.5]).tolist(),
                )
            contrasts[x + "_minus_" + b] = item
    return dict(
        n=n,
        switches=int(changed.sum()),
        losses=int(lost.sum()),
        counts=table,
        paired_contrasts_at_ten_percent=contrasts,
        draws=draws,
        seed=seed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "file", type=Path, help="Prepared external NPZ containing only the test split"
    )
    args = p.parse_args()
    with np.load(args.file, allow_pickle=False) as d:
        out = predict(d["replacement"], d["flag"], d["wave"], ensembles=True)
        result = analyse(d["ids"], original(d["source"]), out, d["labels"])
        print(json.dumps(result, indent=2, allow_nan=False))
