"""Refit the logistic teacher, compact correction and neural students from paired PTB-XL arrays."""

import argparse
import json
from pathlib import Path

import numpy as np

from baselines import (
    SimpleImputer,
    StandardScaler,
    fit_map,
    full,
    make_pipeline,
    score,
    train_classifier,
)
from measure import FIELDS
from networks import SEEDS, fit_small, fitnet


def train(path, output):
    with np.load(path, allow_pickle=False) as a:
        first, second, flag, wave, label, fold, patients = [
            a[k]
            for k in (
                "source",
                "replacement",
                "flag",
                "wave",
                "labels",
                "fold",
                "patient",
            )
        ]
    if not np.isin(fold, np.arange(1, 11)).all():
        raise ValueError("Invalid PTB-XL fold")
    splits = {}
    for patient, group in zip(patients, fold, strict=True):
        if splits.setdefault(patient, group) != group:
            raise ValueError("Patient in multiple folds")
    use = fold <= 9
    first, second, flag, wave, label, fold = [
        a[use] for a in (first, second, flag, wave, label, fold)
    ]
    if (
        first.shape != second.shape
        or first.shape != (len(label), 40)
        or wave.shape != (len(label), 192, 12)
    ):
        raise ValueError("Check paired feature matrices and template dimensions")
    tr = fold <= 8
    val = fold == 9
    if not np.isin(label, [0, 1]).all() or not tr.any() or not val.any():
        raise ValueError("Incomplete split or labels")
    output.mkdir(parents=True, exist_ok=False)
    model, t = train_classifier("LR", first[tr], label[tr], first[val], label[val])
    spec = dict(
        features=FIELDS,
        flag="P_Found_Global",
        median=model[0].statistics_,
        mean=model[1].mean_,
        scale=model[1].scale_,
        coef=model[2].coef_[0],
        intercept=model[2].intercept_[0],
        threshold=t,
    )

    def save(name, data):
        with (output / (name + ".json")).open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False, default=lambda x: x.tolist())

    save("source", spec)
    save("compact", fit_map(first[tr], second[tr], flag[tr])["compact"])
    raw = full(second, flag)
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(
        raw[tr]
    )
    save(
        "preprocess",
        dict(
            features=FIELDS,
            flag="P_Found_Global",
            impute=prep[0].statistics_,
            mean=prep[1].mean_,
            scale=prep[1].scale_,
        ),
    )
    x = np.clip(prep.transform(raw), -7, 7).astype("float32")
    y = score(model, first) - t
    hist = [
        fitnet(x, wave, y, fold, "LR", kind, seed, output)
        for kind in ("tab", "cnn")
        for seed in SEEDS
    ]
    save("ensemble_log", hist)
    save("small_log", fit_small(x, wave, y, fold, output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    train(args.input, args.output)
