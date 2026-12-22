"""Post hoc LUDB 1.0.1 QRS validation. Only aggregate statistics leave memory."""

import argparse
import sys
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from measure import LEADS


def eligible(pairs):
    """Same midpoint (0.5 to 9.5 s) and duration (20 to 300 ms) criteria as measure.py."""
    return [
        (int(on), int(off))
        for on, off in pairs
        if 250 <= (on + off) / 2 <= 4750 and 10 <= off - on <= 150
    ]


def match(manual, automatic):
    """Greedy one-to-one matches within 50 samples, by increasing midpoint distance."""
    distances = [
        (abs(sum(x) - sum(y)), j, k)
        for j, x in enumerate(manual)
        for k, y in enumerate(automatic)
        if abs(sum(x) - sum(y)) <= 100
    ]
    used = set()
    chosen = {}
    for _, j, k in sorted(distances):
        if j not in chosen and k not in used:
            chosen[j] = automatic[k]
            used.add(k)
    return chosen


def median_duration(pairs):
    return float(np.median([2 * (off - on) for on, off in pairs]))


def reference(path):
    import wfdb

    marks = []
    for name in LEADS:
        ann = wfdb.rdann(str(path), name.lower())
        marks.append(
            eligible(
                (int(ann.sample[i - 1]), int(ann.sample[i + 1]))
                for i in range(1, len(ann.symbol) - 1)
                if ann.symbol[i - 1 : i + 2] == ["(", "N", ")"]
            )
        )
    return marks


def process(job):
    path, marks = job
    if marks is None:
        marks = reference(path)
    import ecgdeli
    import wavedet
    import wfdb

    x, md = wfdb.rdsamp(str(path))
    names = md["sig_name"]
    if (
        x.shape != (5000, 12)
        or md["fs"] != 500
        or not np.isfinite(x).all()
        or any(u.lower() != "mv" for u in md["units"])
        or [n.lower() for n in names] != [n.lower() for n in LEADS]
    ):
        raise ValueError("Unexpected signal format")
    independent = [[], [], []]
    aligned = []
    nref = nmatched = 0
    for j, name in enumerate(names):
        sig = x[:, j]
        a = ecgdeli.annotate(ecgdeli.filter_ecg(sig.copy(), 500), 500).leads[0].samples
        b = wavedet.delineate(sig.copy(), 500)
        manual = marks[j]
        ea = eligible(a[:, [3, 7]])
        wb = eligible(zip(b.qrs_on, b.qrs_off))
        nref += len(manual)
        for by_lead, beats in zip(independent, (manual, ea, wb)):
            if len(beats) >= 2:
                by_lead.append(median_duration(beats))
        pa, pb = match(manual, ea), match(manual, wb)
        common = sorted(pa.keys() & pb.keys())
        if len(common) >= 2:
            nmatched += len(common)
            aligned.append(
                [median_duration([seq[i] for i in common]) for seq in (manual, pa, pb)]
            )
    if min([len(x) for x in independent] + [len(aligned)]) < 6:
        raise ValueError("Insufficient usable leads")
    return (
        [np.median(x) for x in independent],
        np.median(aligned, axis=0),
        nref,
        nmatched,
        len(aligned),
    )


def summary(durations, draws):
    manual, a, b = np.asarray(durations).T

    def quantiles(x):
        q1, m, q3 = np.percentile(x, [25, 50, 75])
        return dict(median=float(m), q1=float(q1), q3=float(q3))

    def errors(x):
        return dict(signed=quantiles(x - manual), absolute=quantiles(abs(x - manual)))

    gap = a - b
    return dict(
        ecgdeli=errors(a),
        wavedet=errors(b),
        paired_gap=quantiles(gap),
        paired_gap_ci=np.percentile(
            np.median(gap[draws], axis=1), [2.5, 97.5]
        ).tolist(),
    )


def run(data, workers=1, marks=None):
    paths = [data / str(i) for i in range(1, 201)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(
            pool.map(
                process,
                [(p, marks[p.name] if marks is not None else None) for p in paths],
                chunksize=3,
            )
        )
    separate, aligned, eligible_count, matched_count, num_leads = zip(*result)
    draws = np.random.default_rng(20261222).integers(
        len(paths), size=(5000, len(paths))
    )
    return dict(
        records=len(paths),
        eligible_manual_complexes=sum(eligible_count),
        matched_lead_complexes=sum(matched_count),
        minimum_matched_leads=min(num_leads),
        units="ms",
        sign="program minus manual, paired gap ECGdeli minus wavedet",
        separate=summary(separate, draws),
        matched=summary(aligned, draws),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="LUDB 1.0.1 data directory with numbered WFDB records"
    )
    parser.add_argument("--workers", type=int, default=1)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--export-marks",
        action="store_true",
        help="Stream private annotation intervals to a local process",
    )
    options.add_argument(
        "--stdin-marks",
        action="store_true",
        help="Use local annotations streamed by --export-marks",
    )
    args = parser.parse_args()
    if args.export_marks:
        json.dump(
            {str(i): reference(args.data / str(i)) for i in range(1, 201)}, sys.stdout
        )
    else:
        marks = json.load(sys.stdin) if args.stdin_marks else None
        print(json.dumps(run(args.data, args.workers, marks), indent=2))
