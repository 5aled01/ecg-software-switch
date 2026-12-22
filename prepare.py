"""Convert a private manifest of 500 Hz, 12-lead signals into paired analysis arrays."""

import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np

from measure import FIELDS, LEADS, measure
from tiny_numpy import beat

BASE = set(
    "270492004 195042002 54016002 28189009 27885002 233917008 698252002 164909002 59118001 74390002".split()
)
EXPANDED = BASE | set(
    "6374002 733534002 713427006 713426002 251120003 445118002 445211001 82226007 426183003".split()
)


def external_label(codes):
    found = set(re.findall(r"\b\d{5,}\b", codes))
    if not found:
        raise ValueError("Uncoded recording")
    return int(bool(found & EXPANDED))


def waveform_key(x):
    """For excluding exact duplicates after conversion into millivolts."""
    return hashlib.sha256(np.rint(x * 1e6).astype("<i4").tobytes()).hexdigest()


def sample_order(paths, cohort):
    prefix = {"earlier": "ECG003/20261222/", "js": "four/js/", "ga": "four/ga/"}[cohort]
    return sorted(
        paths,
        key=lambda p: hashlib.sha256((prefix + Path(p).stem).encode()).hexdigest(),
    )


def georgia_available(member):
    """Apply to both .mat and .hea members of the original Challenge 2020 v1.0.2 ZIP."""
    size = 12 * 1024**2
    lo = member.header_offset
    hi = lo + member.compress_size + len(member.filename) + 256
    return set(range(lo // size, hi // size + 1)) <= {
        *range(104, 111),
        115,
        122,
        129,
        136,
        143,
    }


def load_signal(path):
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    import wfdb

    x, h = wfdb.rdsamp(str(path))
    if (
        h["fs"] != 500
        or [s.lower() for s in h["sig_name"]] != [s.lower() for s in LEADS]
        or any(u != "mV" for u in h["units"])
    ):
        raise ValueError("Check lead order, units and sampling rate")
    return x


def prepare(manifest, path):
    with manifest.open() as f:
        rows = sorted(csv.DictReader(f), key=lambda x: int(x["id"]))
    if not rows or len(set(int(r["id"]) for r in rows)) != len(rows):
        raise ValueError("Require unique numeric recording IDs")
    results = {
        k: [] for k in ("ids", "source", "replacement", "flag", "wave", "labels")
    }
    if "fold" in rows[0]:
        results.update(fold=[], patient=[])
    seen = set()
    skipped = events = 0
    for r in rows:
        x = load_signal(manifest.parent / r["path"])
        key = waveform_key(x)
        if key in seen:
            raise ValueError("Duplicate waveform. Apply exclusions before sampling.")
        seen.add(key)
        measurements, issues = measure(x)
        events += int(bool(issues))
        a, b = measurements["ecgdeli"], measurements["wavedet"]
        if min(a["usable_leads"], b["usable_leads"]) < 6:
            skipped += 1
            continue
        results["ids"].append(int(r["id"]))
        results["wave"].append(beat(x)[0])
        results["source"].append([a[k] for k in FIELDS])
        results["replacement"].append([b[k] for k in FIELDS])
        results["flag"].append(b["P_Found_Global"])
        results["labels"].append(
            int(r["label"]) if r.get("label") else external_label(r["codes"])
        )
        if "fold" in results:
            results["fold"].append(int(r["fold"]))
            results["patient"].append(r["patient"])
    if not results["ids"]:
        raise ValueError("No paired ECGs passed the quality gate")
    with path.open("xb") as f:
        np.savez_compressed(f, **results)
    print(
        len(results["ids"]),
        "paired ECGs,",
        skipped,
        "excluded,",
        events,
        "with processing events",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    prepare(a.manifest, a.output)
