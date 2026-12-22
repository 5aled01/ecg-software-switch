"""Paired waveform measurement. Input must be in mV in the declared lead order."""

import warnings

import numpy as np
from scipy.signal import butter, sosfiltfilt

LEADS = "I II III aVR aVL aVF V1 V2 V3 V4 V5 V6".split()
INTERVALS = ["QRS_Dur_Global", "PR_Int_Global", "QT_Int_Global", "RR_Mean_Global"]
FIELDS = INTERVALS + [w + "_Amp_" + l for w in "RST" for l in LEADS]


def med(a):
    v = np.asarray(a, float)
    return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan


def lead_summary(mark, sig):
    # Columns P onset, QRS onset, QRS end, T peak, T end. All are sample indices.
    q, p, t, centers = [], [], [], []
    r, s, tw = [], [], []
    for po, on, off, pk, end in mark:
        mid = (on + off) / 2
        if not (250 <= mid <= 4750 and 10 <= off - on <= 150):
            continue
        q.append((off - on) * 2)
        centers.append(mid)
        if 0 <= po < on and 20 <= on - po <= 250:
            p.append((on - po) * 2)
        if off < end < 5000 and 60 <= end - on <= 400:
            t.append((end - on) * 2)
        if sig is not None:
            start, stop = int(round(on)), int(round(off))
            base = np.median(sig[start - 10 : start])
            a = sig[start : stop + 1] - base
            r.append(max(float(a.max()), 0.0))
            s.append(min(0.0, float(a[(a.argmax() if a.max() > 0 else 0) :].min())))
            if off < pk < 5000 and (not np.isfinite(end) or pk <= end):
                tw.append(sig[int(round(pk))] - base)
    if len(q) < 2:
        return None
    rr = 2 * np.diff(sorted(centers))
    return [
        med(q),
        med(p),
        med(t),
        med(rr[(rr >= 200) & (rr <= 3000)]),
        med(r),
        med(s),
        med(tw),
        int(len(p) * 2 >= len(q)),
    ]


def merge(i, leads):
    a = np.array([x if x is not None else [np.nan] * 8 for x in leads])
    out = dict(
        ecg_id=i,
        usable_leads=int(np.isfinite(a[:, 0]).sum()),
        pr_leads=int(np.isfinite(a[:, 1]).sum()),
        supported_leads=int(np.nansum(a[:, 7])),
    )
    out["P_Found_Global"] = int(out["supported_leads"] >= 6)
    for k, col in enumerate(INTERVALS):
        out[col] = med(a[:, k]) if k != 1 or out["pr_leads"] >= 2 else np.nan
    out.update(zip(FIELDS[4:], a[:, 4:7].T.flatten()))
    return out


def measure(x, i=0):
    import ecgdeli
    import wavedet

    x = np.asarray(x, dtype=float)
    if x.shape != (5000, 12) or not np.isfinite(x).all() or not np.ptp(x, axis=0).max():
        raise ValueError("Expected a finite nonflat 5000 by 12 matrix")
    filtered = sosfiltfilt(
        butter(3, (0.5, 40), fs=500, btype="bandpass", output="sos"), x, axis=0
    )
    summary = {}
    events = []
    for pkg in ["ecgdeli", "wavedet"]:
        channels = []
        for k in range(12):
            raw = x[:, k].copy()
            with warnings.catch_warnings(record=True) as warns:
                warnings.simplefilter("always")
                try:
                    if pkg == "ecgdeli":
                        d = ecgdeli.annotate(ecgdeli.filter_ecg(raw, 500), 500)
                        m = d.leads[0].samples[:, [0, 3, 7, 10, 11]]
                    else:
                        d = wavedet.delineate(raw, 500)
                        m = np.column_stack([d.p_on, d.qrs_on, d.qrs_off, d.t, d.t_off])
                except Exception as err:
                    events.append(
                        (
                            i,
                            LEADS[k],
                            pkg,
                            "exception",
                            type(err).__name__,
                            str(err)[:145],
                        )
                    )
                    channels.append(None)
                    continue
                channels.append(lead_summary(m, filtered[:, k]))
                for w in warns:
                    events.append(
                        (
                            i,
                            LEADS[k],
                            pkg,
                            "warning",
                            w.category.__name__,
                            str(w.message)[:145],
                        )
                    )
        summary[pkg] = merge(i, channels)
    return summary, events
