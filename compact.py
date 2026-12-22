"""Scalar deployment. Only the standard library and one pair-specific JSON file are needed.
Input is a mapping of 40 replacement features plus P_Found_Global, in ms and mV.
Return a transformed classifier input in ms. Never replace a clinical report value.
"""

import math
import statistics

LEADS = "I II III aVR aVL aVF V1 V2 V3 V4 V5 V6".split()


def corrected_qrs(row, cal):
    def get(k):
        v = row.get(k)
        if v is None or v == "":
            return None
        v = float(v)
        return v if math.isfinite(v) else None

    q = get("QRS_Dur_Global")
    if q is None:
        return None
    r = [get("R_Amp_" + l) for l in LEADS]
    s = [get("S_Amp_" + l) for l in LEADS]
    span = [i - j for i, j in zip(r, s) if i is not None and j is not None]
    pr = get("PR_Int_Global")

    def net(i):
        return r[i] + s[i] if r[i] is not None and s[i] is not None else None

    values = [
        q,
        pr,
        get("QT_Int_Global"),
        get("RR_Mean_Global"),
        max((v for v in r if v is not None), default=None),
        min((v for v in s if v is not None), default=None),
        statistics.median(span) if span else None,
        net(6),
        net(11),
        get("P_Found_Global"),
        int(pr is None),
    ]
    if len(cal["coefficients"]) != len(values) or len(cal["median"]) != len(values):
        raise ValueError("wrong mapping")
    change = cal["intercept"] + sum(
        w * (v if v is not None else m)
        for w, m, v in zip(cal["coefficients"], cal["median"], values)
    )
    lo, hi = cal["ms_limits"]
    return min(hi, max(lo, q + change))
