"""Research-only folded score. Standard library only. Units are ms and mV."""

import math


def value(x):
    if x is None:
        return None
    x = float(x)
    if math.isnan(x):
        return None
    if not math.isfinite(x):
        raise ValueError("non-finite measurement")
    return x


def margin(record, spec):
    # Require all named fields. Use null or NaN to explicitly mark absence.
    x = [value(record[key]) for key in spec["features"]]
    p = value(record[spec["flag"]])
    features = [m if v is None else v for v, m in zip(x, spec["medians"])]
    features.extend(v is None for v in x)
    features.append(spec["p_fill"] if p is None else p)
    if len(features) != len(spec["coefficients"]):
        raise ValueError("mismatched feature width")
    return spec["intercept"] + math.fsum(
        a * b for a, b in zip(features, spec["coefficients"])
    )
