"""Portable binary emulator of the frozen ECGdeli LR decision, using wavedet inputs."""

import math
import struct

from folded_score import value


def logit(record, spec):
    measured = [value(record[f]) for f in spec["features"]]
    inp = measured + [x is None for x in measured] + [value(record[spec["flag"]])]

    def scale(x, m, u, s):
        v = ((m if x is None else x) - u) / s
        return struct.unpack("f", struct.pack("f", min(7.0, max(-7.0, v))))[0]

    return spec["intercept"] + math.fsum(
        c * scale(x, m, u, s)
        for x, m, u, s, c in zip(
            inp, spec["impute"], spec["mean"], spec["scale"], spec["coef"], strict=True
        )
    )
