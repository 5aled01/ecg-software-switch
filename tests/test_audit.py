"""Tests use synthetic arrays or published aggregate counts only."""

import csv
import unittest

import numpy as np

from audit import FIELDS, ROOT, SOURCE, bootstrap, evaluate, order, original, predict
from prepare import external_label, waveform_key
from tiny_numpy import Tiny, beat


class StudyTests(unittest.TestCase):
    def test_queue_uses_replacement_margin_to_break_ties(self):
        ids = [4, 2, 1, 3]
        raw = [0.1, 0.1, -0.6, 0.5]
        estimated = [0.5, 0.6, 0.005, -4]
        self.assertEqual(order(ids, raw, estimated).tolist(), [3, 2, 1, 0])

    def test_threshold_zero_is_positive(self):
        y = np.zeros(10)
        pred = {"raw": y.copy()}
        pred["raw"][0] = -0.1
        r = evaluate(range(10), y, pred, np.ones(10))["raw"]
        self.assertEqual((r["changed"], r["slots"], r["captured"]), (1, 1, 0))

    def test_refill_and_pairing(self):
        a = np.arange(20)
        z = np.ones(20)
        p = {"raw": -z, "compact": -z, "tab": z}
        intervals = bootstrap(a, z, p, draws=20)
        self.assertEqual(intervals["tab_minus_compact"], [-1.0, -1.0])
        self.assertEqual(intervals["tab_vs_proximity"], [0.0, 0.0])

    def test_template_and_network(self):
        rng = np.random.default_rng(7)
        x = rng.normal(0, 0.01, (5000, 12))
        w, _ = beat(x)
        a = np.asarray(SOURCE["median"])[None, :]
        y = predict(a, [0], w[None, :])["tiny"][0]
        r = dict(zip(FIELDS, a[0]))
        r[SOURCE["flag"]] = 0
        self.assertTrue(np.isfinite(y))
        self.assertAlmostEqual(y, Tiny().margin(r, x), places=5)
        self.assertTrue(np.isfinite(Tiny(compressed=True).margin(r, x)))
        self.assertEqual(waveform_key(x), waveform_key(x.copy()))

    def test_missing_features(self):
        self.assertAlmostEqual(
            original(np.full((1, 40), np.nan))[0], original([SOURCE["median"]])[0]
        )
        with self.assertRaises(ValueError):
            original(np.zeros((3, 39)))
        with self.assertRaises(ValueError):
            order([1, 1], [0, 0])

    def test_proxy(self):
        self.assertEqual(external_label("713427006,426783006"), 1)
        self.assertEqual(external_label("426783006"), 0)
        with self.assertRaises(ValueError):
            external_label("")

    def test_counts(self):
        for key, n, events, captured in [
            ("js", 5999, 700, 472),
            ("ga", 2000, 287, 178),
        ]:
            with (ROOT / "results" / (key + ".csv")).open() as f:
                rows = {
                    r["method"]: r
                    for r in csv.DictReader(f)
                    if r["comparator"] == "raw"
                }
            self.assertEqual(int(rows["tiny"]["captured"]), captured)
            for r in rows.values():
                self.assertEqual(int(r["n"]), n)
                self.assertEqual(int(r["slots"]), n // 10)
                self.assertEqual(
                    int(r["changed"]), events - int(r["removed"]) + int(r["created"])
                )
            self.assertEqual(
                int(rows["tab"]["changed"]) - int(rows["compact"]["changed"]),
                -30 if key == "js" else -28,
            )


if __name__ == "__main__":
    unittest.main()
