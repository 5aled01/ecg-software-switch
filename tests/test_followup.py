"""Unit tests for the two exploratory analyses. No ECG data are required."""

import unittest
import json
import numpy as np
from audit import ROOT
from directional import negative_first, capture_draws
from ludb_qrs import eligible, match, summary


class FollowUpTests(unittest.TestCase):
    def test_negative_first_sign_distance_and_id(self):
        self.assertEqual(
            negative_first([8, 3, 9, 1, 2], [-2, 0, -1, -1, 0.02]).tolist(),
            [3, 2, 0, 1, 4],
        )
        with self.assertRaises(ValueError):
            negative_first([1, 1], [1, -1])
        with self.assertRaises(ValueError):
            negative_first([1, 2], [np.nan, -1])

    def test_duplicate_slots(self):
        ranks = {"r": np.arange(20)[::-1]}
        hit = np.arange(20) % 3 != 1
        lost = hit & (np.arange(20) % 2 == 1)
        out = capture_draws(ranks, hit, lost, 80, 918)["r"]
        rng = np.random.default_rng(918)
        for row in out:
            sample = np.sort(rng.integers(20, size=20))[::-1]
            expected = [
                sum(x[sample[:2]]) / sum(x[sample]) if x[sample].any() else np.nan
                for x in (hit, lost)
            ]
            np.testing.assert_allclose(row, expected, equal_nan=True)

    def test_one_to_one_with_100ms_limit(self):
        self.assertEqual(
            match([(300, 340), (350, 390), (600, 640)], [(340, 380), (650, 690)]),
            {1: (340, 380), 2: (650, 690)},
        )
        self.assertEqual(match([(600, 640)], [(651, 691)]), {})
        self.assertEqual(
            eligible([(240, 260), (200, 220), (400, 551), (600, 609), (650, 660)]),
            [(240, 260), (650, 660)],
        )

    def test_patient_level_paired_median(self):
        d = np.array([[100, 130, 90], [105, 125, 100], [110, 120, 104]])
        report = summary(d, np.array([[0, 1, 2], [2, 1, 0]]))
        self.assertEqual(report["paired_gap"]["median"], 25)
        self.assertEqual(report["wavedet"]["absolute"]["median"], 6)

    def test_published_totals(self):
        for site, counts, losses in [
            ("js", [415, 472, 488], [77, 107, 106]),
            ("ga", [162, 178, 178], [51, 52, 54]),
        ]:
            v = json.loads(
                (ROOT / "results" / (site + "_directional.json")).read_text()
            )
            for key, n, m in zip(["negative_first", "tiny", "cnn"], counts, losses):
                row = v["counts"][key]["10"]
                self.assertEqual(
                    row, dict(slots=v["n"] // 10, captured=n, captured_losses=m)
                )
        timing = json.loads((ROOT / "results" / "ludb_qrs.json").read_text())
        self.assertEqual(timing["matched_lead_complexes"], 21667)
        self.assertEqual(timing["matched"]["paired_gap"]["median"], 33.5)
