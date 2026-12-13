import csv
import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from avito_winter.ranking_core import de_shift_test_day, q_has_next, qz
from avito_winter.submission import PACK_HEADER, pack_submission
from avito_winter.validation import ndcg_at_10


class RankingHelpersTest(unittest.TestCase):
    def test_qz_is_normalized_per_search(self):
        scores = qz(np.array([1.0, 3.0, 4.0, 4.0]), np.array([10, 10, 20, 20]))
        self.assertAlmostEqual(float(scores[:2].mean()), 0.0, places=6)
        # qz follows pandas' sample standard deviation (ddof=1).
        self.assertAlmostEqual(float(scores[:2].std()), 2**-0.5, places=6)
        np.testing.assert_allclose(scores[2:], 0.0)

    def test_no_next_is_query_level(self):
        features = pd.DataFrame({"has_next": [0.0, 1.0, 0.0]})
        result = q_has_next(features, pd.Series([1, 1, 2]))
        # q_has_next returns the positive flag; callers invert it for the gate.
        np.testing.assert_array_equal(result, [True, True, False])

    def test_de_shift_uses_day_specific_hour_and_count_factors(self):
        frame = pd.DataFrame({
            "day": [9, 12],
            "user_item_hours_since_view": [50.0, 120.0],
            "user_logcat_hours_since_view": [40.0, 80.0],
            "user_views_7d": [88.0, 39.0],
            "user_logcat_views_7d": [44.0, 19.5],
        })
        shifted = de_shift_test_day(frame)
        np.testing.assert_allclose(shifted["user_item_hours_since_view"], [26.0, 24.0])
        np.testing.assert_allclose(shifted["user_logcat_hours_since_view"], [16.0, 0.0])
        np.testing.assert_allclose(shifted["user_views_7d"], [100.0, 100.0])
        np.testing.assert_allclose(shifted["user_logcat_views_7d"], [50.0, 50.0])

    def test_classic_ndcg_uses_item_id_as_deterministic_tie_break(self):
        value = ndcg_at_10([3, 0], [1.0, 1.0], ["z", "a"])
        expected = 1.0 / np.log2(3.0)
        self.assertAlmostEqual(value, expected)

    def test_packer_checks_candidates_and_writes_official_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidates = root / "test.csv.gz"
            predictions = root / "predictions.csv"
            payload = root / "submission.txt"
            with gzip.open(candidates, "wt", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["search_id", "item_id"])
                writer.writerow(["s1", "i2"])
                writer.writerow(["s1", "i1"])
            predictions.write_text(
                "search_id,item_id,score\ns1,i2,0.2\ns1,i1,0.9\n", encoding="utf-8"
            )
            rows, test_id = pack_submission(predictions, candidates, root / "unused.zip", payload)
            parts = payload.read_text(encoding="ascii").splitlines()
            self.assertEqual(rows, 2)
            self.assertEqual(parts[0], PACK_HEADER)
            self.assertEqual(parts[1], test_id)
            self.assertEqual(len(parts), 3)


if __name__ == "__main__":
    unittest.main()
