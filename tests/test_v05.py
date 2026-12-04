"""Regression tests for the v05 dynamic batching and backend selection CPU model."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V05Tests(unittest.TestCase):
    def test_dynamic_scheduler(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v05/experiment.py"), "--test", "--seed", "905"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["cases"], 47)
            self.assertEqual(row["comparisons"], 329)
            self.assertEqual(row["invalid_streams_rejected"], 3)
            self.assertTrue(row["starvation_bound_verified"])


if __name__ == "__main__":
    unittest.main()
