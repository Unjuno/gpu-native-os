"""Regression tests for the v04 shared-memory CPU model."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V04Tests(unittest.TestCase):
    def test_transactions(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v04/experiment.py"), "--test", "--seed", "806"],
            text=True, timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["cases"], 643)
            self.assertEqual(row["comparisons"], 5144)
            self.assertEqual(row["invalid_tasks_rejected"], 3)
            self.assertTrue(row["stale_batch_negative_control"])


if __name__ == "__main__":
    unittest.main()
