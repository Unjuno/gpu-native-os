"""Regression tests for the v1.0 unified autonomous OS, WAL crash recovery, and 3-architecture equivalence."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V10Tests(unittest.TestCase):
    def test_autonomous_os_and_crash_recovery(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v10/experiment.py"), "--test", "--seed", "1210"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["affine_blocks_proved"], 4)
            self.assertTrue(row["cuda_hostless_checked"])
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 18)
                self.assertEqual(row["crash_recovery_checks"], 12)


if __name__ == "__main__":
    unittest.main()
