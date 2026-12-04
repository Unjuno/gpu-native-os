"""Regression tests for v1.1 hostless_v2 O(W) coalescing, dirty-bitmap WAL, and crash recovery."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V11Tests(unittest.TestCase):
    def test_hostless_v2_and_dirty_wal(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v11/experiment.py"), "--test", "--seed", "1310"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["affine_blocks_proved"], 4)
            self.assertTrue(row["cuda_v11_checked"])
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 30)
                self.assertEqual(row["crash_recovery_checks"], 20)


if __name__ == "__main__":
    unittest.main()
