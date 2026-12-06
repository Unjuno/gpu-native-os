"""Regression tests for v1.3 hostless_v4 AVX-512 wave pipeline and capability subsumption."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V13Tests(unittest.TestCase):
    def test_hostless_v4_vectorized_and_subsumption(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v13/experiment.py"), "--test", "--seed", "1510"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["affine_blocks_proved"], 4)
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 36)
                self.assertEqual(row["crash_recovery_checks"], 24)
                self.assertGreater(row["gcc_vectorized_loops"], 0)


if __name__ == "__main__":
    unittest.main()
