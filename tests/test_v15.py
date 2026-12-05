"""Regression tests for v1.5 zero-generality-tax general-purpose JIT hostless OS."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V15Tests(unittest.TestCase):
    def test_zero_generality_tax_jit_hostless(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v15/experiment.py"), "--test", "--seed", "1710"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["programs_registered"], 6)
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 18)
                self.assertEqual(row["crash_recovery_checks"], 12)
                self.assertEqual(row["static_infinite_loops_trapped"], 1)
                self.assertGreaterEqual(row["pure_simd_programs_detected"], 1)
                self.assertGreater(row["gcc_vectorized_loops"], 0)


if __name__ == "__main__":
    unittest.main()
