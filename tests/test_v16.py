"""Regression tests for v1.6 anti-poisoning predicated SIMD & auto-split stateful JIT general-purpose OS."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V16Tests(unittest.TestCase):
    def test_anti_poisoning_and_auto_split_jit(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v16/experiment.py"), "--test", "--seed", "1810"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["programs_registered"], 6)
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 24)
                self.assertEqual(row["crash_recovery_checks"], 16)
                self.assertGreaterEqual(row["auto_split_stateful_programs"], 3)
                self.assertGreater(row["gcc_vectorized_loops"], 0)


if __name__ == "__main__":
    unittest.main()
