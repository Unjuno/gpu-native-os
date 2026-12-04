"""Regression tests for v1.8 Memory-Safe Dynamic Heap & Static Escape-Analysis Elision (`heap_jit_v5`)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V18Tests(unittest.TestCase):
    def test_memory_safe_dynamic_heap_and_escape_elision(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v18/experiment.py"), "--test", "--seed", "2010"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["programs_registered"], 6)
            self.assertTrue(row["uaf_dfree_xtenant_safety_checked"])
            self.assertTrue(row["cuda_v18_checked"])
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 18)
                self.assertEqual(row["crash_recovery_checks"], 12)
                self.assertGreaterEqual(row["escape_elided_programs"], 1)
                self.assertGreater(row["gcc_vectorized_loops"], 0)


if __name__ == "__main__":
    unittest.main()
