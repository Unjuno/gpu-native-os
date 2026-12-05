"""Regression tests for v2.0 Persistent Device-Resident Multi-Hop GPU-Native OS."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V20Tests(unittest.TestCase):
    def test_persistent_multihop_gno_v20(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v20/experiment.py"), "--test", "--seed", "2210"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["programs_compiled_from_gno_v20"], 7)
            self.assertGreaterEqual(row["call_sites_inlined"], 7)
            self.assertTrue(row["safety_conditionals_and_stack_bomb_ok"])
            self.assertTrue(row["cuda_v20_checked"])
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 18)
                self.assertEqual(row["crash_recovery_checks"], 12)
                self.assertGreaterEqual(row["escape_elided_programs"], 1)
                self.assertGreater(row["gcc_vectorized_loops"], 0)


if __name__ == "__main__":
    unittest.main()
