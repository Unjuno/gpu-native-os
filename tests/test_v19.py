"""Regression tests for v1.9 Scalable GPU-Native OS (GNO-Lang, 256-word 2-Level VM, 256-slot 2-Level Slab)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V19Tests(unittest.TestCase):
    def test_scalable_gno_lang_os(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v19/experiment.py"), "--test", "--seed", "2110"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["programs_compiled_from_gno_lang"], 6)
            self.assertTrue(row["safety_and_256_slab_rollover_ok"])
            self.assertTrue(row["cuda_v19_checked"])
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 18)
                self.assertEqual(row["crash_recovery_checks"], 12)
                self.assertGreaterEqual(row["escape_elided_programs"], 1)
                self.assertGreater(row["gcc_vectorized_loops"], 0)


if __name__ == "__main__":
    unittest.main()
