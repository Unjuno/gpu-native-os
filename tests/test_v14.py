"""Regression tests for v1.4 General-Purpose GPU-Native OS (arbitrary bytecode, IPC, gas limits, JIT hostless)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V14Tests(unittest.TestCase):
    def test_general_purpose_os_and_jit_hostless(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v14/experiment.py"), "--test", "--seed", "1610"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["programs_registered"], 6)
            self.assertTrue(row["cuda_v14_checked"])
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 12)
                self.assertEqual(row["crash_recovery_checks"], 8)
                self.assertGreaterEqual(row["affine_runs_proved"], 6)


if __name__ == "__main__":
    unittest.main()
