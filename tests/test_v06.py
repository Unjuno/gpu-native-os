"""Regression tests for the v06 algebraic IR, affine basis prover, and native C11 compiler."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V06Tests(unittest.TestCase):
    def test_compiler_and_basis_proofs(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v06/experiment.py"), "--test", "--seed", "1006"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertGreaterEqual(row["affine_basis_blocks_proved"], 34)
            if row["gcc_available"]:
                self.assertEqual(row["native_comparisons"], 63)


if __name__ == "__main__":
    unittest.main()
