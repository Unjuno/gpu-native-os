"""Regression tests for the v07 CUDA/OpenCL codegen and 32-lane warp atomic coalescing."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V07Tests(unittest.TestCase):
    def test_gpu_codegen_and_warp_coalescing(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v07/experiment.py"), "--test", "--seed", "1107"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["cuda_kernels_checked"], 6)
            self.assertEqual(row["opencl_kernels_checked"], 3)
            if row["gcc_available"]:
                self.assertEqual(row["warp_comparisons"], 18)
                self.assertTrue(row["coalescing_verified"])


if __name__ == "__main__":
    unittest.main()
