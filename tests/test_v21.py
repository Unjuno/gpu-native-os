"""Regression tests for v2.1 Device-Resident ACID Key-Value Filesystem GPU-Native OS."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V21Tests(unittest.TestCase):
    def test_acid_kvfs_gpu_native_os(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v21/experiment.py"), "--test", "--seed", "2310"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertEqual(row["programs_compiled_from_gno_v21"], 7)
            self.assertGreaterEqual(row["call_sites_inlined"], 7)
            self.assertGreaterEqual(row["kv_reads_forwarded"], 1)
            self.assertTrue(row["kvfs_acid_and_isolation_ok"])
            self.assertTrue(row["cuda_v21_checked"])
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 18)
                self.assertEqual(row["crash_recovery_checks"], 12)
                self.assertGreaterEqual(row["escape_elided_programs"], 1)
                self.assertGreater(row["gcc_vectorized_loops"], 0)


if __name__ == "__main__":
    unittest.main()
