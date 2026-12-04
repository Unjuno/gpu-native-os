"""Regression tests for v2.2 Chunked Dirty-WAL & RMW Slot-Caching GPU-Native OS."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V22Tests(unittest.TestCase):
    def test_chunked_wal_and_rmw_slot_cache(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "experiments/v22/experiment.py"), "--test", "--seed", "2410"],
            text=True,
            timeout=120,
        )
        data = json.loads(out)
        self.assertEqual([r["bits"] for r in data], [32, 64])
        for row in data:
            self.assertGreaterEqual(row["call_sites_inlined"], 7)
            self.assertGreaterEqual(row["kv_reads_forwarded"], 1)
            self.assertGreaterEqual(row["kv_rmw_slots_cached"], 1)
            self.assertTrue(row["cuda_v22_checked"])
            if row["gcc_available"]:
                self.assertEqual(row["arch_comparisons"], 18)
                self.assertEqual(row["crash_recovery_checks"], 12)
                self.assertGreater(row["gcc_vectorized_loops"], 0)


if __name__ == "__main__":
    unittest.main()
