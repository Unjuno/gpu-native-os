"""Unit tests for GPU-Native OS v8.3 (`GNO-OS-UNIFIED-V8`)."""
import unittest

from experiments.v83.unified_os_experiment import (
    MODES,
    ensure_lib,
    eval_mode,
    python_unified_os_oracle,
)


class TestGnoV83UnifiedOs(unittest.TestCase):
    def test_v83_all_5_modes_bit_exact_and_fault_isolation_verified(self) -> None:
        lib = ensure_lib()
        cap, live, ticks, seed = 128, 32, 40, 8399
        oracle = python_unified_os_oracle(cap, live, ticks, seed)

        results = {}
        for mode_id, mname in MODES:
            r = eval_mode(lib, cap, live, ticks, mode_id, seed, repeats=1, trials=2)
            results[mname] = r
            self.assertEqual(r["state_digest"], oracle["state_digest"], f"digest mismatch in {mname}")
            self.assertEqual(r["stale_cap_rejected"], oracle["stale_cap_rejected"])
            self.assertEqual(r["stale_handle_rejected"], oracle["stale_handle_rejected"])
            self.assertEqual(r["tx_committed"], oracle["tx_committed"])
            self.assertEqual(r["tx_aborted"], oracle["tx_aborted"])
            self.assertEqual(r["order_preserved"], 1)

        full = results["gno_v83_unified_full"]
        posix = results["posix_min_cpu_ref"]
        self.assertEqual(full["malloc_calls"], 0)
        self.assertEqual(full["mutex_ops"], 0)
        self.assertGreater(posix["malloc_calls"], 0)
        self.assertGreater(posix["mutex_ops"], 0)
        self.assertLess(full["ckpt_kb"], posix["ckpt_kb"])
        self.assertLess(full["gmem_kb"], posix["gmem_kb"])


if __name__ == "__main__":
    unittest.main()
