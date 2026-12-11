"""Fast unittest-compatible regression suite for GPU-Native OS v8.5 (`GNO-V85-NATIVE-COALESCER-SLAB-OS`)."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v81.experiment import _check_oracle, generate_unique_os_stream
from experiments.v84.experiment import (
    generate_ephemeral_churn_stream,
    generate_zipf_hot_os_stream,
)
from experiments.v85.runtime import run_v85_asan_ubsan_check, run_v85_native_slab


class TestV85NativeCoalescerSlabOS(unittest.TestCase):
    def test_slab_arena_zero_alloc_growth_and_asan(self) -> None:
        insts, dim = generate_unique_os_stream(n_unique_keys=2048, reg_dim=16, seed=8505)
        oracle = eval_v76_flat_vm_oracle(insts, dim)
        r = run_v85_native_slab(
            insts, dim, n_shards=2, init_total_cap=1024, max_total_cap=16384,
            rehash_occ_pct=80, prefetch_dist=4, enable_coalescing=False,
            n_compile_trials=1, n_exec_trials=3,
        )
        self.assertTrue(_check_oracle(r, oracle))
        self.assertEqual(r["dropped_inserts"], 0)
        self.assertEqual(r["heap_allocs_during_exec"], 0)
        self.assertGreater(r["grow_count"], 0)

        a = run_v85_asan_ubsan_check(
            insts, dim, n_shards=2, init_total_cap=1024, max_total_cap=16384,
            rehash_occ_pct=80, enable_coalescing=False,
        )
        self.assertEqual(a["kv_hash"], oracle["kv_hash"])
        self.assertEqual(a["vm_digest"], oracle["vm_digest"])

    def test_native_coalescer_dead_snapshot_and_zipf(self) -> None:
        c_insts, c_dim = generate_ephemeral_churn_stream(
            n_epochs=8, live_window=1700, churn_per_epoch=512, reg_dim=16, seed=8501
        )
        c_orc = eval_v76_flat_vm_oracle(c_insts, c_dim)
        rc = run_v85_native_slab(
            c_insts, c_dim, n_shards=2, init_total_cap=2048, max_total_cap=16384,
            rehash_occ_pct=80, prefetch_dist=4, enable_coalescing=True,
            n_compile_trials=3, n_exec_trials=3,
        )
        self.assertTrue(_check_oracle(rc, c_orc))
        self.assertGreater(rc["snapshots_elided"], 0)
        self.assertGreater(rc["op_reduction_pct"], 30.0)

        z_insts, z_dim = generate_zipf_hot_os_stream(n_ops=8192, n_keys=128, reg_dim=16, seed=8502)
        z_orc = eval_v76_flat_vm_oracle(z_insts, z_dim)
        rz = run_v85_native_slab(
            z_insts, z_dim, n_shards=2, init_total_cap=1024, max_total_cap=4096,
            rehash_occ_pct=80, prefetch_dist=4, enable_coalescing=True,
            n_compile_trials=3, n_exec_trials=3,
        )
        self.assertTrue(_check_oracle(rz, z_orc))
        self.assertGreater(rz["op_reduction_pct"], 80.0)

    def test_tx_crash_holdouts_with_native_coalescing(self) -> None:
        for sd in (85500, 85501, 85502):
            tx_insts, tx_dim = generate_v76_tx_holdout(seed=sd)
            tx_orc = eval_v76_flat_vm_oracle(tx_insts, tx_dim)
            for s in (1, 4):
                rt = run_v85_native_slab(
                    tx_insts, tx_dim, n_shards=s, init_total_cap=2048, max_total_cap=8192,
                    rehash_occ_pct=80, prefetch_dist=4, enable_coalescing=True,
                    n_compile_trials=1, n_exec_trials=3,
                )
                self.assertTrue(_check_oracle(rt, tx_orc))


if __name__ == "__main__":
    unittest.main()
