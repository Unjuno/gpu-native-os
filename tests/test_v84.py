"""Fast unittest-compatible regression suite for GPU-Native OS v8.4 (`GNO-V84-ADAPTIVE-TOMBSTONE-COALESCING-OS`)."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v81.experiment import _check_oracle, generate_unique_os_stream
from experiments.v84.adaptive_codegen import compile_and_run_v84_adaptive
from experiments.v84.experiment import (
    generate_ephemeral_churn_stream,
    generate_zipf_hot_os_stream,
)


class TestV84AdaptiveTombstoneCoalescing(unittest.TestCase):
    def test_tombstone_scrub_and_dynamic_growth_bit_exact_with_asan(self) -> None:
        insts, dim = generate_unique_os_stream(n_unique_keys=2048, reg_dim=16, seed=8405)
        oracle = eval_v76_flat_vm_oracle(insts, dim)
        r = compile_and_run_v84_adaptive(
            insts, dim, n_shards=2, rehash_occ_pct=75, prefetch_dist=4,
            enable_coalescing=False, total_kv_cap=1024, enable_undo_elision=True,
            n_warm_trials=3, use_asan=True,
        )
        self.assertTrue(_check_oracle(r, oracle))
        self.assertEqual(r["dropped_inserts"], 0)
        self.assertGreater(r["grow_count"], 0)

    def test_algebraic_coalescing_on_zipf_and_tx_holdout(self) -> None:
        z_insts, z_dim = generate_zipf_hot_os_stream(n_ops=4096, n_keys=128, reg_dim=16, seed=8402)
        z_oracle = eval_v76_flat_vm_oracle(z_insts, z_dim)
        rz = compile_and_run_v84_adaptive(
            z_insts, z_dim, n_shards=2, rehash_occ_pct=80, prefetch_dist=4,
            enable_coalescing=True, total_kv_cap=1024, enable_undo_elision=True,
            n_warm_trials=3, use_asan=False,
        )
        self.assertTrue(_check_oracle(rz, z_oracle))
        self.assertGreater(rz["op_reduction_pct"], 50.0)

        tx_insts, tx_dim = generate_v76_tx_holdout(seed=84501)
        tx_oracle = eval_v76_flat_vm_oracle(tx_insts, tx_dim)
        rt = compile_and_run_v84_adaptive(
            tx_insts, tx_dim, n_shards=4, rehash_occ_pct=80, prefetch_dist=4,
            enable_coalescing=True, total_kv_cap=2048, enable_undo_elision=True,
            n_warm_trials=3, use_asan=False,
        )
        self.assertTrue(_check_oracle(rt, tx_oracle))

    def test_churn_scrub_eliminates_probe_explosion(self) -> None:
        c_insts, c_dim = generate_ephemeral_churn_stream(
            n_epochs=8, live_window=1700, churn_per_epoch=512, reg_dim=16, seed=8401
        )
        c_oracle = eval_v76_flat_vm_oracle(c_insts, c_dim)
        rc = compile_and_run_v84_adaptive(
            c_insts, c_dim, n_shards=2, rehash_occ_pct=75, prefetch_dist=4,
            enable_coalescing=False, total_kv_cap=2048, enable_undo_elision=True,
            n_warm_trials=3, use_asan=False,
        )
        self.assertTrue(_check_oracle(rc, c_oracle))
        self.assertGreater(rc["rehash_count"], 0)


if __name__ == "__main__":
    unittest.main()
