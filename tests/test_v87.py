"""Fast Unit & ASan/UBSan tests for GPU-Native OS v8.7 (`GNO-V87-SKEW-AWARE-SHARD-PARALLEL-OS`)."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v86.runtime import COAL_CHECKPOINT_GATE, COAL_OFF
from experiments.v87.experiment import (
    gen_adversarial_skewed_shard0_stream,
    gen_dead_snapshot_stream,
)
from experiments.v87.runtime import (
    REMAP_LPT64,
    REMAP_STATIC,
    run_v87_asan_ubsan_check,
    run_v87_skew_parallel,
)


class TestV87SkewParallelOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_lpt64_skew_rebalance_and_parallel_exactness(self):
        skew = gen_adversarial_skewed_shard0_stream(n_ops=4096, n_unique=1024, skew_frac=0.90, n_shards=4, seed=871)
        oracle = eval_v76_flat_vm_oracle(skew, reg_dim=16)

        r_stat = run_v87_skew_parallel(
            skew, reg_dim=16, n_shards=4, init_total_cap=2048, max_total_cap=16384,
            coal_mode=COAL_OFF, remap_mode=REMAP_STATIC, parallel_exec=False,
            n_compile_trials=1, n_exec_trials=1,
        )
        r_lpt = run_v87_skew_parallel(
            skew, reg_dim=16, n_shards=4, init_total_cap=2048, max_total_cap=16384,
            coal_mode=COAL_OFF, remap_mode=REMAP_LPT64, parallel_exec=True,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_stat, oracle)
        self._assert_oracle(r_lpt, oracle)
        self.assertGreater(r_stat["static_imbalance"], 3.0)
        self.assertTrue(r_lpt["remap_triggered"])
        self.assertLess(r_lpt["final_imbalance"], 1.25)
        self.assertLess(r_lpt["max_shard_peak_kv_kib"], r_stat["max_shard_peak_kv_kib"])

    def test_dead_snapshot_epoch_collapse_and_tx_holdout(self):
        ds = gen_dead_snapshot_stream(n_epochs=20, ops_per_epoch=64, seed=872)
        ds_oracle = eval_v76_flat_vm_oracle(ds, reg_dim=16)
        r_off = run_v87_skew_parallel(
            ds, reg_dim=16, n_shards=4, coal_mode=COAL_OFF, remap_mode=REMAP_LPT64,
            parallel_exec=True, n_compile_trials=1, n_exec_trials=1,
        )
        r_gate = run_v87_skew_parallel(
            ds, reg_dim=16, n_shards=4, coal_mode=COAL_CHECKPOINT_GATE, remap_mode=REMAP_LPT64,
            parallel_exec=True, n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_off, ds_oracle)
        self._assert_oracle(r_gate, ds_oracle)
        self.assertGreater(r_off["n_epochs"], 15)
        self.assertEqual(r_gate["n_epochs"], 1)

        tx_prog, tx_r = generate_v76_tx_holdout(seed=873)
        tx_oracle = eval_v76_flat_vm_oracle(tx_prog, reg_dim=tx_r)
        for rm in (REMAP_STATIC, REMAP_LPT64):
            for par in (False, True):
                r_tx = run_v87_skew_parallel(
                    tx_prog, reg_dim=tx_r, n_shards=4, init_total_cap=1024, max_total_cap=16384,
                    coal_mode=COAL_CHECKPOINT_GATE, remap_mode=rm, parallel_exec=par,
                    n_compile_trials=1, n_exec_trials=1,
                )
                self._assert_oracle(r_tx, tx_oracle)

    def test_v87_asan_ubsan_clean(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=874)
        chk = run_v87_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=4, remap_mode=REMAP_LPT64)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
