"""Fast Unit & ASan/UBSan tests for GPU-Native OS v8.8 (`GNO-V88-SINGLE-PASS-FUSED-PARTITION-ADAPTIVE-GATE-OS`)."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v86.runtime import COAL_CHECKPOINT_GATE, COAL_OFF
from experiments.v87.experiment import (
    gen_adversarial_skewed_shard0_stream,
    gen_barrier_heavy_tx_stream,
)
from experiments.v87.runtime import REMAP_LPT64
from experiments.v88.experiment import gen_delayed_skew_tail_stream, gen_mixed_tx_and_bulk_stream
from experiments.v88.runtime import (
    PLAN_1PASS_STRIDE,
    run_v88_asan_ubsan_check,
    run_v88_single_pass,
)


class TestV88SinglePassAdaptiveGateOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_strided_probe_catches_global_and_delayed_skew(self):
        for stream in (
            gen_adversarial_skewed_shard0_stream(n_ops=4096, n_unique=1024, skew_frac=0.90, n_shards=4, seed=881),
            gen_delayed_skew_tail_stream(n_ops=4096, seed=882),
        ):
            oracle = eval_v76_flat_vm_oracle(stream, reg_dim=16)
            r = run_v88_single_pass(
                stream, reg_dim=16, n_shards=4, init_total_cap=2048, max_total_cap=16384,
                coal_mode=COAL_OFF, remap_mode=REMAP_LPT64,
                plan_mode=PLAN_1PASS_STRIDE, parallel_exec=True, min_par_ops=512,
                n_compile_trials=1, n_exec_trials=1,
            )
            self._assert_oracle(r, oracle)
            self.assertTrue(r["remap_triggered"])
            self.assertLess(r["actual_final_imbalance"], 1.35)

    def test_adaptive_gate_splits_mixed_epochs_and_keeps_barrier_serial(self):
        bar = gen_barrier_heavy_tx_stream(n_tx=20, ops_per_tx=64, seed=883)
        bar_o = eval_v76_flat_vm_oracle(bar, reg_dim=16)
        r_bar = run_v88_single_pass(
            bar, reg_dim=16, n_shards=4, coal_mode=COAL_OFF, remap_mode=REMAP_LPT64,
            plan_mode=PLAN_1PASS_STRIDE, parallel_exec=True, min_par_ops=512,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_bar, bar_o)
        self.assertEqual(r_bar["epochs_run_parallel"], 0)
        self.assertGreater(r_bar["epochs_run_serial"], 15)

        mix = gen_mixed_tx_and_bulk_stream(n_tx=10, ops_per_tx=64, bulk_ops=2048, seed=884)
        mix_o = eval_v76_flat_vm_oracle(mix, reg_dim=16)
        r_mix = run_v88_single_pass(
            mix, reg_dim=16, n_shards=4, coal_mode=COAL_OFF, remap_mode=REMAP_LPT64,
            plan_mode=PLAN_1PASS_STRIDE, parallel_exec=True, min_par_ops=512,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_mix, mix_o)
        self.assertGreaterEqual(r_mix["epochs_run_parallel"], 2)
        self.assertGreater(r_mix["epochs_run_serial"], 5)

    def test_v88_asan_ubsan_clean(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=885)
        chk = run_v88_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=4, remap_mode=REMAP_LPT64)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
