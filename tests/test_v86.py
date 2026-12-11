"""Unit & ASan/UBSan tests for GPU-Native OS v8.6 (`GNO-V86-GATED-COALESCER-BIDIR-SLAB-OS`)."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v81.experiment import generate_unique_os_stream
from experiments.v86.experiment import (
    gen_burst_drain_hot_stream,
    gen_delayed_hot_stream,
    gen_oscillate_thrash_control,
)
from experiments.v86.runtime import (
    COAL_CHECKPOINT_GATE,
    COAL_FULL,
    COAL_OFF,
    COAL_PREFIX_ABORT,
    run_v86_asan_ubsan_check,
    run_v86_gated_slab,
)


class TestV86GatedSlabOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_gated_coalescer_modes_and_delayed_hot(self):
        cold, cold_r = generate_unique_os_stream(n_unique_keys=4096, reg_dim=16, seed=861)
        cold_oracle = eval_v76_flat_vm_oracle(cold, reg_dim=cold_r)
        r_cold = run_v86_gated_slab(
            cold, reg_dim=cold_r, n_shards=2, init_total_cap=8192, max_total_cap=16384,
            coal_mode=COAL_CHECKPOINT_GATE, n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_cold, cold_oracle)
        self.assertTrue(r_cold["aborted_cold"])

        dhot = gen_delayed_hot_stream(cold_prefix_ops=2048, hot_tail_ops=6144, hot_keys=128, seed=862)
        dhot_oracle = eval_v76_flat_vm_oracle(dhot, reg_dim=16)
        r_pref = run_v86_gated_slab(
            dhot, reg_dim=16, n_shards=2, init_total_cap=8192, max_total_cap=16384,
            coal_mode=COAL_PREFIX_ABORT, n_compile_trials=1, n_exec_trials=1,
        )
        r_gate = run_v86_gated_slab(
            dhot, reg_dim=16, n_shards=2, init_total_cap=8192, max_total_cap=16384,
            coal_mode=COAL_CHECKPOINT_GATE, n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_pref, dhot_oracle)
        self._assert_oracle(r_gate, dhot_oracle)
        self.assertTrue(r_pref["aborted_cold"])
        self.assertFalse(r_gate["aborted_cold"])
        self.assertGreater(r_gate["op_reduction_pct"], 50.0)

        tx_prog, tx_r = generate_v76_tx_holdout(seed=863)
        tx_oracle = eval_v76_flat_vm_oracle(tx_prog, reg_dim=tx_r)
        for cm in (COAL_OFF, COAL_FULL, COAL_PREFIX_ABORT, COAL_CHECKPOINT_GATE):
            r_tx = run_v86_gated_slab(
                tx_prog, reg_dim=tx_r, n_shards=4, init_total_cap=1024, max_total_cap=16384,
                coal_mode=cm, n_compile_trials=1, n_exec_trials=1,
            )
            self._assert_oracle(r_tx, tx_oracle)

    def test_bidirectional_slab_shrink_and_hysteresis(self):
        burst = gen_burst_drain_hot_stream(burst_keys=4096, surviving_keys=128, hot_ops=4096, seed=864)
        burst_oracle = eval_v76_flat_vm_oracle(burst, reg_dim=16)
        r_shrink = run_v86_gated_slab(
            burst, reg_dim=16, n_shards=2, init_total_cap=1024, max_total_cap=16384,
            rehash_occ_pct=80, shrink_load_pct=12, coal_mode=COAL_OFF,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_shrink, burst_oracle)
        self.assertEqual(r_shrink["dropped_inserts"], 0)
        self.assertEqual(r_shrink["heap_allocs_during_exec"], 0)
        self.assertGreater(r_shrink["grow_count"], 0)
        self.assertGreater(r_shrink["shrink_count"], 0)
        self.assertLess(r_shrink["final_kv_kib"], r_shrink["peak_kv_kib"])

        osc = gen_oscillate_thrash_control(cycles=4, low_live=1024, high_live=2800, seed=865)
        osc_oracle = eval_v76_flat_vm_oracle(osc, reg_dim=16)
        r_hyst = run_v86_gated_slab(
            osc, reg_dim=16, n_shards=2, init_total_cap=2048, max_total_cap=16384,
            rehash_occ_pct=80, shrink_load_pct=12, coal_mode=COAL_OFF,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_hyst, osc_oracle)
        self.assertEqual(r_hyst["shrink_count"], 0)

    def test_v86_asan_ubsan_clean(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=866)
        chk = run_v86_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=2, coal_mode=COAL_CHECKPOINT_GATE)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
