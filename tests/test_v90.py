"""Fast Unit & ASan/UBSan tests for GPU-Native OS v9.0 (`GNO-V90-ONLINE-REGIME-DISPATCH-OS`)."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v87.experiment import (
    gen_adversarial_skewed_shard0_stream,
    gen_barrier_heavy_tx_stream,
    gen_dead_snapshot_stream,
)
from experiments.v90.runtime import (
    ROUTER_AUTO,
    run_v90_asan_ubsan_check,
    run_v90_dispatch,
)


class TestV90OnlineRegimeDispatchOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_auto_router_picks_all_three_paths_correctly(self):
        # 1. Small barrier-heavy 1-shot -> DIRECT_SERIAL (0 scatter KiB)
        bar = gen_barrier_heavy_tx_stream(n_tx=20, ops_per_tx=64, seed=901)
        bar_o = eval_v76_flat_vm_oracle(bar, reg_dim=16)
        r_bar = run_v90_dispatch(
            bar, reg_dim=16, n_shards=4, router_mode=ROUTER_AUTO,
            expected_reuse=1, n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_bar, bar_o)
        self.assertEqual(r_bar["chosen_exec_mode"], "DIRECT_SERIAL")
        self.assertEqual(r_bar["plan_scatter_kib"], 0.0)

        # 2. Repeated skewed stream with unlimited RAM -> COPY32_PAR + exact map
        skew = gen_adversarial_skewed_shard0_stream(n_ops=4096, n_unique=1024, skew_frac=0.90, n_shards=4, seed=902)
        skew_o = eval_v76_flat_vm_oracle(skew, reg_dim=16)
        r_copy = run_v90_dispatch(
            skew, reg_dim=16, n_shards=4, router_mode=ROUTER_AUTO,
            expected_reuse=16, plan_mem_budget_bytes=0,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_copy, skew_o)
        self.assertEqual(r_copy["chosen_exec_mode"], "COPY32_PAR")
        self.assertTrue(r_copy["used_exact_map"])
        self.assertFalse(r_copy["ram_cap_triggered"])

        # 3. Same stream under tight 64 KiB plan-RAM cap -> REF8_EXACT_PAR (4x smaller scatter)
        r_ref = run_v90_dispatch(
            skew, reg_dim=16, n_shards=4, router_mode=ROUTER_AUTO,
            expected_reuse=16, plan_mem_budget_bytes=64 * 1024,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_ref, skew_o)
        self.assertEqual(r_ref["chosen_exec_mode"], "REF8_EXACT_PAR")
        self.assertTrue(r_ref["ram_cap_triggered"])
        self.assertAlmostEqual(r_copy["plan_scatter_kib"] / r_ref["plan_scatter_kib"], 4.0, places=2)

    def test_auto_router_enables_checkpoint_gate_on_dead_snaps(self):
        ds = gen_dead_snapshot_stream(n_epochs=20, ops_per_epoch=128, seed=903)
        ds_o = eval_v76_flat_vm_oracle(ds, reg_dim=16)
        r_ds = run_v90_dispatch(
            ds, reg_dim=16, n_shards=4, router_mode=ROUTER_AUTO,
            expected_reuse=16, n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_ds, ds_o)
        self.assertEqual(r_ds["chosen_coal_mode"], "CHECKPOINT_GATE")
        self.assertGreater(r_ds["snapshots_elided"], 0)

    def test_v90_asan_ubsan_clean(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=904)
        chk1 = run_v90_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=4, expected_reuse=1)
        chk2 = run_v90_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=4, expected_reuse=16, plan_mem_budget_bytes=1024)
        self.assertTrue(chk1["pass"], msg=f"ASan/UBSan direct failed: {chk1}")
        self.assertTrue(chk2["pass"], msg=f"ASan/UBSan ref8 failed: {chk2}")


if __name__ == "__main__":
    unittest.main()
