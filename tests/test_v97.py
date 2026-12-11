"""Fast Unit, Oracle, Adaptive Quantum, Hot-Key Coalescing, Wake-Up NegCtrl,
Anti-Starvation, and ASan/UBSan tests for GPU-Native OS v9.7
(`GNO-V97-ADAPTIVE-QOS-FUSED-OS`).
"""
import unittest

from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v92.runtime import (
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)
from experiments.v97.experiment import (
    gen_adversarial_v97_holdout,
    gen_v97_multitenant_workload,
)
from experiments.v97.runtime import (
    V97_SCHED_ADAPTIVE_QOS_FUSED,
    V97_SCHED_FIFO_NONPREEMPT,
    V97_SCHED_V96_FIXED_AGING,
    run_v97_adaptive_bench,
    run_v97_asan_ubsan_check,
    test_v97_adaptive_primitives,
)


class TestV97AdaptiveQoSFusedOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_adaptive_controller_and_coalesce_primitives(self):
        self.assertTrue(test_v97_adaptive_primitives())

    def test_pure_lo_widens_quantum_and_eliminates_preemptions(self):
        all_ops, tasks, icap, mcap = gen_v97_multitenant_workload(
            "pure_lo_64k_zero_hi_negctrl", seed=9701
        )
        r_v96 = run_v97_adaptive_bench(
            all_ops, tasks, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            sched_policy=V97_SCHED_V96_FIXED_AGING, q_min=256, q_max=256, idle_cooldown=4,
            aging_limit=4, enable_coalesce=0, simd_mode=SIMD_MODE_SSE2_128,
            n_exec_trials=5, return_committed_trace=True,
        )
        r_v97 = run_v97_adaptive_bench(
            all_ops, tasks, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            sched_policy=V97_SCHED_ADAPTIVE_QOS_FUSED, q_min=256, q_max=8192, idle_cooldown=4,
            aging_limit=4, enable_coalesce=1, simd_mode=SIMD_MODE_SSE2_128,
            n_exec_trials=5, return_committed_trace=True,
        )

        self._assert_oracle(r_v96, eval_v76_flat_vm_oracle(r_v96["committed_trace"], reg_dim=16))
        self._assert_oracle(r_v97, eval_v76_flat_vm_oracle(r_v97["committed_trace"], reg_dim=16))
        self.assertEqual(r_v96["heap_allocs_during_exec"], 0)
        self.assertEqual(r_v97["heap_allocs_during_exec"], 0)
        # Adaptive controller must exponentially widen to 8192 and slash preemptions >10x
        self.assertEqual(r_v97["max_quantum_used"], 8192)
        self.assertGreaterEqual(r_v97["quantum_widens"], 5)
        self.assertLess(r_v97["preemptions"], r_v96["preemptions"] // 10)

    def test_hot_bulk_coalescing_and_interactive_qos_bit_exact(self):
        all_ops, tasks, icap, mcap = gen_v97_multitenant_workload(
            "hot_bulk_64k_plus_interactive_tx", seed=9702
        )
        r_fifo = run_v97_adaptive_bench(
            all_ops, tasks, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            sched_policy=V97_SCHED_FIFO_NONPREEMPT, q_min=0, q_max=0, idle_cooldown=4,
            aging_limit=4, enable_coalesce=0, simd_mode=SIMD_MODE_SSE2_128,
            n_exec_trials=5, return_committed_trace=True,
        )
        r_v97 = run_v97_adaptive_bench(
            all_ops, tasks, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            sched_policy=V97_SCHED_ADAPTIVE_QOS_FUSED, q_min=256, q_max=8192, idle_cooldown=4,
            aging_limit=4, enable_coalesce=1, simd_mode=SIMD_MODE_SSE2_128,
            n_exec_trials=5, return_committed_trace=True,
        )

        self._assert_oracle(r_fifo, eval_v76_flat_vm_oracle(r_fifo["committed_trace"], reg_dim=16))
        self._assert_oracle(r_v97, eval_v76_flat_vm_oracle(r_v97["committed_trace"], reg_dim=16))
        self.assertEqual(r_v97["total_committed_ops"], len(all_ops))
        self.assertEqual(r_v97["heap_allocs_during_exec"], 0)
        self.assertGreater(r_v97["coalesce_ops_saved"], 10000)
        self.assertLess(r_v97["hi_p99_us"], r_fifo["hi_p99_us"] * 0.25)

    def test_phase_changing_widens_and_snaps_back_and_starvation_bounded(self):
        all_ops, tasks, icap, mcap = gen_v97_multitenant_workload(
            "phase_changing_idle_to_burst_qos", seed=9703
        )
        r_phase = run_v97_adaptive_bench(
            all_ops, tasks, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            sched_policy=V97_SCHED_ADAPTIVE_QOS_FUSED, q_min=256, q_max=8192, idle_cooldown=4,
            aging_limit=4, enable_coalesce=1, simd_mode=SIMD_MODE_SSE2_128,
            n_exec_trials=3, return_committed_trace=True,
        )
        self._assert_oracle(r_phase, eval_v76_flat_vm_oracle(r_phase["committed_trace"], reg_dim=16))
        self.assertGreaterEqual(r_phase["quantum_widens"], 5)
        self.assertGreaterEqual(r_phase["quantum_snaps"], 2)

        # Starvation HI flood negative control
        s_ops, s_tasks, sicap, smcap = gen_v97_multitenant_workload(
            "starvation_hi_flood_negctrl", seed=9704
        )
        r_starv = run_v97_adaptive_bench(
            s_ops, s_tasks, reg_dim=16, n_shards=4, init_total_cap=sicap, max_total_cap=smcap,
            sched_policy=V97_SCHED_ADAPTIVE_QOS_FUSED, q_min=256, q_max=8192, idle_cooldown=4,
            aging_limit=4, enable_coalesce=1, simd_mode=SIMD_MODE_SSE2_128,
            n_exec_trials=3, return_committed_trace=True,
        )
        self._assert_oracle(r_starv, eval_v76_flat_vm_oracle(r_starv["committed_trace"], reg_dim=16))
        self.assertLessEqual(r_starv["max_lo_starvation_gap"], 4)
        self.assertGreater(r_starv["aging_forced_lo_grants"], 0)

    def test_adversarial_multitenant_tx_crash_ipc_coalesce_bit_exact(self):
        for seed in (97101, 97102, 97103):
            all_ops, tasks, rdim = gen_adversarial_v97_holdout(seed=seed)
            digests_coal_off = []
            digests_coal_on = []
            for sm in (SIMD_MODE_SCALAR, SIMD_MODE_SWAR64, SIMD_MODE_SSE2_128):
                r_off = run_v97_adaptive_bench(
                    all_ops, tasks, reg_dim=rdim, n_shards=4,
                    init_total_cap=512, max_total_cap=8192,
                    sched_policy=V97_SCHED_ADAPTIVE_QOS_FUSED, q_min=64, q_max=1024,
                    idle_cooldown=2, aging_limit=2, enable_coalesce=0,
                    simd_mode=sm, n_exec_trials=1, return_committed_trace=True,
                )
                r_on = run_v97_adaptive_bench(
                    all_ops, tasks, reg_dim=rdim, n_shards=4,
                    init_total_cap=512, max_total_cap=8192,
                    sched_policy=V97_SCHED_ADAPTIVE_QOS_FUSED, q_min=64, q_max=1024,
                    idle_cooldown=2, aging_limit=2, enable_coalesce=1,
                    simd_mode=sm, n_exec_trials=1, return_committed_trace=True,
                )
                self._assert_oracle(r_off, eval_v76_flat_vm_oracle(r_off["committed_trace"], reg_dim=rdim))
                self._assert_oracle(r_on, eval_v76_flat_vm_oracle(r_on["committed_trace"], reg_dim=rdim))
                self.assertEqual(r_on["total_committed_ops"], len(all_ops))
                self.assertEqual(r_on["heap_allocs_during_exec"], 0)
                self.assertLessEqual(r_on["max_lo_starvation_gap"], 2)
                self.assertGreater(r_on["coalesce_ops_saved"], 0)
                digests_coal_off.append(r_off["vm_digest"])
                digests_coal_on.append(r_on["vm_digest"])
            # Coalesced and uncoalesced must produce identical VM digests across all SIMD backends
            self.assertEqual(len(set(digests_coal_off + digests_coal_on)), 1)

    def test_v97_asan_ubsan_clean(self):
        all_ops, tasks, rdim = gen_adversarial_v97_holdout(seed=97999)
        chk = run_v97_asan_ubsan_check(all_ops, tasks, reg_dim=rdim, n_shards=4)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
