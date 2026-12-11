"""Unit, Hybrid Interrupt-Peek Wake-Up Elimination, Working-Set-Adaptive Incremental EBR,
TX/Abort/Crash MVCC Bit-Exactness, Fast-Path Zero-Malloc, and ASan/UBSan tests for
GPU-Native OS v9.9 (`GNO-V99-UNIFIED-HTAP-QOS-MVCC-OS`).
"""
import unittest

from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v92.runtime import (
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)
from experiments.v98.runtime import eval_v98_mvcc_oracle
from experiments.v99.experiment import (
    gen_adversarial_v99_holdout,
    gen_v99_htap_workload,
)
from experiments.v99.runtime import (
    V99_MODE_FIFO_STW_BASELINE,
    V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR,
    V99_MODE_V97_AIMD_FIXED_EBR,
    run_v99_asan_ubsan_check,
    run_v99_unified_bench,
    test_v99_unified_primitives,
)


class TestV99UnifiedHtapQosMvccOS(unittest.TestCase):
    def _assert_live_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_01_unified_primitives_self_test(self):
        self.assertTrue(test_v99_unified_primitives())

    def test_02_interrupt_peek_eliminates_step_burst_wakeup_spike(self):
        ops, tasks, events, icap, mcap = gen_v99_htap_workload(
            "adversarial_step_burst_wakeup_plus_mvcc", seed=9902
        )
        r_v97 = run_v99_unified_bench(
            ops, tasks, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            v99_mode=V99_MODE_V97_AIMD_FIXED_EBR, q_min=256, q_max=8192, idle_cooldown=3,
            aging_limit=4, peek_stride=0, fixed_gc_interval_ops=1024,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=5,
            return_committed_trace=True, return_snapshot_reads=True,
        )
        r_v99 = run_v99_unified_bench(
            ops, tasks, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            v99_mode=V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR, q_min=256, q_max=8192, idle_cooldown=3,
            aging_limit=4, peek_stride=128, gc_scale_factor=2, gc_min=256, gc_max=32768,
            ebr_head_budget=256, simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=5,
            return_committed_trace=True, return_snapshot_reads=True,
        )

        for r in (r_v97, r_v99):
            v76 = eval_v76_flat_vm_oracle(r["committed_trace"], reg_dim=16)
            mvcc = eval_v98_mvcc_oracle(r["committed_trace"], events, reg_dim=16)
            self._assert_live_oracle(r, v76)
            self.assertEqual(r["snapshot_read_results"], mvcc["snapshot_reads"])
            self.assertEqual(r["heap_allocs_during_exec"], 0)
            self.assertEqual(r["slab_overflows"], 0)

        self.assertGreater(r_v99["interrupt_preemptions"], 0)
        # Hybrid interrupt-peek must dramatically slash first-HI wake-up latency vs v9.7 AIMD
        self.assertLess(r_v99["hi_first_wakeup_us"], r_v97["hi_first_wakeup_us"] * 0.45)

    def test_03_working_set_adaptive_incremental_ebr_bounds_slab_and_tick_budget(self):
        ops, tasks, events, icap, mcap = gen_v99_htap_workload(
            "hot_key_rolling_htap_mixed_qos", seed=9903
        )
        r_v99 = run_v99_unified_bench(
            ops, tasks, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            v99_mode=V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR, q_min=256, q_max=8192, idle_cooldown=3,
            aging_limit=4, peek_stride=128, gc_scale_factor=2, gc_min=256, gc_max=32768,
            ebr_head_budget=128, simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=3,
            return_committed_trace=True, return_snapshot_reads=True,
        )
        v76 = eval_v76_flat_vm_oracle(r_v99["committed_trace"], reg_dim=16)
        mvcc = eval_v98_mvcc_oracle(r_v99["committed_trace"], events, reg_dim=16)
        self._assert_live_oracle(r_v99, v76)
        self.assertEqual(r_v99["snapshot_read_results"], mvcc["snapshot_reads"])
        self.assertEqual(r_v99["heap_allocs_during_exec"], 0)
        self.assertLessEqual(r_v99["ebr_max_heads_per_tick"], 128)
        self.assertGreater(r_v99["total_nodes_reclaimed"], 10000)
        self.assertLess(r_v99["peak_version_nodes"], 3000)

    def test_04_tx_abort_crash_mvcc_bit_exact_all_modes_and_simd(self):
        for seed in (99101, 99102, 99103):
            ops, tasks, events, rdim = gen_adversarial_v99_holdout(seed=seed)
            for mode, pstride, fgci, budget in (
                (V99_MODE_FIFO_STW_BASELINE, 0, 0, 0),
                (V99_MODE_V97_AIMD_FIXED_EBR, 0, 64, 0),
                (V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR, 64, 0, 64),
            ):
                for sm in (SIMD_MODE_SCALAR, SIMD_MODE_SWAR64, SIMD_MODE_SSE2_128):
                    r = run_v99_unified_bench(
                        ops, tasks, events, reg_dim=rdim, n_shards=4,
                        init_total_cap=512, max_total_cap=8192,
                        v99_mode=mode, q_min=64, q_max=1024, idle_cooldown=2, aging_limit=4,
                        peek_stride=pstride, fixed_gc_interval_ops=fgci,
                        gc_scale_factor=2, gc_min=64, gc_max=4096, ebr_head_budget=budget,
                        fastpath_bypass=1, simd_mode=sm, n_exec_trials=1,
                        return_committed_trace=True, return_snapshot_reads=True,
                    )
                    v76 = eval_v76_flat_vm_oracle(r["committed_trace"], reg_dim=rdim)
                    mvcc = eval_v98_mvcc_oracle(r["committed_trace"], events, reg_dim=rdim)
                    self._assert_live_oracle(r, v76)
                    self._assert_live_oracle(r, mvcc["live"])
                    self.assertEqual(r["snapshot_read_results"], mvcc["snapshot_reads"])
                    self.assertEqual(r["heap_allocs_during_exec"], 0)
                    self.assertEqual(r["slab_overflows"], 0)
                    self.assertEqual(r["ring_overflows"], 0)

    def test_05_pure_lo_fastpath_zero_allocs_and_zero_mvcc_logging(self):
        ops, tasks, events, icap, mcap = gen_v99_htap_workload(
            "pure_lo_64k_zero_hi_zero_reader_negctrl", seed=9906
        )
        r_fifo = run_v99_unified_bench(
            ops, tasks, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            v99_mode=V99_MODE_FIFO_STW_BASELINE, simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=3,
        )
        r_v99 = run_v99_unified_bench(
            ops, tasks, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            v99_mode=V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR, peek_stride=128,
            gc_scale_factor=2, ebr_head_budget=256, fastpath_bypass=1,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=3,
        )
        self.assertEqual(r_fifo["vm_digest"], r_v99["vm_digest"])
        self.assertEqual(r_v99["heap_allocs_during_exec"], 0)
        self.assertEqual(r_v99["mvcc_logged_writes"], 0)
        self.assertEqual(r_v99["peak_version_nodes"], 0)
        self.assertEqual(r_v99["fastpath_writes"], len(ops))

    def test_06_v99_asan_ubsan_clean(self):
        ops, tasks, events, rdim = gen_adversarial_v99_holdout(seed=99999)
        chk = run_v99_asan_ubsan_check(ops, tasks, events, reg_dim=rdim, n_shards=4)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
