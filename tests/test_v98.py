"""Unit, MVCC Snapshot Oracle, EBR Reclamation, TX/Abort/Crash Isolation,
Fast-Path Bypass, and ASan/UBSan tests for GPU-Native OS v9.8 (`GNO-V98-EPOCH-MVCC-SNAPSHOT-OS`).
"""
import unittest

from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v92.runtime import (
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)
from experiments.v98.experiment import (
    gen_adversarial_mvcc_holdout,
    gen_mvcc_workload,
)
from experiments.v98.runtime import (
    V98_MODE_MVCC_EBR_GC,
    V98_MODE_MVCC_EBR_GC_FASTPATH,
    V98_MODE_MVCC_NO_GC,
    V98_MODE_STW_FULL_COPY,
    eval_v98_mvcc_oracle,
    run_v98_asan_ubsan_check,
    run_v98_mvcc_bench,
    test_v98_ebr_primitives,
)


class TestV98EpochMvccSnapshotOS(unittest.TestCase):
    def _assert_live_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_ebr_ring_dirty_read_and_reclamation_primitives(self):
        self.assertTrue(test_v98_ebr_primitives())

    def test_zero_copy_mvcc_beats_stw_full_copy_and_matches_both_oracles(self):
        ops, events, icap, mcap = gen_mvcc_workload("oltp_plus_frequent_snapshots_64k", seed=9801)
        mvcc_oracle = eval_v98_mvcc_oracle(ops, events, reg_dim=16)
        v76_oracle = eval_v76_flat_vm_oracle(ops, reg_dim=16)

        r_stw = run_v98_mvcc_bench(
            ops, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            mvcc_mode=V98_MODE_STW_FULL_COPY, gc_interval_ops=0, fastpath_bypass=0,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=5, return_snapshot_reads=True,
        )
        r_mvcc = run_v98_mvcc_bench(
            ops, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            mvcc_mode=V98_MODE_MVCC_EBR_GC_FASTPATH, gc_interval_ops=1024, fastpath_bypass=1,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=5, return_snapshot_reads=True,
        )

        self._assert_live_oracle(r_stw, v76_oracle)
        self._assert_live_oracle(r_mvcc, v76_oracle)
        self.assertEqual(r_stw["snapshot_read_results"], mvcc_oracle["snapshot_reads"])
        self.assertEqual(r_mvcc["snapshot_read_results"], mvcc_oracle["snapshot_reads"])
        self.assertEqual(r_stw["heap_allocs_during_exec"], 0)
        self.assertEqual(r_mvcc["heap_allocs_during_exec"], 0)
        self.assertEqual(r_mvcc["slab_overflows"], 0)
        # O(1) MVCC snapshot pin must be dramatically faster than O(N) STW full-table copy
        self.assertLess(r_mvcc["snap_begin_us"], r_stw["snap_begin_us"] * 0.05)

    def test_ebr_gc_bounds_slab_on_rolling_readers_vs_no_gc(self):
        ops, events, icap, mcap = gen_mvcc_workload("hot_key_update_with_rolling_readers", seed=9802)
        mvcc_oracle = eval_v98_mvcc_oracle(ops, events, reg_dim=16)

        r_nogc = run_v98_mvcc_bench(
            ops, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            mvcc_mode=V98_MODE_MVCC_NO_GC, gc_interval_ops=0, fastpath_bypass=0,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=3, return_snapshot_reads=True,
        )
        r_ebr = run_v98_mvcc_bench(
            ops, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            mvcc_mode=V98_MODE_MVCC_EBR_GC, gc_interval_ops=512, fastpath_bypass=0,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=3, return_snapshot_reads=True,
        )

        self.assertEqual(r_nogc["snapshot_read_results"], mvcc_oracle["snapshot_reads"])
        self.assertEqual(r_ebr["snapshot_read_results"], mvcc_oracle["snapshot_reads"])
        self.assertGreater(r_ebr["total_nodes_reclaimed"], r_nogc["peak_version_nodes"] * 0.7)
        self.assertLess(r_ebr["peak_version_nodes"], r_nogc["peak_version_nodes"] * 0.25)
        self.assertEqual(r_ebr["live_version_nodes_end"], 0)

    def test_fastpath_bypass_eliminates_version_allocs_when_no_readers(self):
        ops, events, icap, mcap = gen_mvcc_workload("write_heavy_no_readers_negctrl", seed=9806)
        r_ebr = run_v98_mvcc_bench(
            ops, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            mvcc_mode=V98_MODE_MVCC_EBR_GC, gc_interval_ops=1024, fastpath_bypass=0,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=5, return_snapshot_reads=False,
        )
        r_fp = run_v98_mvcc_bench(
            ops, events, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            mvcc_mode=V98_MODE_MVCC_EBR_GC_FASTPATH, gc_interval_ops=1024, fastpath_bypass=1,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=5, return_snapshot_reads=False,
        )
        self.assertEqual(r_ebr["vm_digest"], r_fp["vm_digest"])
        self.assertGreater(r_ebr["mvcc_logged_writes"], 0)
        self.assertEqual(r_fp["mvcc_logged_writes"], 0)
        self.assertEqual(r_fp["peak_version_nodes"], 0)
        self.assertEqual(r_fp["fastpath_writes"], len(ops))

    def test_adversarial_tx_abort_crash_mvcc_bit_exact_all_modes_and_simd(self):
        for seed in (98101, 98102, 98103):
            ops, events, rdim = gen_adversarial_mvcc_holdout(seed=seed)
            mvcc_oracle = eval_v98_mvcc_oracle(ops, events, reg_dim=rdim)
            v76_oracle = eval_v76_flat_vm_oracle(ops, reg_dim=rdim)
            self._assert_live_oracle(mvcc_oracle["live"], v76_oracle)

            for mode, gci, fp in (
                (V98_MODE_STW_FULL_COPY, 0, 0),
                (V98_MODE_MVCC_NO_GC, 0, 0),
                (V98_MODE_MVCC_EBR_GC, 64, 0),
                (V98_MODE_MVCC_EBR_GC_FASTPATH, 64, 1),
            ):
                for sm in (SIMD_MODE_SCALAR, SIMD_MODE_SWAR64, SIMD_MODE_SSE2_128):
                    r = run_v98_mvcc_bench(
                        ops, events, reg_dim=rdim, n_shards=4,
                        init_total_cap=512, max_total_cap=8192,
                        mvcc_mode=mode, gc_interval_ops=gci, fastpath_bypass=fp,
                        simd_mode=sm, n_exec_trials=1, return_snapshot_reads=True,
                    )
                    self._assert_live_oracle(r, v76_oracle)
                    self.assertEqual(r["snapshot_read_results"], mvcc_oracle["snapshot_reads"])
                    self.assertEqual(r["heap_allocs_during_exec"], 0)
                    self.assertEqual(r["slab_overflows"], 0)

    def test_v98_asan_ubsan_clean(self):
        ops, events, rdim = gen_adversarial_mvcc_holdout(seed=98999)
        chk = run_v98_asan_ubsan_check(ops, events, reg_dim=rdim, n_shards=4)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
