"""Fast Unit, Oracle, Nyquist Micro-Window, Super-Plan Fusion & ASan/UBSan tests for GPU-Native OS v9.5."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v87.experiment import gen_uniform_stream
from experiments.v91.experiment import (
    gen_high_freq_alternating_negctrl,
    gen_phase_shift_4regime_stream,
)
from experiments.v95.experiment import gen_adversarial_random_cold_negctrl
from experiments.v95.runtime import (
    V95_ENGINE_SUBCHUNK_FUSED_SIMD,
    V95_ENGINE_V93_UNIFIED_BASELINE,
    V95_SIMD_SCALAR,
    V95_SIMD_SSE2_128,
    V95_SIMD_SWAR64,
    run_v95_asan_ubsan_check,
    run_v95_subchunk_fused,
)


class TestV95SubchunkFusedAdaptiveOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_tx_boundary_and_micro_window_bit_exact_all_simd_modes(self):
        for seed in (951, 952):
            prog, rdim = generate_v76_tx_holdout(seed=seed)
            oracle = eval_v76_flat_vm_oracle(prog, reg_dim=rdim)
            for sm in (V95_SIMD_SCALAR, V95_SIMD_SWAR64, V95_SIMD_SSE2_128):
                for reuse in (1, 4):
                    res = run_v95_subchunk_fused(
                        prog, reg_dim=rdim, n_shards=4,
                        init_total_cap=1024, max_total_cap=16384,
                        engine_mode=V95_ENGINE_SUBCHUNK_FUSED_SIMD,
                        simd_mode=sm, prefetch_dist=8,
                        expected_reuse=reuse, chunk_ops=128,
                        direct_serial_max_ops=32, par_dispatch_min_ops=64,
                        micro_win_ops=32, micro_dup_thresh=0.15, fuse_reuse_min=2,
                        n_compile_trials=1, n_exec_trials=1,
                    )
                    self._assert_oracle(res, oracle)
                    self.assertEqual(res["heap_allocs_during_exec"], 0)

    def test_nyquist_micro_window_coalescer_breaks_chunk_limit(self):
        # 256-op alternating hot/cold inside 8192-op chunks: v9.3 misses all bursts (Coal=0),
        # while v9.5 isolates and coalesces hot micro-windows and bypasses cold ones.
        alt = gen_high_freq_alternating_negctrl(n_ops=16384, phase_len=256, seed=953)
        oracle = eval_v76_flat_vm_oracle(alt, reg_dim=16)

        r93 = run_v95_subchunk_fused(
            alt, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            engine_mode=V95_ENGINE_V93_UNIFIED_BASELINE,
            expected_reuse=1, chunk_ops=8192,
            n_compile_trials=1, n_exec_trials=1,
        )
        r95 = run_v95_subchunk_fused(
            alt, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            engine_mode=V95_ENGINE_SUBCHUNK_FUSED_SIMD,
            expected_reuse=1, chunk_ops=8192,
            micro_win_ops=256, micro_dup_thresh=0.25,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r93, oracle)
        self._assert_oracle(r95, oracle)
        self.assertEqual(r93["out_kv_ops"], 16384)
        self.assertGreater(r95["micro_windows_scanned"], 0)
        self.assertGreater(r95["micro_windows_coalesced"], 0)
        self.assertLess(r95["micro_windows_coalesced"], r95["micro_windows_scanned"])
        self.assertLess(r95["out_kv_ops"], 10000)

    def test_adversarial_cold_stream_bypasses_all_micro_windows(self):
        cold = gen_adversarial_random_cold_negctrl(n_ops=16384, seed=954)
        oracle = eval_v76_flat_vm_oracle(cold, reg_dim=16)
        r = run_v95_subchunk_fused(
            cold, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            engine_mode=V95_ENGINE_SUBCHUNK_FUSED_SIMD,
            expected_reuse=1, chunk_ops=8192,
            micro_win_ops=256, micro_dup_thresh=0.25,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r, oracle)
        self.assertGreater(r["micro_windows_scanned"], 0)
        self.assertEqual(r["micro_windows_coalesced"], 0)
        self.assertEqual(r["out_kv_ops"], 16384)
        self.assertEqual(r["heap_allocs_during_exec"], 0)

    def test_reuse_aware_adjacent_chunk_super_plan_fusion(self):
        prog = gen_phase_shift_4regime_stream(
            cold_ops=16384, hot_ops=16384, n_tx=30, ops_per_tx=128,
            snap_epochs=16, snap_ops_per_epoch=256, seed=955,
        )
        oracle = eval_v76_flat_vm_oracle(prog, reg_dim=16)

        r93 = run_v95_subchunk_fused(
            prog, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            engine_mode=V95_ENGINE_V93_UNIFIED_BASELINE,
            expected_reuse=8, chunk_ops=4096,
            direct_serial_max_ops=2048, par_dispatch_min_ops=16384,
            n_compile_trials=1, n_exec_trials=1,
        )
        r95 = run_v95_subchunk_fused(
            prog, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            engine_mode=V95_ENGINE_SUBCHUNK_FUSED_SIMD,
            expected_reuse=8, chunk_ops=4096,
            direct_serial_max_ops=2048, par_dispatch_min_ops=16384,
            micro_win_ops=256, micro_dup_thresh=0.25, fuse_reuse_min=2,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r93, oracle)
        self._assert_oracle(r95, oracle)
        # Adjacent COPY32 chunks fuse, dramatically cutting parallel worker dispatches
        self.assertGreater(r95["chunks_fused_count"], 0)
        self.assertLess(r95["fused_super_plans"], r95["total_chunks"])
        self.assertLess(r95["epochs_run_parallel"], r93["epochs_run_parallel"])
        # Mid-stream coalescing & snapshot elision are preserved
        self.assertGreater(r95["chunks_coal_on"], 0)
        self.assertGreater(r95["snapshots_elided"], 0)
        self.assertEqual(r95["heap_allocs_during_exec"], 0)

    def test_strict_ram_cap_compliance(self):
        uni = gen_uniform_stream(n_ops=32768, n_unique=8192, seed=956)
        oracle = eval_v76_flat_vm_oracle(uni, reg_dim=16)
        budget = 64 * 1024
        r = run_v95_subchunk_fused(
            uni, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            engine_mode=V95_ENGINE_SUBCHUNK_FUSED_SIMD,
            expected_reuse=1, chunk_ops=4096,
            direct_serial_max_ops=1024, par_dispatch_min_ops=2048,
            plan_mem_budget_bytes=budget,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r, oracle)
        self.assertLessEqual(r["plan_peak_scatter_bytes"], budget)
        self.assertTrue(r["ram_cap_triggered"])

    def test_v95_asan_ubsan_clean(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=958)
        chk = run_v95_asan_ubsan_check(
            tx_prog, reg_dim=tx_r, n_shards=4, chunk_ops=128,
            par_dispatch_min_ops=64, expected_reuse=4,
            plan_mem_budget_bytes=0, micro_win_ops=64, micro_dup_thresh=0.15, fuse_reuse_min=2,
        )
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
