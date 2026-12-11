"""Fast Unit & ASan/UBSan tests for GPU-Native OS v9.3 (`GNO-V93-UNIFIED-CHUNK-SIMD-OS`)."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v87.experiment import gen_uniform_stream
from experiments.v90.experiment import gen_hidden_hot_burst_negctrl
from experiments.v91.experiment import gen_phase_shift_4regime_stream
from experiments.v92.experiment import gen_high_load_collision_stream
from experiments.v93.runtime import (
    V93_ENGINE_UNIFIED_CHUNK_SIMD,
    V93_SIMD_SCALAR,
    V93_SIMD_SSE2_128,
    V93_SIMD_SWAR64,
    run_v93_asan_ubsan_check,
    run_v93_unified,
)


class TestV93UnifiedChunkSimdOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_tx_boundary_chunk_splitting_bit_exact_all_simd_modes(self):
        # Small chunk_ops forces frequent splits across TX_BEGIN/COMMIT/ABORT/SNAPSHOT/CRASH_RECOVER + IPC_PUSH
        for seed in (931, 932):
            prog, rdim = generate_v76_tx_holdout(seed=seed)
            oracle = eval_v76_flat_vm_oracle(prog, reg_dim=rdim)
            for sm in (V93_SIMD_SCALAR, V93_SIMD_SWAR64, V93_SIMD_SSE2_128):
                for pmin in (64, 512):
                    res = run_v93_unified(
                        prog, reg_dim=rdim, n_shards=4,
                        init_total_cap=1024, max_total_cap=16384,
                        engine_mode=V93_ENGINE_UNIFIED_CHUNK_SIMD,
                        simd_mode=sm, prefetch_dist=8,
                        expected_reuse=1, chunk_ops=128,
                        direct_serial_max_ops=32, par_dispatch_min_ops=pmin,
                        n_compile_trials=1, n_exec_trials=1,
                    )
                    self._assert_oracle(res, oracle)
                    self.assertEqual(res["heap_allocs_during_exec"], 0)

    def test_midstream_mode_switching_on_phase_shift_4regime(self):
        prog = gen_phase_shift_4regime_stream(
            cold_ops=8192, hot_ops=8192, n_tx=30, ops_per_tx=128,
            snap_epochs=16, snap_ops_per_epoch=256, seed=934,
        )
        oracle = eval_v76_flat_vm_oracle(prog, reg_dim=16)

        # 1-shot adaptive: uses DIRECT_SERIAL_SIMD (0 KiB scatter RAM) + toggles coalescing mid-stream
        r_x1 = run_v93_unified(
            prog, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            engine_mode=V93_ENGINE_UNIFIED_CHUNK_SIMD,
            simd_mode=V93_SIMD_SSE2_128, prefetch_dist=8,
            expected_reuse=1, chunk_ops=4096,
            direct_serial_max_ops=2048, par_dispatch_min_ops=16384,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_x1, oracle)
        self.assertEqual(r_x1["plan_peak_scatter_bytes"], 0)
        self.assertGreater(r_x1["chunks_direct"], 0)
        self.assertGreater(r_x1["chunks_coal_on"], 0)
        self.assertLess(r_x1["chunks_coal_on"], r_x1["total_chunks"])
        self.assertGreater(r_x1["snapshots_elided"], 0)

        # Multi-reuse (x8): mixes DIRECT_SERIAL_SIMD (TX barrier phase) AND COPY32_PAR_SIMD (bulk phases)
        r_x8 = run_v93_unified(
            prog, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            engine_mode=V93_ENGINE_UNIFIED_CHUNK_SIMD,
            simd_mode=V93_SIMD_SSE2_128, prefetch_dist=8,
            expected_reuse=8, chunk_ops=4096,
            direct_serial_max_ops=2048, par_dispatch_min_ops=16384,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_x8, oracle)
        self.assertGreater(r_x8["chunks_direct"], 0)
        self.assertGreater(r_x8["chunks_copy32"], 0)
        self.assertGreater(r_x8["chunks_coal_on"], 0)

    def test_hidden_burst_ram_cap_and_high_load_collision(self):
        # 1. Catch v9.0's hidden hot burst mid-stream
        hb = gen_hidden_hot_burst_negctrl(n_ops=32768, seed=935)
        hb_o = eval_v76_flat_vm_oracle(hb, reg_dim=16)
        r_hb = run_v93_unified(
            hb, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            engine_mode=V93_ENGINE_UNIFIED_CHUNK_SIMD,
            simd_mode=V93_SIMD_SSE2_128, prefetch_dist=8,
            expected_reuse=1, chunk_ops=4096,
            direct_serial_max_ops=2048, par_dispatch_min_ops=16384,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_hb, hb_o)
        self.assertGreater(r_hb["chunks_coal_on"], 0)
        self.assertLess(r_hb["out_kv_ops"], r_hb["orig_kv_ops"])

        # 2. Strict RAM cap compliance: forced parallel (par_dispatch_min_ops=2048) under 64 KiB cap -> REF8_PAR_SIMD <= 64 KiB
        uni = gen_uniform_stream(n_ops=32768, n_unique=8192, seed=936)
        uni_o = eval_v76_flat_vm_oracle(uni, reg_dim=16)
        budget = 64 * 1024
        r_ram = run_v93_unified(
            uni, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            engine_mode=V93_ENGINE_UNIFIED_CHUNK_SIMD,
            simd_mode=V93_SIMD_SSE2_128, prefetch_dist=8,
            expected_reuse=1, chunk_ops=4096,
            direct_serial_max_ops=1024, par_dispatch_min_ops=2048,
            plan_mem_budget_bytes=budget,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_ram, uni_o)
        self.assertLessEqual(r_ram["plan_peak_scatter_bytes"], budget)
        self.assertGreater(r_ram["chunks_ref8"], 0)
        self.assertTrue(r_ram["ram_cap_triggered"])

        # 3. High-load collision table (~75% occupancy) bit-exactness across SSE2_128 and SWAR64
        coll = gen_high_load_collision_stream(n_ops=16384, n_unique=6144, seed=937)
        coll_o = eval_v76_flat_vm_oracle(coll, reg_dim=16)
        for sm in (V93_SIMD_SWAR64, V93_SIMD_SSE2_128):
            r_c = run_v93_unified(
                coll, reg_dim=16, n_shards=4,
                init_total_cap=8192, max_total_cap=8192,
                rehash_occ_pct=85, shrink_load_pct=0,
                engine_mode=V93_ENGINE_UNIFIED_CHUNK_SIMD,
                simd_mode=sm, prefetch_dist=8,
                expected_reuse=1, chunk_ops=4096,
                n_compile_trials=1, n_exec_trials=1,
            )
            self._assert_oracle(r_c, coll_o)
            self.assertEqual(r_c["dropped_inserts"], 0)

    def test_v93_asan_ubsan_clean(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=938)
        chk = run_v93_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=4, chunk_ops=128, par_dispatch_min_ops=64, plan_mem_budget_bytes=1024)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
