"""Verification test suite for v9.3 (GNO-COSTMODEL-JIT-ARENA-OS-IR)."""

from __future__ import annotations

import unittest
from pathlib import Path

from experiments.v93_costmodel_jit_arena_os.experiment import (
    build_fusible_affine_oneshot_prog,
    make_stream_deep_cold_scans,
    make_stream_hot_zipf_scc,
    make_stream_hotpatch_churn,
    make_stream_large_batch_compute,
    make_stream_mixed_batch_regime,
    make_stream_mixed_syscalls,
    make_stream_scan_thrash,
    make_stream_small_batch_burst,
)
from experiments.v93_costmodel_jit_arena_os.runtime import (
    CU_SRC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V86_COLD_NOCACHE,
    MODE_M2_V91_EAGER_L1L2,
    MODE_M3_V92_FIXED_B_LAZY,
    MODE_M4_V93_COSTMODEL_JIT,
    OP_ADD,
    OP_ADDI,
    OP_AND,
    OP_ANDI,
    OP_LOAD_IND,
    OP_LOADI,
    OP_MAC,
    OP_MULI,
    OP_OR,
    OP_STORE_IND,
    OP_SUB,
    OP_XOR,
    OP_XORI,
    BlockSpec,
    DispatchSpec,
    PreparedStream,
    ProgramSpec,
    TERM_HALT,
    default_policy,
    pure_python_stream_oracle,
)


class TestV93CostModelJIT(unittest.TestCase):
    def test_bit_exact_all_modes_and_tiers(self) -> None:
        streams = [
            make_stream_hot_zipf_scc(n_dispatches=16, B=64, mem_words=128),
            make_stream_mixed_syscalls(n_dispatches=16, B=64, mem_words=128),
            make_stream_scan_thrash(n_cycles=3, B=64, mem_words=128),
            make_stream_hotpatch_churn(n_epochs=3, B=64, mem_words=128),
            make_stream_small_batch_burst(n_dispatches=16, B=32, mem_words=64),
            make_stream_mixed_batch_regime(n_rounds=2, batch_sizes=(32, 64, 128, 256, 512), mem_words=128, mem_seed=9350),
            make_stream_deep_cold_scans(n_rounds=3, mem_words=128, mem_seed=9351),
        ]
        pol_def = default_policy()
        for sc in streams:
            exp_sx, exp_mx = pure_python_stream_oracle(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
            ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
            for tier in ("native", "avx2", "scalar"):
                for m in (
                    MODE_M0_SCALAR_SERIAL,
                    MODE_M1_V86_COLD_NOCACHE,
                    MODE_M2_V91_EAGER_L1L2,
                    MODE_M3_V92_FIXED_B_LAZY,
                    MODE_M4_V93_COSTMODEL_JIT,
                ):
                    res = ps.run(m, policy=pol_def, tier=tier)
                    self.assertEqual(
                        res.stream_xor_64,
                        exp_sx,
                        f"stream_xor_64 mismatch stream={sc.name} tier={tier} mode={m}",
                    )
                    self.assertEqual(
                        res.final_mem_xor_64,
                        exp_mx,
                        f"final_mem_xor_64 mismatch stream={sc.name} tier={tier} mode={m}",
                    )

    def test_presized_wave_arena_single_alloc_on_mixed_batch_regime(self) -> None:
        sc = make_stream_mixed_batch_regime(n_rounds=4, batch_sizes=(64, 128, 256, 512, 1024), mem_words=256)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        pol = default_policy()
        r2 = ps.run(MODE_M2_V91_EAGER_L1L2, policy=pol)
        r3 = ps.run(MODE_M3_V92_FIXED_B_LAZY, policy=pol)
        r4 = ps.run(MODE_M4_V93_COSTMODEL_JIT, policy=pol)
        # Incremental WaveArena in M2/M3 grows 64->128->256->512->1024 (5 allocs); M4 pre-sizes max_B once (1 alloc)
        self.assertEqual(r2.workspace_allocs, 5)
        self.assertEqual(r3.workspace_allocs, 5)
        self.assertEqual(r4.workspace_allocs, 1)
        self.assertEqual(r4.stream_xor_64, r2.stream_xor_64)
        self.assertEqual(r4.final_mem_xor_64, r2.final_mem_xor_64)

    def test_bilinear_bk_costmodel_gating_behavior(self) -> None:
        # Three distinct one-shot programs with K_affine = 48, 24, 16 respectively:
        #   - prog0 (K=48) at B=32:  B < min_b(64) -> Tier-0
        #   - prog1 (K=24) at B=64:  64 * 24 = 1536 < 2048 -> Tier-0
        #   - prog2 (K=24) at B=128: 128 * 24 = 3072 >= 2048 -> Direct Tier-1
        #   - prog3 (K=16) at B=256: 256 * 16 = 4096 >= 2048 -> Direct Tier-1
        # Plus a repeat hit of prog1 (originally Tier-0 at B=64) at B=128 with promote_hits=5:
        #   - 128 * 24 = 3072 >= 2048 -> in-place Tier-1 upgrade on hit!
        progs = [
            build_fusible_affine_oneshot_prog(9000, salt=1, n_rounds=12),  # K_affine=48
            build_fusible_affine_oneshot_prog(9001, salt=2, n_rounds=6),   # K_affine=24
            build_fusible_affine_oneshot_prog(9002, salt=3, n_rounds=6),   # K_affine=24
            build_fusible_affine_oneshot_prog(9003, salt=4, n_rounds=4),   # K_affine=16
        ]
        dispatches = [
            DispatchSpec(0, [0] * 32, None, 9301),
            DispatchSpec(1, [0] * 64, None, 9302),
            DispatchSpec(2, [0] * 128, None, 9303),
            DispatchSpec(3, [0] * 256, None, 9304),
            DispatchSpec(1, [0] * 128, None, 9305),  # Hit on Tier-0 prog1 with B*K >= 2048 -> upgrade!
        ]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9390)
        ps = PreparedStream(progs, dispatches, 128, 9390)
        pol = default_policy(cold_scc_bk_thresh=2048, cold_scc_min_b=64, promote_hits=5)

        r3 = ps.run(MODE_M3_V92_FIXED_B_LAZY, policy=pol)
        r4 = ps.run(MODE_M4_V93_COSTMODEL_JIT, policy=pol)

        # In M3 (fixed B < 512), all 4 misses compile Tier-0 and the repeat hit at B=128 stays Tier-0
        self.assertEqual(r3.tier0_compiles, 4)
        self.assertEqual(r3.tier1_direct_compiles, 0)
        self.assertEqual(r3.tier1_upgrades, 0)

        # In M4 (bilinear B*K_affine), prog0(B=32) & prog1(B=64) -> Tier-0; prog2(B=128) & prog3(B=256) -> Direct Tier-1;
        # repeat hit of prog1 at B=128 -> Tier-1 upgrade!
        self.assertEqual(r4.tier0_compiles, 2)
        self.assertEqual(r4.tier1_direct_compiles, 2)
        self.assertEqual(r4.tier1_upgrades, 1)
        self.assertEqual(r4.workspace_allocs, 1)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_hotpatch_version_epoch_invalidation_exact(self) -> None:
        sc = make_stream_hotpatch_churn(n_epochs=4, B=64, mem_words=128)
        exp_sx, exp_mx = pure_python_stream_oracle(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        r4 = ps.run(MODE_M4_V93_COSTMODEL_JIT, policy=default_policy())
        self.assertEqual(r4.version_invalidations, 12)
        self.assertEqual(r4.workspace_allocs, 1)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_avx512_unfused_soa_non_multiple_of_8_tails(self) -> None:
        """Verify bit-exactness across all 11 AVX-512DQ vectorized opcodes for B = 1, 7, 13, 65."""
        instrs = [
            (OP_LOADI, 2, 0, 0x123456789ABCDEF1),
            (OP_ADDI, 2, 0, 0x0FEDCBA987654321),
            (OP_MULI, 2, 0, 0x9E3779B97F4A7C15),
            (OP_ADD, 3, 2, 0),
            (OP_SUB, 4, 3, 0),
            (OP_MAC, 5, 4, 0xBF58476D1CE4E5B9),
            (OP_XOR, 6, 5, 0),
            (OP_XORI, 6, 0, 0xA5A5A5A55A5A5A5A),
            (OP_AND, 7, 6, 0),
            (OP_ANDI, 7, 0, 0xFFFFFFFF0000FFFF),
            (OP_OR, 8, 7, 0),
            (OP_ANDI, 9, 8, 0x3F),
            (OP_LOAD_IND, 10, 9, 0),
            (OP_ADD, 10, 8, 0),
            (OP_STORE_IND, 9, 10, 0),
        ]
        progs = [ProgramSpec(prog_id=9901, prog_version=1, blocks=[BlockSpec(instrs, TERM_HALT)], max_steps=4)]
        # Force Tier-0 (cold_scc_bk_thresh huge, promote_hits huge) so exec_unfused_segment_soa runs for every batch
        pol = default_policy(cold_scc_bk_thresh=10_000_000, cold_scc_min_b=10_000, promote_hits=100)
        for B in (1, 7, 13, 65):
            dispatches = [DispatchSpec(0, [0] * B, None, 9500 + B)]
            exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 64, 9599)
            ps = PreparedStream(progs, dispatches, 64, 9599)
            for tier in ("native", "avx2", "scalar"):
                for m in (MODE_M0_SCALAR_SERIAL, MODE_M3_V92_FIXED_B_LAZY, MODE_M4_V93_COSTMODEL_JIT):
                    res = ps.run(m, policy=pol, tier=tier)
                    self.assertEqual(res.stream_xor_64, exp_sx, f"tail mismatch B={B} tier={tier} mode={m}")
                    self.assertEqual(res.final_mem_xor_64, exp_mx, f"tail mem mismatch B={B} tier={tier} mode={m}")
                    if m == MODE_M4_V93_COSTMODEL_JIT:
                        self.assertEqual(res.tier0_compiles, 1)
                        self.assertEqual(res.workspace_allocs, 1)

    def test_cuda_megakernel_honesty_marker(self) -> None:
        text = Path(CU_SRC).read_text(encoding="utf-8")
        self.assertIn("physical_gpu_ready = false", text)


if __name__ == "__main__":
    unittest.main()
