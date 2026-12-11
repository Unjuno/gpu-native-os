"""Verification test suite for v9.4 (GNO-COMP-SCC-COSTMODEL-OS-IR)."""

from __future__ import annotations

import unittest
from pathlib import Path

from experiments.v94_comp_scc_costmodel_os.experiment import (
    build_multi_scc_cycle_prog,
    build_scc_chain_tx_prog,
    build_scc_wcc_tx_prog,
    make_stream_deep_cold_scans,
    make_stream_hot_zipf_scc,
    make_stream_hotpatch_churn,
    make_stream_mixed_batch_regime,
    make_stream_mixed_syscalls,
    make_stream_multi_scc_cycle_burst,
    make_stream_multi_scc_wcc_tx,
    make_stream_scan_thrash,
    make_stream_small_batch_burst,
)
from experiments.v94_comp_scc_costmodel_os.runtime import (
    CU_SRC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V86_COLD_NOCACHE,
    MODE_M2_V91_EAGER_L1L2,
    MODE_M3_V93_COSTMODEL_JIT,
    MODE_M4_V94_COMP_SCC,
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


class TestV94CompScc(unittest.TestCase):
    def test_bit_exact_all_modes_and_tiers(self) -> None:
        streams = [
            make_stream_hot_zipf_scc(n_dispatches=16, B=64, mem_words=128),
            make_stream_mixed_syscalls(n_dispatches=16, B=64, mem_words=128),
            make_stream_scan_thrash(n_cycles=3, B=64, mem_words=128),
            make_stream_hotpatch_churn(n_epochs=3, B=64, mem_words=128),
            make_stream_small_batch_burst(n_dispatches=16, B=32, mem_words=64),
            make_stream_mixed_batch_regime(n_rounds=2, batch_sizes=(32, 64, 128, 256, 512), mem_words=128, mem_seed=9450),
            make_stream_deep_cold_scans(n_rounds=3, mem_words=128, mem_seed=9451),
            make_stream_multi_scc_wcc_tx(n_dispatches=16, B=64, mem_words=128, mem_seed=9452),
            make_stream_multi_scc_cycle_burst(n_dispatches=12, B=64, mem_words=128, mem_seed=9453),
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
                    MODE_M3_V93_COSTMODEL_JIT,
                    MODE_M4_V94_COMP_SCC,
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

    def test_innovation_a_wcc_fusibility_relaxation(self) -> None:
        # Disconnected 6x(2x2) SCCs: r=12, K=24 -> r^2=144 > 48 (M3 rejects), sum(r_c^2)=24 <= 48 (M4 fuses!)
        # Chained 5-cluster SCC: 1 connected component r=11, K=25 -> r^2=121 > 50 (both M3 and M4 reject!)
        progs = [
            build_scc_wcc_tx_prog(9401, version=1, salt=1),
            build_scc_chain_tx_prog(9402, version=1, salt=2),
        ]
        dispatches = [
            DispatchSpec(0, [0] * 128, None, 9411),  # B*K_affine = 128*24 = 3072 >= 2048 -> Direct Tier-1 in M4!
            DispatchSpec(0, [0] * 128, None, 9412),
            DispatchSpec(1, [0] * 128, None, 9413),
            DispatchSpec(1, [0] * 128, None, 9414),
        ]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9410)
        ps = PreparedStream(progs, dispatches, 128, 9410)
        pol = default_policy()

        r3 = ps.run(MODE_M3_V93_COSTMODEL_JIT, policy=pol)
        r4 = ps.run(MODE_M4_V94_COMP_SCC, policy=pol)

        self.assertEqual(r3.wcc_relaxed_fusions, 0)
        self.assertEqual(r3.tier1_direct_compiles, 0)  # K_affine=0 under monolithic r^2<=2K
        self.assertEqual(r4.wcc_relaxed_fusions, 1)    # Only prog 0 fused; chained prog 1 still rejected!
        self.assertEqual(r4.tier1_direct_compiles, 1)  # prog 0 triggered direct Tier-1 via WCC K_affine=24
        self.assertGreater(r4.total_scc_fused, 0)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_innovation_b_wcc_block_diagonal_dyadic_cycle_squaring(self) -> None:
        # 6 disconnected 2x2 cycles (d_act=12): mono = 12*12*13 = 1872/sq vs wcc = 6*(2*2*3) = 72/sq (26.0x reduction)
        # 5 disconnected 3x3 cycles (d_act=15): mono = 15*15*16 = 3600/sq vs wcc = 5*(3*3*4) = 180/sq (20.0x reduction)
        progs = [
            build_multi_scc_cycle_prog(9421, version=1, salt=1, n_clusters=6, cluster_dim=2),
            build_multi_scc_cycle_prog(9422, version=1, salt=2, n_clusters=5, cluster_dim=3),
        ]
        dispatches = [
            DispatchSpec(0, [0] * 128, [32] * 128, 9421),
            DispatchSpec(1, [0] * 128, [32] * 128, 9422),
        ]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9420)
        ps = PreparedStream(progs, dispatches, 128, 9420)
        pol = default_policy()

        r2 = ps.run(MODE_M2_V91_EAGER_L1L2, policy=pol)
        r4 = ps.run(MODE_M4_V94_COMP_SCC, policy=pol)

        # For trip=32, need_bits=6 -> 5 squarings per cycle:
        # prog 0: 5 * 1872 = 9360 mono, 5 * 72 = 360 wcc
        # prog 1: 5 * 3600 = 18000 mono, 5 * 180 = 900 wcc
        self.assertEqual(r2.cycle_power_macs_monolithic, 9360 + 18000)
        self.assertEqual(r2.cycle_power_macs_wcc, 9360 + 18000)
        self.assertEqual(r4.cycle_power_macs_monolithic, 9360 + 18000)
        self.assertEqual(r4.cycle_power_macs_wcc, 360 + 900)
        self.assertGreater(r4.cycle_power_macs_monolithic / r4.cycle_power_macs_wcc, 20.0)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_innovation_c_sticky_tier1_hotpatch_recompile(self) -> None:
        # 4 version epochs of build_scc_wcc_tx_prog (K_affine=24 in M4) at B=64:
        #   64 * 24 = 1536 < 2048 -> normally Tier-0 on cold miss!
        #   Epoch 1: miss -> Tier-0, hit 2 -> upgrades to Tier-1.
        #   Epochs 2, 3, 4: version invalidation evicts hot Tier-1 -> Sticky-Tier-1 immediately recompiles to Tier-1!
        progs = [build_scc_wcc_tx_prog(9430, version=ep, salt=ep) for ep in range(1, 5)]
        dispatches = []
        seed = 9430
        for ep in range(4):
            for _ in range(3):
                dispatches.append(DispatchSpec(ep, [0] * 64, None, seed))
                seed += 11
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9439)
        ps = PreparedStream(progs, dispatches, 128, 9439)

        pol_sticky_on = default_policy(enable_sticky_tier1_hotpatch=1, cold_scc_bk_thresh=2048, cold_scc_min_b=64, promote_hits=2)
        pol_sticky_off = default_policy(enable_sticky_tier1_hotpatch=0, cold_scc_bk_thresh=2048, cold_scc_min_b=64, promote_hits=2)

        r4_on = ps.run(MODE_M4_V94_COMP_SCC, policy=pol_sticky_on)
        r4_off = ps.run(MODE_M4_V94_COMP_SCC, policy=pol_sticky_off)

        self.assertEqual(r4_on.version_invalidations, 3)
        self.assertEqual(r4_on.sticky_tier1_recompiles, 3)
        self.assertEqual(r4_on.tier0_compiles, 1)          # Only Epoch 1 cold miss is Tier-0
        self.assertEqual(r4_on.tier1_direct_compiles, 3)   # Epochs 2..4 directly Tier-1 via sticky hot-patch
        self.assertEqual(r4_on.tier1_upgrades, 1)          # Only Epoch 1 upgraded

        self.assertEqual(r4_off.version_invalidations, 3)
        self.assertEqual(r4_off.sticky_tier1_recompiles, 0)
        self.assertEqual(r4_off.tier0_compiles, 4)         # Without sticky, all 4 epochs drop back to Tier-0
        self.assertEqual(r4_off.tier1_direct_compiles, 0)

        self.assertEqual(r4_on.stream_xor_64, exp_sx)
        self.assertEqual(r4_on.final_mem_xor_64, exp_mx)
        self.assertEqual(r4_off.stream_xor_64, exp_sx)
        self.assertEqual(r4_off.final_mem_xor_64, exp_mx)

    def test_presized_wave_arena_single_alloc_on_mixed_batch_regime(self) -> None:
        sc = make_stream_mixed_batch_regime(n_rounds=4, batch_sizes=(64, 128, 256, 512, 1024), mem_words=256)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        pol = default_policy()
        r2 = ps.run(MODE_M2_V91_EAGER_L1L2, policy=pol)
        r3 = ps.run(MODE_M3_V93_COSTMODEL_JIT, policy=pol)
        r4 = ps.run(MODE_M4_V94_COMP_SCC, policy=pol)
        self.assertEqual(r2.workspace_allocs, 5)
        self.assertEqual(r3.workspace_allocs, 1)
        self.assertEqual(r4.workspace_allocs, 1)
        self.assertEqual(r4.stream_xor_64, r2.stream_xor_64)
        self.assertEqual(r4.final_mem_xor_64, r2.final_mem_xor_64)

    def test_avx512_unfused_soa_non_multiple_of_8_tails(self) -> None:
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
        pol = default_policy(cold_scc_bk_thresh=10_000_000, cold_scc_min_b=10_000, promote_hits=100)
        for B in (1, 7, 13, 65):
            dispatches = [DispatchSpec(0, [0] * B, None, 9500 + B)]
            exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 64, 9599)
            ps = PreparedStream(progs, dispatches, 64, 9599)
            for tier in ("native", "avx2", "scalar"):
                for m in (MODE_M0_SCALAR_SERIAL, MODE_M3_V93_COSTMODEL_JIT, MODE_M4_V94_COMP_SCC):
                    res = ps.run(m, policy=pol, tier=tier)
                    self.assertEqual(res.stream_xor_64, exp_sx, f"tail mismatch B={B} tier={tier} mode={m}")
                    self.assertEqual(res.final_mem_xor_64, exp_mx, f"tail mem mismatch B={B} tier={tier} mode={m}")
                    if m == MODE_M4_V94_COMP_SCC:
                        self.assertEqual(res.tier0_compiles, 1)
                        self.assertEqual(res.workspace_allocs, 1)

    def test_cuda_megakernel_honesty_marker(self) -> None:
        text = Path(CU_SRC).read_text(encoding="utf-8")
        self.assertIn("physical_gpu_ready = false", text)


if __name__ == "__main__":
    unittest.main()
