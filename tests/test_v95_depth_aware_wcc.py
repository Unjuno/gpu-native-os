"""Verification test suite for v9.5 (GNO-DEPTH-AWARE-WCC-OS-IR)."""

from __future__ import annotations

import unittest
from pathlib import Path

from experiments.v95_depth_aware_wcc_os.experiment import (
    build_deep_1scc_chain_affine_prog,
    build_deep_multi_scc_2x2_prog,
    build_fusible_affine_oneshot_prog,
    build_multi_scc_cycle_prog,
    build_scc_chain_tx_prog,
    build_scc_wcc_tx_prog,
    make_stream_deep_cold_scans,
    make_stream_deep_multi_scc_affine,
    make_stream_hot_zipf_scc,
    make_stream_hotpatch_churn,
    make_stream_mixed_batch_regime,
    make_stream_mixed_syscalls,
    make_stream_multi_scc_cycle_burst,
    make_stream_multi_scc_wcc_tx,
    make_stream_rapid_hotpatch_churn,
    make_stream_scan_thrash,
    make_stream_small_batch_burst,
)
from experiments.v95_depth_aware_wcc_os.runtime import (
    CU_SRC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V90_UNIFIED_NOCACHE,
    MODE_M2_V93_COSTMODEL_JIT,
    MODE_M3_V94_COMP_SCC,
    MODE_M4_V95_DEPTH_WCC,
    OP_ADD,
    OP_ADDI,
    OP_AND,
    OP_ANDI,
    OP_LOAD_IND,
    OP_LOADI,
    OP_MAC,
    OP_MOV,
    OP_MULI,
    OP_OR,
    OP_STORE_IND,
    OP_SUB,
    OP_SWAP,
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


class TestV95DepthAwareWcc(unittest.TestCase):
    def test_bit_exact_all_modes_and_tiers(self) -> None:
        streams = [
            make_stream_hot_zipf_scc(n_dispatches=16, B=64, mem_words=128),
            make_stream_mixed_syscalls(n_dispatches=16, B=64, mem_words=128),
            make_stream_scan_thrash(n_cycles=3, B=64, mem_words=128),
            make_stream_hotpatch_churn(n_epochs=3, B=64, mem_words=128),
            make_stream_small_batch_burst(n_dispatches=16, B=32, mem_words=64),
            make_stream_mixed_batch_regime(n_rounds=2, batch_sizes=(32, 64, 128, 256, 512), mem_words=128, mem_seed=9550),
            make_stream_deep_cold_scans(n_rounds=3, mem_words=128, mem_seed=9551),
            make_stream_multi_scc_wcc_tx(n_dispatches=16, B=64, mem_words=128, mem_seed=9552),
            make_stream_multi_scc_cycle_burst(n_dispatches=12, B=64, mem_words=128, mem_seed=9553),
            make_stream_deep_multi_scc_affine(n_dispatches=16, B=64, mem_words=128, mem_seed=9554),
            make_stream_rapid_hotpatch_churn(n_churn_epochs=6, B=64, mem_words=128, mem_seed=9555),
        ]
        pol_def = default_policy()
        for sc in streams:
            exp_sx, exp_mx = pure_python_stream_oracle(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
            ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
            for tier in ("native", "avx2", "scalar"):
                for m in (
                    MODE_M0_SCALAR_SERIAL,
                    MODE_M1_V90_UNIFIED_NOCACHE,
                    MODE_M2_V93_COSTMODEL_JIT,
                    MODE_M3_V94_COMP_SCC,
                    MODE_M4_V95_DEPTH_WCC,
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

    def test_innovation_a_depth_gate_rejects_shallow_and_fuses_deep(self) -> None:
        # prog 0: shallow 6x(2x2) WCC (r=12, K=24, K/R=2.0 < 4.0) -> M3 fuses, M4 rejects (wcc_depth_rejected=1)
        # prog 1: deep 8x(2x2) WCC (r=16, K=96, K/R=6.0 >= 4.0)   -> M2 rejects, M3 & M4 fuse (wcc_relaxed_fusions=1)
        # prog 2: chained 1-comp (r=11, K=25, r^2=121 > 50)        -> M2, M3, M4 all reject
        progs = [
            build_scc_wcc_tx_prog(9501, version=1, salt=1),
            build_deep_multi_scc_2x2_prog(9502, version=1, salt=2, n_clusters=8, n_rounds=3),
            build_scc_chain_tx_prog(9503, version=1, salt=3),
        ]
        dispatches = [
            DispatchSpec(0, [0] * 128, None, 9511),
            DispatchSpec(0, [0] * 128, None, 9512),
            DispatchSpec(1, [0] * 128, None, 9513),
            DispatchSpec(1, [0] * 128, None, 9514),
            DispatchSpec(2, [0] * 128, None, 9515),
        ]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9510)
        ps = PreparedStream(progs, dispatches, 128, 9510)
        pol = default_policy()

        r2 = ps.run(MODE_M2_V93_COSTMODEL_JIT, policy=pol)
        r3 = ps.run(MODE_M3_V94_COMP_SCC, policy=pol)
        r4 = ps.run(MODE_M4_V95_DEPTH_WCC, policy=pol)

        self.assertEqual(r2.wcc_relaxed_fusions, 0)
        self.assertEqual(r3.wcc_relaxed_fusions, 2)  # Both shallow prog 0 and deep prog 1 fused in v9.4
        self.assertEqual(r3.wcc_depth_rejected, 0)

        self.assertEqual(r4.wcc_depth_rejected, 1)   # Shallow prog 0 cleanly rejected by depth gate
        self.assertEqual(r4.wcc_relaxed_fusions, 1)  # Deep prog 1 fused!
        self.assertEqual(r4.wcc_cycle_unlocked, 0)   # Non-cycle stream
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_innovation_a_cycle_gate_unlocks_shallow_wcc_cycles(self) -> None:
        # Multi-SCC LOOP_DEC cycles have K/R = 2.0 < 4.0, yet in_loop_cycle=1 MUST bypass depth floor
        progs = [
            build_multi_scc_cycle_prog(9521, version=1, salt=1, n_clusters=6, cluster_dim=2),
            build_multi_scc_cycle_prog(9522, version=1, salt=2, n_clusters=5, cluster_dim=3),
        ]
        dispatches = [
            DispatchSpec(0, [0] * 128, [32] * 128, 9521),
            DispatchSpec(1, [0] * 128, [32] * 128, 9522),
        ]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9520)
        ps = PreparedStream(progs, dispatches, 128, 9520)
        pol = default_policy()

        r2 = ps.run(MODE_M2_V93_COSTMODEL_JIT, policy=pol)
        r4 = ps.run(MODE_M4_V95_DEPTH_WCC, policy=pol)

        self.assertEqual(r2.tier1_direct_compiles, 0)  # v9.3 misses cycle K_affine under monolithic r^2<=2K
        self.assertEqual(r4.tier1_direct_compiles, 2)  # v9.5 unlocks both cycles directly to Tier-1
        self.assertEqual(r4.wcc_cycle_unlocked, 2)
        self.assertEqual(r4.wcc_relaxed_fusions, 2)
        self.assertEqual(r4.wcc_depth_rejected, 0)
        self.assertEqual(r4.cycle_power_macs_monolithic, 9360 + 18000)
        self.assertEqual(r4.cycle_power_macs_wcc, 360 + 900)
        self.assertGreater(r4.cycle_power_macs_monolithic / r4.cycle_power_macs_wcc, 20.0)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_innovation_b_hysteresis_sticky_tier1_churn_protection(self) -> None:
        # 1) Rapid 1-shot version churn at B=64 (K_affine=24, B*K=1536 < 2048):
        #    Epoch 1 warms (3 hits -> Tier-1, hits_since_compile=2).
        #    Epoch 2 triggers sticky Tier-1 (prev_hits=2 >= 2, fresh hits_since_compile=0).
        #    Epoch 3 invalidates Epoch 2 with prev_hits=0 < 2 -> M3 recompiles Tier-1, M4 skips (sticky_churn_skipped=1)!
        #    Epochs 4..6 stay on Tier-0 in M4, while M3 keeps paying Sticky-Tier-1 on every single epoch!
        progs = [build_fusible_affine_oneshot_prog(9530, salt=ep * 7, n_rounds=6, version=ep) for ep in range(1, 7)]
        dispatches = [
            DispatchSpec(0, [0] * 64, None, 9531),
            DispatchSpec(0, [0] * 64, None, 9532),
            DispatchSpec(0, [0] * 64, None, 9533),
            DispatchSpec(1, [0] * 64, None, 9534),
            DispatchSpec(2, [0] * 64, None, 9535),
            DispatchSpec(3, [0] * 64, None, 9536),
            DispatchSpec(4, [0] * 64, None, 9537),
            DispatchSpec(5, [0] * 64, None, 9538),
        ]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9539)
        ps = PreparedStream(progs, dispatches, 128, 9539)
        pol = default_policy(cold_scc_bk_thresh=2048, cold_scc_min_b=64, promote_hits=2, sticky_min_prev_hits=2)

        r3 = ps.run(MODE_M3_V94_COMP_SCC, policy=pol)
        r4 = ps.run(MODE_M4_V95_DEPTH_WCC, policy=pol)

        self.assertEqual(r3.sticky_tier1_recompiles, 5)
        self.assertEqual(r3.sticky_churn_skipped, 0)
        self.assertEqual(r4.sticky_tier1_recompiles, 1)  # Only Epoch 2 (after 2 warm hits)
        self.assertEqual(r4.sticky_churn_skipped, 1)     # Epoch 3 skipped due to prev_hits=0 < 2
        self.assertGreater(r4.tier0_compiles, r3.tier0_compiles)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

        # 2) Cyclic 1-shot version churn: new_plan_has_cycle bypasses hysteresis!
        cyc_progs = [build_multi_scc_cycle_prog(9540, version=ep, salt=ep, n_clusters=6, cluster_dim=2) for ep in range(1, 5)]
        cyc_dispatches = [
            DispatchSpec(0, [0] * 64, [16] * 64, 9541),
            DispatchSpec(0, [0] * 64, [16] * 64, 9542),
            DispatchSpec(1, [0] * 64, [16] * 64, 9543),
            DispatchSpec(2, [0] * 64, [16] * 64, 9544),
            DispatchSpec(3, [0] * 64, [16] * 64, 9545),
        ]
        exp_csx, exp_cmx = pure_python_stream_oracle(cyc_progs, cyc_dispatches, 128, 9549)
        cps = PreparedStream(cyc_progs, cyc_dispatches, 128, 9549)
        cr4 = cps.run(MODE_M4_V95_DEPTH_WCC, policy=pol)
        self.assertEqual(cr4.sticky_tier1_recompiles, 3)  # All 3 cyclic hot-patches stay sticky Tier-1
        self.assertEqual(cr4.sticky_churn_skipped, 0)
        self.assertEqual(cr4.stream_xor_64, exp_csx)
        self.assertEqual(cr4.final_mem_xor_64, exp_cmx)

    def test_innovation_c_inplace_1scc_edge_cases_and_tails(self) -> None:
        # Exhaustive size-1 SCC edge cases in consumer-before-producer DAG + mixed size-2 SCC:
        #   - r2: c_rr == 0 (LOADI 0 -> zeroing)
        #   - r3: c_rr == 0 (LOADI non-zero)
        #   - r4: c_rr == 0 (MOV from r5 + MAC from r6, no self-dependence)
        #   - r5: c_rr == 1 (ADDI + ADD from r6, consumer of r6!)
        #   - r6: c_rr != 0,1 (MULI 7 + ADDI 13 + MAC from r7, producer for r4 & r5, consumer of r7!)
        #   - r7: c_rr != 0,1 (MULI 11, cst == 0, producer for r6!)
        #   - (r8, r9): size-2 cyclic SCC (SWAP + MAC, must remain on S_tmp!)
        # Total dirty regs r=8, K=36 -> r^2=64 <= 2*36=72 (monolithic fusible!)
        instrs = [
            # Build DAG dependencies where consumer reads producer's old value
            (OP_LOADI, 2, 0, 0),
            (OP_LOADI, 3, 0, 0xCAFEBABE12345678),
            (OP_MOV, 4, 5, 0),
            (OP_MAC, 4, 6, 3),
            (OP_ADDI, 4, 0, 0x101),
            (OP_ADDI, 5, 0, 0x777),
            (OP_ADD, 5, 6, 0),
            (OP_MAC, 5, 7, 5),
            (OP_MULI, 6, 0, 7),
            (OP_ADDI, 6, 0, 13),
            (OP_MAC, 6, 7, 9),
            (OP_MULI, 7, 0, 11),
            # Repeat pure affine ops to ensure K >= 32 (r^2=64 <= 2*K)
            (OP_ADDI, 3, 0, 5),
            (OP_MULI, 3, 0, 3),
            (OP_ADDI, 4, 0, 17),
            (OP_ADD, 4, 7, 0),
            (OP_ADDI, 5, 0, 23),
            (OP_MULI, 6, 0, 5),
            (OP_ADDI, 6, 0, 29),
            (OP_MULI, 7, 0, 13),
            (OP_MULI, 7, 0, 17),
            (OP_ADDI, 4, 0, 31),
            (OP_ADDI, 5, 0, 37),
            (OP_ADDI, 6, 0, 41),
            (OP_MULI, 3, 0, 19),
            (OP_ADDI, 3, 0, 43),
            (OP_LOADI, 2, 0, 0),
            # Mixed size-2 cyclic SCC on (r8, r9)
            (OP_MAC, 8, 9, 5),
            (OP_MAC, 9, 8, 7),
            (OP_SWAP, 8, 9, 0),
            (OP_ADDI, 8, 0, 59),
            (OP_ADDI, 9, 0, 61),
            (OP_MAC, 8, 9, 3),
            (OP_MAC, 9, 8, 11),
            (OP_ADDI, 8, 0, 67),
            (OP_ADDI, 9, 0, 71),
        ]
        progs = [ProgramSpec(prog_id=9560, prog_version=1, blocks=[BlockSpec(instrs, TERM_HALT)], max_steps=4)]
        pol_t1 = default_policy(cold_scc_bk_thresh=1, cold_scc_min_b=1, promote_hits=1)

        for B in (1, 7, 13, 65, 128):
            dispatches = [DispatchSpec(0, [0] * B, None, 9560 + B)]
            exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 64, 9569)
            ps = PreparedStream(progs, dispatches, 64, 9569)
            for tier in ("native", "avx2", "scalar"):
                r3 = ps.run(MODE_M3_V94_COMP_SCC, policy=pol_t1, tier=tier)
                r4 = ps.run(MODE_M4_V95_DEPTH_WCC, policy=pol_t1, tier=tier)
                self.assertEqual(r3.stream_xor_64, exp_sx, f"M3 mismatch B={B} tier={tier}")
                self.assertEqual(r4.stream_xor_64, exp_sx, f"M4 mismatch B={B} tier={tier}")
                self.assertEqual(r4.final_mem_xor_64, exp_mx, f"M4 mem mismatch B={B} tier={tier}")
                self.assertEqual(r3.scc_inplace_1reg_ops, 0)
                self.assertEqual(r3.scc_tmp_copyback_saved, 0)
                self.assertEqual(r4.scc_inplace_1reg_ops, 6)  # r2, r3, r4, r5, r6, r7 are 6 size-1 SCCs!
                self.assertEqual(r4.scc_tmp_copyback_saved, 6 * B)

    def test_avx512_tier0_unfused_tails(self) -> None:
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
            dispatches = [DispatchSpec(0, [0] * B, None, 9570 + B)]
            exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 64, 9579)
            ps = PreparedStream(progs, dispatches, 64, 9579)
            for tier in ("native", "avx2", "scalar"):
                for m in (MODE_M0_SCALAR_SERIAL, MODE_M2_V93_COSTMODEL_JIT, MODE_M4_V95_DEPTH_WCC):
                    res = ps.run(m, policy=pol, tier=tier)
                    self.assertEqual(res.stream_xor_64, exp_sx, f"tail mismatch B={B} tier={tier} mode={m}")
                    self.assertEqual(res.final_mem_xor_64, exp_mx, f"tail mem mismatch B={B} tier={tier} mode={m}")

    def test_deep_1scc_stream_telemetry(self) -> None:
        progs = [build_deep_1scc_chain_affine_prog(9580, version=1, salt=1, n_regs=16, n_rounds=3)]
        dispatches = [DispatchSpec(0, [0] * 128, None, 9581)]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9582)
        ps = PreparedStream(progs, dispatches, 128, 9582)
        r4 = ps.run(MODE_M4_V95_DEPTH_WCC, policy=default_policy())
        self.assertEqual(r4.wcc_relaxed_fusions, 1)
        self.assertEqual(r4.wcc_depth_rejected, 0)
        self.assertGreater(r4.scc_inplace_1reg_ops, 0)
        self.assertGreater(r4.scc_tmp_copyback_saved, 0)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_cuda_megakernel_honesty_marker(self) -> None:
        text = Path(CU_SRC).read_text(encoding="utf-8")
        self.assertIn("physical_gpu_ready = false", text)


if __name__ == "__main__":
    unittest.main()
