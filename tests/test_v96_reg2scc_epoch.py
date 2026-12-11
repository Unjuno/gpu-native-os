"""Verification test suite for v9.6 (GNO-REG2SCC-EPOCH-OS-IR)."""

from __future__ import annotations

import unittest
from pathlib import Path

from experiments.v96_reg2scc_epoch_os.experiment import (
    build_2scc_rotation_prog,
    build_fusible_affine_oneshot_prog,
    build_multi_scc_cycle_prog,
    make_stream_2scc_rotation_deep,
    make_stream_deep_cold_scans,
    make_stream_deep_multi_scc_affine,
    make_stream_hot_zipf_scc,
    make_stream_hotpatch_churn,
    make_stream_mixed_batch_regime,
    make_stream_mixed_syscalls,
    make_stream_multi_scc_cycle_burst,
    make_stream_multi_scc_wcc_tx,
    make_stream_pow2_cycle_burst,
    make_stream_rapid_hotpatch_churn,
    make_stream_rolling_deploy_churn,
    make_stream_scan_thrash,
    make_stream_small_batch_burst,
)
from experiments.v96_reg2scc_epoch_os.runtime import (
    CU_SRC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V90_UNIFIED_NOCACHE,
    MODE_M2_V93_COSTMODEL_JIT,
    MODE_M3_V95_DEPTH_WCC,
    MODE_M4_V96_REG2SCC_EPOCH,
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


class TestV96Reg2SccEpoch(unittest.TestCase):
    def test_bit_exact_all_modes_and_tiers(self) -> None:
        streams = [
            make_stream_hot_zipf_scc(n_dispatches=16, B=64, mem_words=128),
            make_stream_mixed_syscalls(n_dispatches=16, B=64, mem_words=128),
            make_stream_scan_thrash(n_cycles=3, B=64, mem_words=128),
            make_stream_hotpatch_churn(n_epochs=3, B=64, mem_words=128),
            make_stream_small_batch_burst(n_dispatches=16, B=32, mem_words=64),
            make_stream_mixed_batch_regime(n_rounds=2, batch_sizes=(32, 64, 128, 256, 512), mem_words=128, mem_seed=9650),
            make_stream_deep_cold_scans(n_rounds=3, mem_words=128, mem_seed=9651),
            make_stream_multi_scc_wcc_tx(n_dispatches=16, B=64, mem_words=128, mem_seed=9652),
            make_stream_multi_scc_cycle_burst(n_dispatches=12, B=64, mem_words=128, mem_seed=9653),
            make_stream_deep_multi_scc_affine(n_dispatches=16, B=64, mem_words=128, mem_seed=9654),
            make_stream_rapid_hotpatch_churn(n_churn_epochs=6, B=64, mem_words=128, mem_seed=9655),
            make_stream_2scc_rotation_deep(n_dispatches=16, B=64, mem_words=128, mem_seed=9656),
            make_stream_rolling_deploy_churn(n_waves=3, B=64, mem_words=128, mem_seed=9657),
            make_stream_pow2_cycle_burst(n_dispatches=12, B=64, mem_words=128, mem_seed=9658),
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
                    MODE_M3_V95_DEPTH_WCC,
                    MODE_M4_V96_REG2SCC_EPOCH,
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

    def test_innovation_a_reg2scc_inplace_and_external_inputs_tails(self) -> None:
        # Tests size-2 SCCs with:
        #   - Coupled SWAP + MAC (r2, r3) reading external producer registers r4, r5, r6
        #   - Producer size-1 SCC (r4) and producer size-2 SCC (r5, r6) so consumer-before-producer order is exercised
        #   - Size-3 cyclic SCC (r7, r8, r9) which must still use S_tmp safely
        # Total dirty regs r=8, K=40 -> r^2=64 <= 2*40=80 (monolithic fusible)
        instrs = [
            # Consumer 2-SCC (r2, r3) reading external inputs r4, r5, r6
            (OP_MAC, 2, 3, 5),
            (OP_MAC, 3, 2, 7),
            (OP_ADD, 2, 4, 0),
            (OP_MAC, 3, 4, 11),
            (OP_MAC, 2, 5, 3),
            (OP_ADD, 3, 6, 0),
            (OP_SWAP, 2, 3, 0),
            (OP_ADDI, 2, 0, 0x101),
            (OP_ADDI, 3, 0, 0x203),
            (OP_MAC, 2, 3, 13),
            (OP_MAC, 3, 2, 17),
            # Producer 1-SCC (r4)
            (OP_MULI, 4, 0, 19),
            (OP_ADDI, 4, 0, 0x307),
            (OP_MULI, 4, 0, 23),
            # Producer 2-SCC (r5, r6)
            (OP_MAC, 5, 6, 29),
            (OP_MAC, 6, 5, 31),
            (OP_SWAP, 5, 6, 0),
            (OP_ADDI, 5, 0, 0x409),
            (OP_ADDI, 6, 0, 0x50B),
            (OP_MAC, 5, 6, 37),
            (OP_MAC, 6, 5, 41),
            # Mixed 3-SCC (r7, r8, r9) -> stays on S_tmp
            (OP_MAC, 7, 8, 3),
            (OP_MAC, 8, 9, 5),
            (OP_MAC, 9, 7, 7),
            (OP_ADDI, 7, 0, 43),
            (OP_ADDI, 8, 0, 47),
            (OP_ADDI, 9, 0, 53),
            (OP_MAC, 7, 8, 11),
            (OP_MAC, 8, 9, 13),
            (OP_MAC, 9, 7, 17),
            (OP_ADDI, 7, 0, 59),
            (OP_ADDI, 8, 0, 61),
            (OP_ADDI, 9, 0, 67),
            # Extra ops to ensure monolithic r^2 <= 2*K
            (OP_ADDI, 2, 0, 71),
            (OP_ADDI, 3, 0, 73),
            (OP_ADDI, 4, 0, 79),
            (OP_ADDI, 5, 0, 83),
            (OP_ADDI, 6, 0, 89),
            (OP_ADDI, 7, 0, 97),
            (OP_ADDI, 8, 0, 101),
        ]
        progs = [ProgramSpec(prog_id=9601, prog_version=1, blocks=[BlockSpec(instrs, TERM_HALT)], max_steps=4)]
        pol_t1 = default_policy(cold_scc_bk_thresh=1, cold_scc_min_b=1, promote_hits=1)

        for B in (1, 7, 13, 65, 128):
            dispatches = [DispatchSpec(0, [0] * B, None, 9600 + B)]
            exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 64, 9609)
            ps = PreparedStream(progs, dispatches, 64, 9609)
            for tier in ("native", "avx2", "scalar"):
                r3 = ps.run(MODE_M3_V95_DEPTH_WCC, policy=pol_t1, tier=tier)
                r4 = ps.run(MODE_M4_V96_REG2SCC_EPOCH, policy=pol_t1, tier=tier)
                self.assertEqual(r3.stream_xor_64, exp_sx, f"M3 mismatch B={B} tier={tier}")
                self.assertEqual(r4.stream_xor_64, exp_sx, f"M4 mismatch B={B} tier={tier}")
                self.assertEqual(r4.final_mem_xor_64, exp_mx, f"M4 mem mismatch B={B} tier={tier}")
                self.assertEqual(r3.scc_inplace_1reg_ops, 1)
                self.assertEqual(r3.scc_inplace_2reg_ops, 0)
                self.assertEqual(r3.scc_tmp_copyback_saved, 1 * B)
                self.assertEqual(r4.scc_inplace_1reg_ops, 1)
                self.assertEqual(r4.scc_inplace_2reg_ops, 2)  # (r2, r3) and (r5, r6)
                self.assertEqual(r4.scc_tmp_copyback_saved, 5 * B)  # 1*B + 2*(2*B)

    def test_innovation_a_2scc_rotation_deep_telemetry(self) -> None:
        progs = [build_2scc_rotation_prog(9610, version=1, salt=1, n_clusters=8, n_rounds=3)]
        dispatches = [DispatchSpec(0, [0] * 128, None, 9611)]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9612)
        ps = PreparedStream(progs, dispatches, 128, 9612)
        r3 = ps.run(MODE_M3_V95_DEPTH_WCC, policy=default_policy())
        r4 = ps.run(MODE_M4_V96_REG2SCC_EPOCH, policy=default_policy())
        self.assertEqual(r3.scc_inplace_2reg_ops, 0)
        self.assertEqual(r4.scc_inplace_2reg_ops, 8)
        self.assertEqual(r4.scc_tmp_copyback_saved, 16 * 128)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_innovation_b_churn_epoch_suppression_and_cycle_bypass(self) -> None:
        # 1) Rolling deploy across 4 hot services after warmup (3 hits each -> prev_hits=2):
        #    M3 (v9.5) pays 4 Sticky-Tier-1 recompiles;
        #    M4 (v9.6) pays 1 (churn_epoch=1 < 2), suppresses bumps 2..4 (churn_epoch=2,3,3 >= 2).
        progs = []
        for h in range(4):
            progs.append(build_fusible_affine_oneshot_prog(9620 + h, salt=h + 1, n_rounds=6, version=1))
        for h in range(4):
            progs.append(build_fusible_affine_oneshot_prog(9620 + h, salt=h + 11, n_rounds=6, version=2))
        dispatches = []
        seed = 96200
        for _ in range(3):
            for h in range(4):
                dispatches.append(DispatchSpec(h, [0] * 64, None, seed))
                seed += 13
        for h in range(4):
            dispatches.append(DispatchSpec(4 + h, [0] * 64, None, seed))
            seed += 13

        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9629)
        ps = PreparedStream(progs, dispatches, 128, 9629)
        pol = default_policy(
            cold_scc_bk_thresh=2048,
            cold_scc_min_b=64,
            promote_hits=2,
            sticky_min_prev_hits=2,
            churn_epoch_thresh=2,
            churn_cool_hits=8,
        )
        r3 = ps.run(MODE_M3_V95_DEPTH_WCC, policy=pol)
        r4 = ps.run(MODE_M4_V96_REG2SCC_EPOCH, policy=pol)

        self.assertEqual(r3.sticky_tier1_recompiles, 4)
        self.assertEqual(r3.churn_epoch_suppressed, 0)
        self.assertEqual(r4.sticky_tier1_recompiles, 1)
        self.assertEqual(r4.churn_epoch_suppressed, 3)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

        # 2) Cyclic rolling deploy MUST ALWAYS bypass churn-epoch suppression!
        cyc_progs = []
        for h in range(4):
            cyc_progs.append(build_multi_scc_cycle_prog(9630 + h, version=1, salt=h + 1, n_clusters=6, cluster_dim=2))
        for h in range(4):
            cyc_progs.append(build_multi_scc_cycle_prog(9630 + h, version=2, salt=h + 11, n_clusters=6, cluster_dim=2))
        cyc_dispatches = []
        seed = 96300
        for _ in range(3):
            for h in range(4):
                cyc_dispatches.append(DispatchSpec(h, [0] * 64, [32] * 64, seed))
                seed += 13
        for h in range(4):
            cyc_dispatches.append(DispatchSpec(4 + h, [0] * 64, [32] * 64, seed))
            seed += 13
        exp_csx, exp_cmx = pure_python_stream_oracle(cyc_progs, cyc_dispatches, 128, 9639)
        cps = PreparedStream(cyc_progs, cyc_dispatches, 128, 9639)
        cr4 = cps.run(MODE_M4_V96_REG2SCC_EPOCH, policy=pol)
        self.assertEqual(cr4.sticky_tier1_recompiles, 4)
        self.assertEqual(cr4.churn_epoch_suppressed, 0)
        self.assertEqual(cr4.stream_xor_64, exp_csx)
        self.assertEqual(cr4.final_mem_xor_64, exp_cmx)

    def test_innovation_c_lazy_cycle_scc_single_and_multibatch(self) -> None:
        # Batch 1: T = 32 (bit 5 only, need_bits=6) -> M4 builds 1 bit, skips 5 bits!
        # Batch 2: T = 17 (bits 0 and 4, need_bits=5 <= 6) -> M4 lazily materializes bits 0 and 4 from P_mat!
        # Total in M4: 3 bits built (bits 5, 0, 4), 5 bits skipped on initial wave, bits 1,2,3 never built.
        # In M3 (v9.5): all 6 bits eagerly built on Batch 1, 0 bits skipped.
        progs = [build_multi_scc_cycle_prog(9640, version=1, salt=1, n_clusters=6, cluster_dim=2)]
        dispatches = [
            DispatchSpec(0, [0] * 128, [32] * 128, 9641),
            DispatchSpec(0, [0] * 128, [17] * 128, 9642),
        ]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9649)
        ps = PreparedStream(progs, dispatches, 128, 9649)
        pol = default_policy()

        for tier in ("native", "avx2", "scalar"):
            r3 = ps.run(MODE_M3_V95_DEPTH_WCC, policy=pol, tier=tier)
            r4 = ps.run(MODE_M4_V96_REG2SCC_EPOCH, policy=pol, tier=tier)
            self.assertEqual(r3.stream_xor_64, exp_sx, f"M3 mismatch tier={tier}")
            self.assertEqual(r4.stream_xor_64, exp_sx, f"M4 mismatch tier={tier}")
            self.assertEqual(r4.final_mem_xor_64, exp_mx, f"M4 mem mismatch tier={tier}")
            self.assertEqual(r3.cycle_scc_bits_built, 6)
            self.assertEqual(r3.cycle_scc_bits_skipped, 0)
            self.assertEqual(r4.cycle_scc_bits_built, 3)    # bit 5 (batch 1) + bits 0, 4 (batch 2)
            self.assertEqual(r4.cycle_scc_bits_skipped, 5)  # bits 0..4 skipped on batch 1

        # Also test growth from smaller need_bits (T=16, need_bits=5) to larger need_bits (T=64, need_bits=7)
        dispatches_grow = [
            DispatchSpec(0, [0] * 128, [16] * 128, 9643),
            DispatchSpec(0, [0] * 128, [64] * 128, 9644),
        ]
        exp_gsx, exp_gmx = pure_python_stream_oracle(progs, dispatches_grow, 128, 9648)
        ps_grow = PreparedStream(progs, dispatches_grow, 128, 9648)
        r4g = ps_grow.run(MODE_M4_V96_REG2SCC_EPOCH, policy=pol)
        self.assertEqual(r4g.stream_xor_64, exp_gsx)
        self.assertEqual(r4g.final_mem_xor_64, exp_gmx)
        self.assertEqual(r4g.cycle_scc_bits_built, 2)    # bit 4 (batch 1) + bit 6 (batch 2)
        self.assertEqual(r4g.cycle_scc_bits_skipped, 10)  # 4 skipped on batch 1 + 6 skipped on batch 2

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
            dispatches = [DispatchSpec(0, [0] * B, None, 9670 + B)]
            exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 64, 9679)
            ps = PreparedStream(progs, dispatches, 64, 9679)
            for tier in ("native", "avx2", "scalar"):
                for m in (MODE_M0_SCALAR_SERIAL, MODE_M2_V93_COSTMODEL_JIT, MODE_M4_V96_REG2SCC_EPOCH):
                    res = ps.run(m, policy=pol, tier=tier)
                    self.assertEqual(res.stream_xor_64, exp_sx, f"tail mismatch B={B} tier={tier} mode={m}")
                    self.assertEqual(res.final_mem_xor_64, exp_mx, f"tail mem mismatch B={B} tier={tier} mode={m}")

    def test_cuda_megakernel_honesty_marker(self) -> None:
        text = Path(CU_SRC).read_text(encoding="utf-8")
        self.assertIn("physical_gpu_ready = false", text)


if __name__ == "__main__":
    unittest.main()
