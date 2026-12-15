"""Verification test suite for v9.7 (GNO-V97-REG4SCC-DIRECTPOW-OS-IR)."""

from __future__ import annotations

import unittest
from pathlib import Path

from experiments.v97_reg4scc_directpow_os.experiment import (
    build_34scc_coupled_prog,
    build_bitwise_blind_zerocopy_prog,
    build_multi_scc_cycle_prog,
    make_stream_2scc_rotation_deep,
    make_stream_34scc_coupled_deep,
    make_stream_bitwise_blind_zerocopy,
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
    make_stream_uniform_composite_cycle_burst,
)
from experiments.v97_reg4scc_directpow_os.runtime import (
    CU_SRC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V90_UNIFIED_NOCACHE,
    MODE_M2_V93_COSTMODEL_JIT,
    MODE_M3_V96_REG2SCC_EPOCH,
    MODE_M4_V97_REG4SCC_DIRECT,
    OP_ADD,
    OP_ADDI,
    OP_ANDI,
    OP_ATOMIC_ADD_IND,
    OP_CMOV_LT,
    OP_LOADI,
    OP_MAC,
    OP_SHLI,
    OP_SHRI,
    OP_SWAP,
    BlockSpec,
    DispatchSpec,
    PreparedStream,
    ProgramSpec,
    TERM_HALT,
    default_policy,
    pure_python_stream_oracle,
)


class TestV97Reg4SccDirectPow(unittest.TestCase):
    def test_bit_exact_all_17_streams_modes_and_tiers(self) -> None:
        streams = [
            make_stream_hot_zipf_scc(n_dispatches=12, B=64, mem_words=128),
            make_stream_mixed_syscalls(n_dispatches=12, B=64, mem_words=128),
            make_stream_scan_thrash(n_cycles=2, B=64, mem_words=128),
            make_stream_hotpatch_churn(n_epochs=2, B=64, mem_words=128),
            make_stream_small_batch_burst(n_dispatches=12, B=32, mem_words=64),
            make_stream_mixed_batch_regime(n_rounds=2, batch_sizes=(32, 64, 128, 256), mem_words=128, mem_seed=9750),
            make_stream_deep_cold_scans(n_rounds=2, mem_words=128, mem_seed=9751),
            make_stream_multi_scc_wcc_tx(n_dispatches=12, B=64, mem_words=128, mem_seed=9752),
            make_stream_multi_scc_cycle_burst(n_dispatches=10, B=64, mem_words=128, mem_seed=9753),
            make_stream_deep_multi_scc_affine(n_dispatches=12, B=64, mem_words=128, mem_seed=9754),
            make_stream_rapid_hotpatch_churn(n_churn_epochs=4, B=64, mem_words=128, mem_seed=9755),
            make_stream_2scc_rotation_deep(n_dispatches=12, B=64, mem_words=128, mem_seed=9756),
            make_stream_rolling_deploy_churn(n_waves=2, B=64, mem_words=128, mem_seed=9757),
            make_stream_pow2_cycle_burst(n_dispatches=10, B=64, mem_words=128, mem_seed=9758),
            make_stream_34scc_coupled_deep(n_dispatches=12, B=64, mem_words=128, mem_seed=9759),
            make_stream_uniform_composite_cycle_burst(n_dispatches=12, B=64, mem_words=128, mem_seed=9760),
            make_stream_bitwise_blind_zerocopy(n_dispatches=12, B=64, mem_words=128, mem_seed=9761),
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
                    MODE_M3_V96_REG2SCC_EPOCH,
                    MODE_M4_V97_REG4SCC_DIRECT,
                ):
                    res = ps.run(m, policy=pol_def, tier=tier)
                    self.assertEqual(res.stream_xor_64, exp_sx, f"stream_xor_64 mismatch {sc.name} tier={tier} mode={m}")
                    self.assertEqual(res.final_mem_xor_64, exp_mx, f"final_mem_xor_64 mismatch {sc.name} tier={tier} mode={m}")

    def test_innovation_a_reg4scc_and_fused_1scc_tails(self) -> None:
        progs = [build_34scc_coupled_prog(9701, version=1, salt=1, n_rounds=3)]
        pol = default_policy(cold_scc_bk_thresh=1, cold_scc_min_b=1, promote_hits=1)
        for B in (1, 7, 13, 65, 128):
            dispatches = [DispatchSpec(0, [0] * B, None, 9700 + B)]
            exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9709)
            ps = PreparedStream(progs, dispatches, 128, 9709)
            for tier in ("native", "avx2", "scalar"):
                r3 = ps.run(MODE_M3_V96_REG2SCC_EPOCH, policy=pol, tier=tier)
                r4 = ps.run(MODE_M4_V97_REG4SCC_DIRECT, policy=pol, tier=tier)
                self.assertEqual(r3.stream_xor_64, exp_sx)
                self.assertEqual(r4.stream_xor_64, exp_sx)
                self.assertEqual(r4.final_mem_xor_64, exp_mx)
                self.assertEqual(r3.scc_inplace_3reg_ops, 0)
                self.assertEqual(r3.scc_inplace_4reg_ops, 0)
                self.assertEqual(r4.scc_inplace_3reg_ops, 3)
                self.assertEqual(r4.scc_inplace_4reg_ops, 2)
                self.assertEqual(r4.scc_inplace_1reg_fused_ops, 2)
                self.assertGreater(r4.scc_tmp_copyback_saved, r3.scc_tmp_copyback_saved)

    def test_innovation_b_direct_pow_collapse_and_incremental_extension(self) -> None:
        # Escalating uniform composite trips: T=7 (3b) -> T=29 (5b) -> T=63 (6b) -> T=29 (cache hit!)
        progs = [build_multi_scc_cycle_prog(9710, version=1, salt=1, n_clusters=4, cluster_dim=3)]
        dispatches = [
            DispatchSpec(0, [0] * 64, [7] * 64, 9711),
            DispatchSpec(0, [0] * 64, [29] * 64, 9712),
            DispatchSpec(0, [0] * 64, [63] * 64, 9713),
            DispatchSpec(0, [0] * 64, [29] * 64, 9714),
        ]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9719)
        ps = PreparedStream(progs, dispatches, 128, 9719)
        pol = default_policy(direct_pow_min_w=32, promote_hits=1, cold_scc_bk_thresh=1, cold_scc_min_b=1)

        for tier in ("native", "avx2", "scalar"):
            r3 = ps.run(MODE_M3_V96_REG2SCC_EPOCH, policy=pol, tier=tier)
            r4 = ps.run(MODE_M4_V97_REG4SCC_DIRECT, policy=pol, tier=tier)
            self.assertEqual(r3.stream_xor_64, exp_sx)
            self.assertEqual(r4.stream_xor_64, exp_sx)
            self.assertEqual(r4.final_mem_xor_64, exp_mx)
            self.assertEqual(r3.direct_pow_compiles, 0)
            self.assertEqual(r4.direct_pow_compiles, 3)     # T=7, T=29, T=63
            self.assertEqual(r4.direct_pow_hits, 1)         # T=29 hit on dispatch 4
            # Passes saved: (3-1) + (4-1) + (6-1) + (4-1) = 2 + 3 + 5 + 3 = 13
            self.assertEqual(r4.direct_pow_passes_saved, 13)
            # Incremental extensions: 3->5 bits (T=29) and 5->6 bits (T=63)
            self.assertEqual(r4.cycle_pow_incremental_exts, 2)
            # Individual bit SCC builds: 0 (all skipped thanks to init_mask=0 + direct M^T!)
            self.assertEqual(r4.cycle_scc_bits_built, 0)

    def test_innovation_c_zerocopy_blind_and_full_avx512_unfused_tails(self) -> None:
        progs = [build_bitwise_blind_zerocopy_prog(9730, version=1, salt=1, n_rounds=3)]
        pol = default_policy(enable_zerocopy_blind=1)
        for B in (1, 7, 13, 65, 256):
            dispatches = [DispatchSpec(0, [0] * B, None, 9730 + B)]
            exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 128, 9739)
            ps = PreparedStream(progs, dispatches, 128, 9739)
            for tier in ("native", "avx2", "scalar"):
                r3 = ps.run(MODE_M3_V96_REG2SCC_EPOCH, policy=pol, tier=tier)
                r4 = ps.run(MODE_M4_V97_REG4SCC_DIRECT, policy=pol, tier=tier)
                self.assertEqual(r3.stream_xor_64, exp_sx, f"M3 mismatch B={B} tier={tier}")
                self.assertEqual(r4.stream_xor_64, exp_sx, f"M4 mismatch B={B} tier={tier}")
                self.assertEqual(r4.final_mem_xor_64, exp_mx)
                self.assertEqual(r3.zerocopy_blind_elems_saved, 0)
                self.assertGreater(r4.zerocopy_blind_elems_saved, 0)

    def test_cmov_lt_unsigned_64bit_boundaries(self) -> None:
        # Specifically verify unsigned 64-bit comparison (2^63 > 2^63-1, 2^64-1 > 0) under _mm512_max_epu64
        instrs = [
            (OP_LOADI, 2, 0, (1 << 63) - 1),
            (OP_LOADI, 3, 0, 1 << 63),
            (OP_CMOV_LT, 2, 3, 0),  # unsigned: 2^63-1 < 2^63 -> r2 = 2^63
            (OP_LOADI, 4, 0, 0),
            (OP_LOADI, 5, 0, (1 << 64) - 1),
            (OP_CMOV_LT, 4, 5, 0),  # unsigned: 0 < 2^64-1 -> r4 = 2^64-1
            (OP_SHLI, 2, 0, 63),
            (OP_SHRI, 4, 0, 63),
            (OP_SWAP, 2, 4, 0),
            (OP_ANDI, 6, 6, 0x3F),
            (OP_ATOMIC_ADD_IND, 6, 2, 0),
            (OP_ATOMIC_ADD_IND, 6, 4, 0),
        ]
        progs = [ProgramSpec(prog_id=9791, prog_version=1, blocks=[BlockSpec(instrs, TERM_HALT)], max_steps=4)]
        dispatches = [DispatchSpec(0, [0] * 37, None, 9792)]
        exp_sx, exp_mx = pure_python_stream_oracle(progs, dispatches, 64, 9793)
        ps = PreparedStream(progs, dispatches, 64, 9793)
        for tier in ("native", "avx2", "scalar"):
            r4 = ps.run(MODE_M4_V97_REG4SCC_DIRECT, policy=default_policy(), tier=tier)
            self.assertEqual(r4.stream_xor_64, exp_sx, f"unsigned boundary mismatch tier={tier}")
            self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_cuda_megakernel_honesty_marker(self) -> None:
        text = Path(CU_SRC).read_text(encoding="utf-8")
        self.assertIn("physical_gpu_ready = false", text)


if __name__ == "__main__":
    unittest.main()
