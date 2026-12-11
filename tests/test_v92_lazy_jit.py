"""Verification test suite for v9.2 (GNO-LAZY-TIERED-JIT-OS-IR)."""

from __future__ import annotations

import unittest
from pathlib import Path

from experiments.v92_lazy_tiered_jit_os.experiment import (
    make_stream_hot_zipf_scc,
    make_stream_hotpatch_churn,
    make_stream_large_batch_compute,
    make_stream_mixed_batch_regime,
    make_stream_mixed_syscalls,
    make_stream_scan_thrash,
    make_stream_small_batch_burst,
)
from experiments.v92_lazy_tiered_jit_os.runtime import (
    CU_SRC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V86_COLD_NOCACHE,
    MODE_M2_V90_COLD_NOCACHE,
    MODE_M3_V91_EAGER_L1L2,
    MODE_M4_V92_LAZY_TIERED_JIT,
    PreparedStream,
    default_policy,
    pure_python_stream_oracle,
)


class TestV92LazyTieredJIT(unittest.TestCase):
    def test_bit_exact_all_modes_and_tiers(self) -> None:
        streams = [
            make_stream_hot_zipf_scc(n_dispatches=16, B=64, mem_words=128),
            make_stream_mixed_syscalls(n_dispatches=16, B=64, mem_words=128),
            make_stream_scan_thrash(n_cycles=3, B=64, mem_words=128),
            make_stream_hotpatch_churn(n_epochs=3, B=64, mem_words=128),
            make_stream_small_batch_burst(n_dispatches=16, B=32, mem_words=64),
            make_stream_mixed_batch_regime(n_rounds=2, batch_sizes=(32, 64, 128, 256, 512), mem_words=128, mem_seed=9250),
        ]
        pol_def = default_policy()
        for sc in streams:
            exp_sx, exp_mx = pure_python_stream_oracle(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
            ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
            for tier in ("native", "avx2", "scalar"):
                for m in (
                    MODE_M0_SCALAR_SERIAL,
                    MODE_M1_V86_COLD_NOCACHE,
                    MODE_M2_V90_COLD_NOCACHE,
                    MODE_M3_V91_EAGER_L1L2,
                    MODE_M4_V92_LAZY_TIERED_JIT,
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

    def test_tier0_cold_scan_and_tier1_promotion(self) -> None:
        sc = make_stream_scan_thrash(n_cycles=8, B=128, mem_words=256)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        r3 = ps.run(MODE_M3_V91_EAGER_L1L2, policy=default_policy())
        r4 = ps.run(MODE_M4_V92_LAZY_TIERED_JIT, policy=default_policy())
        # 4 hot + 32 cold one-shots all have B=128 < 512 -> 36 Tier-0 compiles, 4 Tier-1 upgrades, 0 direct Tier-1
        self.assertEqual(r4.tier0_compiles, 36)
        self.assertEqual(r4.tier1_upgrades, 4)
        self.assertEqual(r4.tier1_direct_compiles, 0)
        self.assertEqual(r3.tier0_compiles, 0)
        self.assertEqual(r3.tier1_direct_compiles, 36)
        self.assertEqual(r4.l1_hits, 32)
        self.assertEqual(r4.stream_xor_64, r3.stream_xor_64)
        self.assertEqual(r4.final_mem_xor_64, r3.final_mem_xor_64)

    def test_large_batch_direct_tier1(self) -> None:
        sc = make_stream_large_batch_compute(n_dispatches=8, B=512, mem_words=256)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        r4 = ps.run(MODE_M4_V92_LAZY_TIERED_JIT, policy=default_policy(cold_scc_batch_thresh=512))
        self.assertEqual(r4.tier0_compiles, 0)
        self.assertEqual(r4.tier1_upgrades, 0)
        self.assertEqual(r4.tier1_direct_compiles, 4)
        self.assertEqual(r4.workspace_allocs, 1)

    def test_mixed_batch_regime_exercises_all_tiers(self) -> None:
        sc = make_stream_mixed_batch_regime(n_rounds=3, batch_sizes=(64, 128, 256, 512, 1024), mem_words=256)
        exp_sx, exp_mx = pure_python_stream_oracle(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        r4 = ps.run(MODE_M4_V92_LAZY_TIERED_JIT, policy=default_policy())
        self.assertGreater(r4.tier0_compiles, 0)
        self.assertGreater(r4.tier1_upgrades, 0)
        self.assertGreater(r4.tier1_direct_compiles, 0)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_hotpatch_version_epoch_invalidation_exact(self) -> None:
        sc = make_stream_hotpatch_churn(n_epochs=4, B=64, mem_words=128)
        exp_sx, exp_mx = pure_python_stream_oracle(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        r4 = ps.run(MODE_M4_V92_LAZY_TIERED_JIT, policy=default_policy())
        self.assertEqual(r4.version_invalidations, 12)
        self.assertEqual(r4.tier0_compiles, 16)
        self.assertEqual(r4.tier1_upgrades, 16)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_cuda_megakernel_honesty_marker(self) -> None:
        text = Path(CU_SRC).read_text(encoding="utf-8")
        self.assertIn("physical_gpu_ready = false", text)


if __name__ == "__main__":
    unittest.main()
