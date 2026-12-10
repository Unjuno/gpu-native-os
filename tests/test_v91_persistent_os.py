"""Verification test suite for v9.1 (GNO-PERSISTENT-OS-KERNEL-IR)."""

from __future__ import annotations

import unittest
from pathlib import Path

from experiments.v91_persistent_os_kernel.experiment import (
    make_stream_hot_zipf_scc,
    make_stream_hotpatch_churn,
    make_stream_mixed_syscalls,
    make_stream_scan_thrash,
    make_stream_small_batch_burst,
)
from experiments.v91_persistent_os_kernel.runtime import (
    CU_SRC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V86_COLD_NOCACHE,
    MODE_M2_V90_COLD_NOCACHE,
    MODE_M3_V91_FLAT_LRU,
    MODE_M4_V91_L1L2_SR,
    PreparedStream,
    default_policy,
    pure_python_stream_oracle,
)


class TestV91PersistentOS(unittest.TestCase):
    def test_bit_exact_all_modes_and_tiers(self) -> None:
        streams = [
            make_stream_hot_zipf_scc(n_dispatches=16, B=64, mem_words=128),
            make_stream_mixed_syscalls(n_dispatches=16, B=64, mem_words=128),
            make_stream_scan_thrash(n_cycles=3, B=64, mem_words=128),
            make_stream_hotpatch_churn(n_epochs=3, B=64, mem_words=128),
            make_stream_small_batch_burst(n_dispatches=16, B=32, mem_words=64),
        ]
        pol_def = default_policy()
        pol_lru = default_policy(l1_cap=4, l2_cap=0, promote_hits=1)

        for sc in streams:
            exp_sx, exp_mx = pure_python_stream_oracle(
                sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed
            )
            ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
            for tier in ("native", "avx2", "scalar"):
                for m in (
                    MODE_M0_SCALAR_SERIAL,
                    MODE_M1_V86_COLD_NOCACHE,
                    MODE_M2_V90_COLD_NOCACHE,
                    MODE_M3_V91_FLAT_LRU,
                    MODE_M4_V91_L1L2_SR,
                ):
                    pol = pol_lru if m == MODE_M3_V91_FLAT_LRU else pol_def
                    res = ps.run(m, policy=pol, tier=tier)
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

    def test_persistent_arena_zero_per_dispatch_alloc(self) -> None:
        sc = make_stream_hot_zipf_scc(n_dispatches=24, B=64, mem_words=128)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        r2 = ps.run(MODE_M2_V90_COLD_NOCACHE, policy=default_policy())
        r4 = ps.run(MODE_M4_V91_L1L2_SR, policy=default_policy())
        self.assertEqual(r2.workspace_allocs, len(sc.dispatches))
        self.assertEqual(r4.workspace_allocs, 1)
        self.assertEqual(r4.stream_xor_64, r2.stream_xor_64)
        self.assertEqual(r4.final_mem_xor_64, r2.final_mem_xor_64)

    def test_scan_resistance_l1l2_beats_flat_lru(self) -> None:
        sc = make_stream_scan_thrash(n_cycles=6, B=64, mem_words=128)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        r3 = ps.run(MODE_M3_V91_FLAT_LRU, policy=default_policy(l1_cap=4, l2_cap=0, promote_hits=1))
        r4 = ps.run(MODE_M4_V91_L1L2_SR, policy=default_policy(l1_cap=4, l2_cap=16, promote_hits=2))
        # Flat 4-slot LRU is thrashed by 4-wide one-shot scans; M4 preserves hot 4 in L1
        self.assertGreater(r4.l1_hits, r3.l1_hits)
        self.assertLess(r4.cache_misses, r3.cache_misses)
        self.assertEqual(r4.stream_xor_64, r3.stream_xor_64)

    def test_hotpatch_version_epoch_invalidation_exact(self) -> None:
        sc = make_stream_hotpatch_churn(n_epochs=4, B=64, mem_words=128)
        exp_sx, exp_mx = pure_python_stream_oracle(
            sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed
        )
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        r4 = ps.run(MODE_M4_V91_L1L2_SR, policy=default_policy())
        # 4 programs upgraded across 3 version transitions (v1->v2, v2->v3, v3->v4) = 12 invalidations
        self.assertEqual(r4.version_invalidations, 12)
        self.assertEqual(r4.stream_xor_64, exp_sx)
        self.assertEqual(r4.final_mem_xor_64, exp_mx)

    def test_cuda_megakernel_honesty_marker(self) -> None:
        text = Path(CU_SRC).read_text(encoding="utf-8")
        self.assertIn("physical_gpu_ready = false", text)


if __name__ == "__main__":
    unittest.main()
