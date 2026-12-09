"""Bit-exact Pure-Python oracle and unit tests for v8.8 GNO-SCC-FUSED-CACHE-IR."""

from __future__ import annotations

import unittest

from experiments.v87.experiment import (
    build_dyncfg_os_program,
    build_short_barrier_heavy_program,
    python_multi_epoch_oracle,
)
from experiments.v88.runtime import (
    MODE_DIRECT_DIV,
    MODE_SCC_BUCKET_FUSED,
    MODE_SCC_DYADIC_FUSED,
    MODE_SIMT_PRED,
    MODE_V87_CACHED,
    MODE_V88_BUCKET_ONLY,
    MODE_V88_FULL,
    MODE_V88_FUSED_ONLY,
    run_multi_epoch_v88,
)

ALL_V88_MODES = (
    MODE_DIRECT_DIV,
    MODE_SIMT_PRED,
    MODE_V87_CACHED,
    MODE_V88_BUCKET_ONLY,
    MODE_V88_FUSED_ONLY,
    MODE_V88_FULL,
    MODE_SCC_DYADIC_FUSED,
    MODE_SCC_BUCKET_FUSED,
)


class TestV88SccFusedCache(unittest.TestCase):
    def test_dyncfg_all_topologies_and_ablation_modes_exact(self) -> None:
        B = 27  # non-power-of-two batch to test AVX-512 gather/scatter + scalar tail
        topos = (
            "wcc_8x8_d63",
            "pipelines_4x_8to8_d63",
            "fanout_1x8_to_7x8_d63",
            "chain_8x8_d63",
            "mono_1x63_d63",
        )
        for idx, topo in enumerate(topos):
            segs = build_dyncfg_os_program(topo, with_branch_skip=False, seed=300 + idx)
            expected = python_multi_epoch_oracle(segs, B, n_epochs=5, tx_abort_every=10, seed=42)
            for mode in ALL_V88_MODES:
                res = run_multi_epoch_v88(segs, B, n_epochs=5, mode=mode, tx_abort_every=10, seed=42)
                self.assertEqual(res["state_xor_64"], expected, f"Mismatch in {topo} mode={mode}")

    def test_branch_skip_pred_reg_exact_all_modes(self) -> None:
        B = 19
        segs = build_dyncfg_os_program("pipelines_4x_8to8_d63", with_branch_skip=True, seed=555)
        expected = python_multi_epoch_oracle(segs, B, n_epochs=6, tx_abort_every=7, seed=77)
        for mode in ALL_V88_MODES:
            res = run_multi_epoch_v88(segs, B, n_epochs=6, mode=mode, tx_abort_every=7, seed=77)
            self.assertEqual(res["state_xor_64"], expected, f"Mismatch in branch_skip mode={mode}")

    def test_bucket_lru_cache_hits_and_mul_reduction(self) -> None:
        for topo, B in (("pipelines_4x_8to8_d63", 256), ("mono_1x63_d63", 1024)):
            segs = build_dyncfg_os_program(topo, with_branch_skip=False, seed=105)
            r87 = run_multi_epoch_v88(segs, B, n_epochs=6, mode=MODE_V87_CACHED, tx_abort_every=10, seed=42)
            r88 = run_multi_epoch_v88(segs, B, n_epochs=6, mode=MODE_V88_FULL, tx_abort_every=10, seed=42)
            self.assertEqual(r87["state_xor_64"], r88["state_xor_64"])
            self.assertGreater(r88["bucket_mat_hits"], 0, f"Expected bucket cache hits on {topo} B={B}")
            self.assertLess(r88["bucket_muls_executed"], r87["bucket_muls_executed"])

    def test_short_barrier_heavy_exact(self) -> None:
        B = 33
        segs = build_short_barrier_heavy_program(B, seed=303)
        expected = python_multi_epoch_oracle(segs, B, n_epochs=4, tx_abort_every=5, seed=12)
        for mode in (MODE_DIRECT_DIV, MODE_SIMT_PRED, MODE_V87_CACHED, MODE_V88_FULL):
            res = run_multi_epoch_v88(segs, B, n_epochs=4, mode=mode, tx_abort_every=5, seed=12)
            self.assertEqual(res["state_xor_64"], expected, f"Mismatch in short_barrier mode={mode}")


if __name__ == "__main__":
    unittest.main()
