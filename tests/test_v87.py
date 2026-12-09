"""Bit-exact Pure-Python oracle and unit tests for v8.7 GNO-SCC-CACHED-CFG-IR."""

from __future__ import annotations

import unittest

from experiments.v87.experiment import (
    build_dyncfg_os_program,
    build_short_barrier_heavy_program,
    python_multi_epoch_oracle,
)
from experiments.v87.runtime import (
    MODE_AUTO4_CACHED,
    MODE_AUTO4_UNCACHED,
    MODE_DIRECT_DIV,
    MODE_MONO_DYADIC,
    MODE_SCC_BUCKET_CACHED,
    MODE_SCC_DYADIC_CACHED,
    MODE_SIMT_PRED,
    run_multi_epoch,
)

ALL_MODES = (
    MODE_DIRECT_DIV,
    MODE_SIMT_PRED,
    MODE_MONO_DYADIC,
    MODE_AUTO4_UNCACHED,
    MODE_AUTO4_CACHED,
    MODE_SCC_DYADIC_CACHED,
    MODE_SCC_BUCKET_CACHED,
)


class TestV87SccCachedCfg(unittest.TestCase):
    def test_short_barrier_heavy_exact_multi_epoch(self) -> None:
        B = 32
        segs = build_short_barrier_heavy_program(B, seed=303)
        expected = python_multi_epoch_oracle(segs, B, n_epochs=6, tx_abort_every=7, seed=42)
        for mode in ALL_MODES:
            res = run_multi_epoch(segs, B, n_epochs=6, mode=mode, tx_abort_every=7, seed=42)
            self.assertEqual(res["state_xor_64"], expected, f"Mismatch in mode={mode}")
            if mode == MODE_AUTO4_CACHED:
                self.assertEqual(res["plan_cache_hits"], 10)

    def test_dyncfg_all_topologies_exact_oracle(self) -> None:
        B = 24
        topos = (
            "wcc_8x8_d63",
            "pipelines_4x_8to8_d63",
            "fanout_1x8_to_7x8_d63",
            "chain_8x8_d63",
            "tree_2_2_4_d63",
            "mono_1x63_d63",
        )
        for idx, topo in enumerate(topos):
            segs = build_dyncfg_os_program(topo, with_branch_skip=False, seed=200 + idx)
            expected = python_multi_epoch_oracle(segs, B, n_epochs=4, tx_abort_every=10, seed=99)
            for mode in ALL_MODES:
                res = run_multi_epoch(segs, B, n_epochs=4, mode=mode, tx_abort_every=10, seed=99)
                self.assertEqual(res["state_xor_64"], expected, f"Mismatch in {topo} mode={mode}")

    def test_branch_skip_pred_reg_non_power_of_two_batch(self) -> None:
        B = 19
        segs = build_dyncfg_os_program("pipelines_4x_8to8_d63", with_branch_skip=True, seed=555)
        for abort_every in (0, 1, 5, 10):
            expected = python_multi_epoch_oracle(segs, B, n_epochs=5, tx_abort_every=abort_every, seed=77)
            for mode in (MODE_DIRECT_DIV, MODE_SIMT_PRED, MODE_AUTO4_UNCACHED, MODE_AUTO4_CACHED):
                res = run_multi_epoch(segs, B, n_epochs=5, mode=mode, tx_abort_every=abort_every, seed=77)
                self.assertEqual(
                    res["state_xor_64"], expected,
                    f"Mismatch for B={B}, abort={abort_every}, mode={mode}",
                )

    def test_lazy_basis_cache_hits_and_mul_reduction(self) -> None:
        B = 256
        segs = build_dyncfg_os_program("pipelines_4x_8to8_d63", with_branch_skip=False, seed=101)
        r_unc = run_multi_epoch(segs, B, n_epochs=8, mode=MODE_AUTO4_UNCACHED, tx_abort_every=10, seed=42)
        r_cac = run_multi_epoch(segs, B, n_epochs=8, mode=MODE_AUTO4_CACHED, tx_abort_every=10, seed=42)
        self.assertEqual(r_unc["state_xor_64"], r_cac["state_xor_64"])
        self.assertGreater(r_cac["plan_cache_hits"], 0)
        self.assertGreater(r_cac["basis_cache_hits"], 0)
        self.assertLess(r_cac["basis_muls_executed"], r_unc["basis_muls_executed"])

    def test_cold_single_epoch_has_zero_cache_hits(self) -> None:
        B = 128
        segs = build_dyncfg_os_program("wcc_8x8_d63", with_branch_skip=False, seed=102)
        r_cac = run_multi_epoch(segs, B, n_epochs=1, mode=MODE_AUTO4_CACHED, tx_abort_every=10, seed=42)
        r_unc = run_multi_epoch(segs, B, n_epochs=1, mode=MODE_AUTO4_UNCACHED, tx_abort_every=10, seed=42)
        self.assertEqual(r_cac["state_xor_64"], r_unc["state_xor_64"])
        self.assertEqual(r_cac["plan_cache_hits"], 0)
        self.assertEqual(r_cac["basis_cache_hits"], 0)


if __name__ == "__main__":
    unittest.main()
