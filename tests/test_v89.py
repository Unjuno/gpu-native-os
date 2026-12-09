"""Bit-exact Pure-Python oracle and unit tests for v8.9 GNO-SCC-ADAPTIVE-DISPATCH-IR."""

from __future__ import annotations

import unittest

from experiments.v87.experiment import (
    build_dyncfg_os_program,
    build_short_barrier_heavy_program,
    python_multi_epoch_oracle,
)
from experiments.v89.runtime import (
    CostPolicyV89,
    MODE_DIRECT_DIV,
    MODE_SCC_BUCKET_ADAPT,
    MODE_SCC_DYADIC_ADAPT,
    MODE_SIMT_PRED,
    MODE_V87_CACHED,
    MODE_V88_FULL,
    MODE_V89_AMP_ONLY,
    MODE_V89_FULL,
    MODE_V89_GATE_ONLY,
    run_multi_epoch_v89,
)

ALL_V89_MODES = (
    MODE_DIRECT_DIV,
    MODE_SIMT_PRED,
    MODE_V87_CACHED,
    MODE_V88_FULL,
    MODE_V89_AMP_ONLY,
    MODE_V89_GATE_ONLY,
    MODE_V89_FULL,
    MODE_SCC_DYADIC_ADAPT,
    MODE_SCC_BUCKET_ADAPT,
)


class TestV89SccAdaptiveDispatch(unittest.TestCase):
    def test_dyncfg_all_topologies_and_ablation_modes_exact(self) -> None:
        B = 27
        topos = (
            "wcc_8x8_d63",
            "pipelines_4x_8to8_d63",
            "fanout_1x8_to_7x8_d63",
            "chain_8x8_d63",
            "mono_1x63_d63",
        )
        for idx, topo in enumerate(topos):
            segs = build_dyncfg_os_program(topo, with_branch_skip=False, seed=400 + idx)
            expected = python_multi_epoch_oracle(segs, B, n_epochs=5, tx_abort_every=10, seed=42)
            for mode in ALL_V89_MODES:
                res = run_multi_epoch_v89(segs, B, n_epochs=5, mode=mode, tx_abort_every=10, seed=42)
                self.assertEqual(res["state_xor_64"], expected, f"Mismatch in {topo} mode={mode}")

    def test_branch_skip_pred_reg_exact_all_modes(self) -> None:
        B = 19
        segs = build_dyncfg_os_program("pipelines_4x_8to8_d63", with_branch_skip=True, seed=655)
        expected = python_multi_epoch_oracle(segs, B, n_epochs=6, tx_abort_every=7, seed=77)
        for mode in ALL_V89_MODES:
            res = run_multi_epoch_v89(segs, B, n_epochs=6, mode=mode, tx_abort_every=7, seed=77)
            self.assertEqual(res["state_xor_64"], expected, f"Mismatch in branch_skip mode={mode}")

    def test_gather_amp_dispatch_routes_chain_to_staged_and_wcc_to_fused(self) -> None:
        pol = CostPolicyV89(max_gather_amp_milli=2500)
        segs_chain = build_dyncfg_os_program("chain_8x8_d63", with_branch_skip=False, seed=104)
        segs_wcc = build_dyncfg_os_program("wcc_8x8_d63", with_branch_skip=False, seed=102)
        rc = run_multi_epoch_v89(segs_chain, 256, n_epochs=4, mode=MODE_V89_FULL, policy=pol)
        rw = run_multi_epoch_v89(segs_wcc, 256, n_epochs=4, mode=MODE_V89_FULL, policy=pol)
        self.assertGreater(rc["gather_amp_milli"], 2500)
        self.assertGreater(rc["n_apply_staged"], 0)
        self.assertEqual(rc["n_apply_fused"], 0)
        self.assertLessEqual(rw["gather_amp_milli"], 2500)
        self.assertGreater(rw["n_apply_fused"], 0)
        self.assertEqual(rw["n_apply_staged"], 0)

    def test_two_hit_gate_skips_alloc_on_e1_and_hits_on_e6(self) -> None:
        segs = build_dyncfg_os_program("pipelines_4x_8to8_d63", with_branch_skip=False, seed=101)
        r88_e1 = run_multi_epoch_v89(segs, 256, n_epochs=1, mode=MODE_V88_FULL)
        r89_e1 = run_multi_epoch_v89(segs, 256, n_epochs=1, mode=MODE_V89_FULL)
        self.assertEqual(r88_e1["state_xor_64"], r89_e1["state_xor_64"])
        self.assertGreater(r88_e1["bucket_cache_allocs"], 0)
        self.assertEqual(r89_e1["bucket_cache_allocs"], 0)

        r87_e6 = run_multi_epoch_v89(segs, 256, n_epochs=6, mode=MODE_V87_CACHED)
        r89_e6 = run_multi_epoch_v89(segs, 256, n_epochs=6, mode=MODE_V89_FULL)
        self.assertEqual(r87_e6["state_xor_64"], r89_e6["state_xor_64"])
        self.assertGreater(r89_e6["bucket_cache_allocs"], 0)
        self.assertGreater(r89_e6["bucket_mat_hits"], 0)
        self.assertLess(r89_e6["bucket_muls_executed"], r87_e6["bucket_muls_executed"])

    def test_short_barrier_heavy_exact(self) -> None:
        B = 33
        segs = build_short_barrier_heavy_program(B, seed=303)
        expected = python_multi_epoch_oracle(segs, B, n_epochs=4, tx_abort_every=5, seed=12)
        for mode in (MODE_DIRECT_DIV, MODE_SIMT_PRED, MODE_V88_FULL, MODE_V89_FULL):
            res = run_multi_epoch_v89(segs, B, n_epochs=4, mode=mode, tx_abort_every=5, seed=12)
            self.assertEqual(res["state_xor_64"], expected, f"Mismatch in short_barrier mode={mode}")


if __name__ == "__main__":
    unittest.main()
