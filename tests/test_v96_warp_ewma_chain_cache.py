"""Unit tests for v9.6 (GNO-OS-V96-WARP-EWMA-CHAIN-CACHE)."""

from __future__ import annotations

import random
import unittest

from experiments.v96_warp_ewma_chain_cache.experiment import (
    build_v96_workloads,
    make_initial_state,
    make_sparse_row_program,
    run_mutation_verification,
)
from experiments.v96_warp_ewma_chain_cache.runtime import (
    GnoV96Policy,
    GnoV96Runtime,
    MODE_M1_V95_GLOBAL_EWMA,
    MODE_M2_PER_WARP_EWMA_ONLY,
    MODE_M3_GLOBAL_EWMA_L0CHAIN,
    MODE_M4_UNIFIED_WARP_L0CHAIN,
    MUTANT_NONE,
    compute_row_masks_py,
    default_policy_for_mode,
    reference_oracle_python,
    verify_symbolic_v96_properties,
)


class TestV96WarpEwmaChainCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV96Runtime()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rt.close()

    def test_sympy_symbolic_proof(self) -> None:
        res = verify_symbolic_v96_properties()
        self.assertEqual(res["status"], "sympy_symbolic_verified")
        self.assertTrue(res["associativity_verified"])
        self.assertTrue(res["order_sensitivity_verified"])
        self.assertTrue(res["per_warp_isolation_verified"])

    def test_all_five_mutants_killed(self) -> None:
        res = run_mutation_verification(self.rt, seed=9601)
        self.assertEqual(res["killed_count"], 5)
        self.assertEqual(res["total_mutants"], 5)

    def test_exact_oracle_parity_all_workloads_and_modes(self) -> None:
        workloads = build_v96_workloads(seed=9602)
        init_state = make_initial_state(random.Random(9603))
        for wl in workloads:
            _, expected_hash = reference_oracle_python(init_state, wl["prog_mats"], wl["tasks"])
            pbuf = self.rt.pack_prog_mats(wl["prog_mats"])
            tbuf = self.rt.pack_tasks(wl["tasks"])
            for mode in (
                MODE_M1_V95_GLOBAL_EWMA,
                MODE_M2_PER_WARP_EWMA_ONLY,
                MODE_M3_GLOBAL_EWMA_L0CHAIN,
                MODE_M4_UNIFIED_WARP_L0CHAIN,
            ):
                self.rt.reset()
                sbuf = self.rt.pack_state(init_state)
                _, got_hash, _ = self.rt.dispatch_packed(
                    sbuf, pbuf, len(wl["prog_mats"]), tbuf, len(wl["tasks"]),
                    mode, default_policy_for_mode(mode), MUTANT_NONE,
                )
                self.assertEqual(got_hash, expected_hash, f"Mismatch on {wl['name']} mode={mode}")

    def test_per_warp_ewma_isolates_noisy_warp(self) -> None:
        wl = build_v96_workloads(seed=9604)[0]  # train_noisy_neighbor_warp_storm
        init_state = make_initial_state(random.Random(9605))
        pbuf = self.rt.pack_prog_mats(wl["prog_mats"])
        tbuf = self.rt.pack_tasks(wl["tasks"])

        self.rt.reset()
        _, _, st_global = self.rt.dispatch_packed(
            self.rt.pack_state(init_state), pbuf, len(wl["prog_mats"]), tbuf, len(wl["tasks"]),
            MODE_M1_V95_GLOBAL_EWMA, default_policy_for_mode(MODE_M1_V95_GLOBAL_EWMA), MUTANT_NONE,
        )
        self.rt.reset()
        _, _, st_warp = self.rt.dispatch_packed(
            self.rt.pack_state(init_state), pbuf, len(wl["prog_mats"]), tbuf, len(wl["tasks"]),
            MODE_M2_PER_WARP_EWMA_ONLY, default_policy_for_mode(MODE_M2_PER_WARP_EWMA_ONLY), MUTANT_NONE,
        )
        # Per-warp EWMA fuses strictly more healthy-warp chains than global EWMA under noisy neighbor
        self.assertGreater(st_warp["chains_fused"], st_global["chains_fused"])
        self.assertGreater(st_warp["warp_ewma_throttles"], 0)

    def test_l0_chain_cache_hits_and_version_safety(self) -> None:
        rng = random.Random(9606)
        init_state = make_initial_state(rng)
        cl = [0, 1, 2, 3]
        m0_v1 = make_sparse_row_program(rng, [0, 1], cl)
        m1_v1 = make_sparse_row_program(rng, [1, 2], cl)
        m0_v2 = make_sparse_row_program(rng, [0, 1], cl)
        mats = [m0_v1, m1_v1, m0_v2]
        masks = [compute_row_masks_py(m) for m in mats]

        tasks = [
            # Repeat A(v1)->B(v1) twice on warp 0 -> 1 miss + 1 hit
            {"prog_id": 0, "prog_version": 1, "steps": 3, "prog_index": 0, "read_row_mask": masks[0][0], "write_row_mask": masks[0][1], "warp_mask": 1, "fault_flag": 0},
            {"prog_id": 1, "prog_version": 1, "steps": 2, "prog_index": 1, "read_row_mask": masks[1][0], "write_row_mask": masks[1][1], "warp_mask": 1, "fault_flag": 0},
            {"prog_id": 0, "prog_version": 1, "steps": 3, "prog_index": 0, "read_row_mask": masks[0][0], "write_row_mask": masks[0][1], "warp_mask": 2, "fault_flag": 0},
            {"prog_id": 1, "prog_version": 1, "steps": 2, "prog_index": 1, "read_row_mask": masks[1][0], "write_row_mask": masks[1][1], "warp_mask": 2, "fault_flag": 0},
            # Now bump version A(v2)->B(v1) on warp 3 -> must miss and match oracle
            {"prog_id": 0, "prog_version": 2, "steps": 3, "prog_index": 2, "read_row_mask": masks[2][0], "write_row_mask": masks[2][1], "warp_mask": 4, "fault_flag": 0},
            {"prog_id": 1, "prog_version": 1, "steps": 2, "prog_index": 1, "read_row_mask": masks[1][0], "write_row_mask": masks[1][1], "warp_mask": 4, "fault_flag": 0},
        ]
        _, expected_hash = reference_oracle_python(init_state, mats, tasks)
        self.rt.reset()
        _, got_hash, stats = self.rt.dispatch_packed(
            self.rt.pack_state(init_state), self.rt.pack_prog_mats(mats), len(mats),
            self.rt.pack_tasks(tasks), len(tasks),
            MODE_M4_UNIFIED_WARP_L0CHAIN, GnoV96Policy(8, 12, 2, 8, 8, 1, 1), MUTANT_NONE,
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertEqual(stats["l0c_hits"], 1)
        self.assertEqual(stats["l0c_misses"], 2)

    def test_cache_bytes_reported(self) -> None:
        cb = self.rt.cache_bytes()
        self.assertGreater(cb, 500_000)
        self.assertLess(cb, 2_000_000)


if __name__ == "__main__":
    unittest.main()
