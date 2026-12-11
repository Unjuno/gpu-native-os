"""Unit tests for v9.7 (GNO-OS-V97-HIERARCHICAL-EWMA-CROSSWARP-CHAIN)."""

from __future__ import annotations

import random
import unittest

from experiments.v97_hier_ewma_crosswarp_chain.experiment import (
    build_v97_workloads,
    make_initial_state,
    make_sparse_row_program,
    run_mutation_verification,
)
from experiments.v97_hier_ewma_crosswarp_chain.runtime import (
    GnoV97Policy,
    GnoV97Runtime,
    MODE_M0_REF_DENSE,
    MODE_M1_V96_PER_WARP_L0C,
    MODE_M2_HIER_EWMA_ONLY,
    MODE_M3_CROSSWARP_CHAIN_ONLY,
    MODE_M4_UNIFIED_V97,
    MODE_M5_ADAPTIVE_CVAR,
    MUTANT_NONE,
    compute_row_masks_py,
    default_policy_for_mode,
    reference_oracle_python,
    verify_symbolic_v97_properties,
)


class TestV97HierEwmaCrosswarpChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV97Runtime()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rt.close()

    def test_sympy_symbolic_proof(self) -> None:
        res = verify_symbolic_v97_properties()
        self.assertEqual(res["status"], "sympy_symbolic_verified")
        self.assertTrue(res["crosswarp_chain_equivalence_verified"])
        self.assertTrue(res["selective_per_warp_rollback_verified"])
        self.assertTrue(res["order_sensitivity_verified"])

    def test_all_five_mutants_killed(self) -> None:
        res = run_mutation_verification(self.rt, seed=9701)
        self.assertEqual(res["killed_count"], 5)
        self.assertEqual(res["total_mutants"], 5)
        for mname, killed in res["details"].items():
            self.assertTrue(killed, f"Mutant survived: {mname}")

    def test_exact_oracle_parity_all_workloads_and_modes(self) -> None:
        workloads = build_v97_workloads(seed=9702)
        self.assertEqual(len(workloads), 6)
        init_state = make_initial_state(random.Random(9703))
        for wl in workloads:
            _, expected_hash = reference_oracle_python(init_state, wl["prog_mats"], wl["tasks"])
            pbuf = self.rt.pack_prog_mats(wl["prog_mats"])
            tbuf = self.rt.pack_tasks(wl["tasks"])
            for mode in (
                MODE_M0_REF_DENSE,
                MODE_M1_V96_PER_WARP_L0C,
                MODE_M2_HIER_EWMA_ONLY,
                MODE_M3_CROSSWARP_CHAIN_ONLY,
                MODE_M4_UNIFIED_V97,
                MODE_M5_ADAPTIVE_CVAR,
            ):
                self.rt.reset()
                sbuf = self.rt.pack_state(init_state)
                _, got_hash, _ = self.rt.dispatch_packed(
                    sbuf,
                    pbuf,
                    len(wl["prog_mats"]),
                    tbuf,
                    len(wl["tasks"]),
                    mode,
                    default_policy_for_mode(mode),
                    MUTANT_NONE,
                )
                self.assertEqual(got_hash, expected_hash, f"Mismatch on {wl['name']} mode={mode}")

    def test_hierarchical_ewma_escalation_on_global_storm(self) -> None:
        workloads = build_v97_workloads(seed=9704)
        wl_storm = workloads[1]  # train_global_fault_storm_25pct
        wl_noisy = workloads[2]  # train_noisy_neighbor_crosswarp
        init_state = make_initial_state(random.Random(9705))

        # Global storm: M2 hierarchical EWMA must escalate globally and curb aborts vs M1
        pbuf = self.rt.pack_prog_mats(wl_storm["prog_mats"])
        tbuf = self.rt.pack_tasks(wl_storm["tasks"])
        self.rt.reset()
        _, _, st_m1 = self.rt.dispatch_packed(
            self.rt.pack_state(init_state),
            pbuf,
            len(wl_storm["prog_mats"]),
            tbuf,
            len(wl_storm["tasks"]),
            MODE_M1_V96_PER_WARP_L0C,
            default_policy_for_mode(MODE_M1_V96_PER_WARP_L0C),
            MUTANT_NONE,
        )
        self.rt.reset()
        _, _, st_m2 = self.rt.dispatch_packed(
            self.rt.pack_state(init_state),
            pbuf,
            len(wl_storm["prog_mats"]),
            tbuf,
            len(wl_storm["tasks"]),
            MODE_M2_HIER_EWMA_ONLY,
            default_policy_for_mode(MODE_M2_HIER_EWMA_ONLY),
            MUTANT_NONE,
        )
        self.assertGreater(st_m2["hier_global_escalations"], 0)
        self.assertLessEqual(st_m2["chain_aborts"], st_m1["chain_aborts"])

        # Single noisy neighbor: M4 keeps healthy warps fused cross-warp while throttling Warp 0
        pbuf_n = self.rt.pack_prog_mats(wl_noisy["prog_mats"])
        tbuf_n = self.rt.pack_tasks(wl_noisy["tasks"])
        self.rt.reset()
        _, _, st_noisy = self.rt.dispatch_packed(
            self.rt.pack_state(init_state),
            pbuf_n,
            len(wl_noisy["prog_mats"]),
            tbuf_n,
            len(wl_noisy["tasks"]),
            MODE_M4_UNIFIED_V97,
            default_policy_for_mode(MODE_M4_UNIFIED_V97),
            MUTANT_NONE,
        )
        self.assertGreater(st_noisy["warp_ewma_throttles"], 0)
        self.assertGreater(st_noisy["cross_warp_chain_fusions"], 0)

    def test_crosswarp_chain_fusion_and_selective_rollback(self) -> None:
        # 1. Homogeneous 4-warp chains trigger cross-warp chain fusion in M3/M4
        wl_homog = build_v97_workloads(seed=9706)[0]  # train_crosswarp_homog_chains
        init_state = make_initial_state(random.Random(9707))
        pbuf = self.rt.pack_prog_mats(wl_homog["prog_mats"])
        tbuf = self.rt.pack_tasks(wl_homog["tasks"])
        self.rt.reset()
        _, _, st_m3 = self.rt.dispatch_packed(
            self.rt.pack_state(init_state),
            pbuf,
            len(wl_homog["prog_mats"]),
            tbuf,
            len(wl_homog["tasks"]),
            MODE_M3_CROSSWARP_CHAIN_ONLY,
            default_policy_for_mode(MODE_M3_CROSSWARP_CHAIN_ONLY),
            MUTANT_NONE,
        )
        self.assertGreater(st_m3["cross_warp_chain_fusions"], 0)

        # 2. Selective per-warp rollback inside a fused 2-warp homogeneous chain
        rng = random.Random(9708)
        st0 = make_initial_state(rng)
        cl = [0, 1, 2, 3]
        m0 = make_sparse_row_program(rng, [0, 1], cl)
        m1 = make_sparse_row_program(rng, [1, 2], cl)
        mats = [m0, m1]
        masks = [compute_row_masks_py(m) for m in mats]
        tasks = [
            # Warp 0 faults on link 1
            {"prog_id": 0, "prog_version": 1, "steps": 3, "prog_index": 0, "read_row_mask": masks[0][0], "write_row_mask": masks[0][1], "warp_mask": 1, "fault_flag": 0},
            {"prog_id": 1, "prog_version": 1, "steps": 2, "prog_index": 1, "read_row_mask": masks[1][0], "write_row_mask": masks[1][1], "warp_mask": 1, "fault_flag": 1},
            # Warp 1 executes the identical chain cleanly
            {"prog_id": 0, "prog_version": 1, "steps": 3, "prog_index": 0, "read_row_mask": masks[0][0], "write_row_mask": masks[0][1], "warp_mask": 2, "fault_flag": 0},
            {"prog_id": 1, "prog_version": 1, "steps": 2, "prog_index": 1, "read_row_mask": masks[1][0], "write_row_mask": masks[1][1], "warp_mask": 2, "fault_flag": 0},
        ]
        _, expected_hash = reference_oracle_python(st0, mats, tasks)
        self.rt.reset()
        _, got_hash, stats = self.rt.dispatch_packed(
            self.rt.pack_state(st0),
            self.rt.pack_prog_mats(mats),
            len(mats),
            self.rt.pack_tasks(tasks),
            len(tasks),
            MODE_M4_UNIFIED_V97,
            GnoV97Policy(16, 16, 2, 8, 80, 1, 1, 1),
            MUTANT_NONE,
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertGreater(stats["cross_warp_chain_fusions"], 0)
        self.assertGreater(stats["fault_rollbacks"], 0)

    def test_ghost_filter_zero_inserts_on_streaming(self) -> None:
        wl_stream = build_v97_workloads(seed=9709)[5]  # holdout_unique_chain_streaming
        init_state = make_initial_state(random.Random(9710))
        _, expected_hash = reference_oracle_python(
            init_state, wl_stream["prog_mats"], wl_stream["tasks"]
        )
        self.rt.reset()
        _, got_hash, stats = self.rt.dispatch_packed(
            self.rt.pack_state(init_state),
            self.rt.pack_prog_mats(wl_stream["prog_mats"]),
            len(wl_stream["prog_mats"]),
            self.rt.pack_tasks(wl_stream["tasks"]),
            len(wl_stream["tasks"]),
            MODE_M4_UNIFIED_V97,
            default_policy_for_mode(MODE_M4_UNIFIED_V97),
            MUTANT_NONE,
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertEqual(stats["l0c_inserts"], 0)
        self.assertGreater(stats["l0c_ghost_filtered"], 0)

    def test_cache_bytes_reported(self) -> None:
        cb = self.rt.cache_bytes()
        self.assertGreater(cb, 0)
        self.assertLess(cb, 4_000_000)


if __name__ == "__main__":
    unittest.main()
