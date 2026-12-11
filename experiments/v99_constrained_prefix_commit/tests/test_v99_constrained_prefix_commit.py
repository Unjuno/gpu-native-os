"""Unit tests for v9.9 (GNO-OS-V99-CONSTRAINED-SAFETY-PREFIX-COMMIT)."""

from __future__ import annotations

import ctypes
import random
import statistics
import unittest
from pathlib import Path

from experiments.v99_constrained_prefix_commit.experiment import (
    build_v99_workloads,
    make_initial_state,
    run_mutation_verification,
    run_policy_search_comparison,
)
from experiments.v99_constrained_prefix_commit.runtime import (
    ALL_MODES,
    DIM,
    GHOST_CAP,
    GnoV99Runtime,
    L0C_CAP,
    L0C_SETS,
    L0C_WAYS,
    MAX_CHAIN,
    MAX_MATS,
    MAX_NNZ,
    MAX_OPS,
    MAX_POWS,
    MODE_M0_NO_CHAIN,
    MODE_M1_V96_BASELINE,
    MODE_M2_V98_UNIFIED,
    MODE_M3_PREFIX_COMMIT,
    MODE_M4_UNIFIED_V99,
    MODE_M5_CONSTRAINED_EVOLVED_V99,
    N_WARPS,
    OP_INJECT_FAULT,
    OP_IS_FENCE,
    OP_VERSION_BUMP,
    OpV99,
    PolicyV99,
    StatsV99,
    default_policy_for_mode,
    enforce_safety_invariants,
    is_safety_invariant_compliant,
    policy_from_list,
    reference_oracle_python,
    verify_symbolic_v99_properties,
)

_KERNEL_C = Path(__file__).resolve().parent.parent / "v99_kernel.c"


class TestV99ConstrainedPrefixCommit(unittest.TestCase):
    rt: GnoV99Runtime | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if _KERNEL_C.exists():
            cls.rt = GnoV99Runtime()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.rt is not None:
            cls.rt.close()
            cls.rt = None

    def _require_runtime(self) -> GnoV99Runtime:
        if self.rt is None:
            self.skipTest("v99_kernel.c not present yet")
        return self.rt

    def test_abi_struct_layouts_and_constants(self) -> None:
        self.assertEqual(DIM, 256)
        self.assertEqual(N_WARPS, 4)
        self.assertEqual(MAX_NNZ, 2048)
        self.assertEqual(MAX_POWS, 4)
        self.assertEqual(MAX_CHAIN, 8)
        self.assertEqual(MAX_OPS, 128)
        self.assertEqual(L0C_SETS, 16)
        self.assertEqual(L0C_WAYS, 2)
        self.assertEqual(L0C_CAP, 32)
        self.assertEqual(GHOST_CAP, 64)
        self.assertEqual(MAX_MATS, 64)

        self.assertEqual(OP_IS_FENCE, 1)
        self.assertEqual(OP_INJECT_FAULT, 2)
        self.assertEqual(OP_VERSION_BUMP, 4)

        self.assertEqual(ctypes.sizeof(PolicyV99), 48)
        self.assertEqual(ctypes.sizeof(OpV99), 24)
        self.assertEqual(ctypes.sizeof(StatsV99), 200)

        p0 = default_policy_for_mode(MODE_M0_NO_CHAIN)
        self.assertEqual(p0.max_chain_len, 1)
        self.assertEqual(p0.enable_prefix_commit, 0)
        self.assertEqual(p0.utility_decay_interval, 0)

        p1 = default_policy_for_mode(MODE_M1_V96_BASELINE)
        self.assertEqual(p1.max_chain_len, 4)
        self.assertEqual(p1.global_esc_thresh, 256)
        self.assertEqual(p1.enable_crosswarp_fusion, 0)

        p2 = default_policy_for_mode(MODE_M2_V98_UNIFIED)
        self.assertEqual(p2.enable_crosswarp_fusion, 1)
        self.assertEqual(p2.enable_weighted_admission, 1)
        self.assertEqual(p2.enable_utility_eviction, 1)
        self.assertEqual(p2.enable_fast_decay, 1)
        self.assertEqual(p2.enable_ghost_filter, 1)
        self.assertEqual(p2.enable_prefix_commit, 0)
        self.assertEqual(p2.utility_decay_interval, 0)

        p3 = default_policy_for_mode(MODE_M3_PREFIX_COMMIT)
        self.assertEqual(p3.enable_prefix_commit, 1)
        self.assertEqual(p3.utility_decay_interval, 0)

        p4 = default_policy_for_mode(MODE_M4_UNIFIED_V99)
        self.assertEqual(p4.enable_prefix_commit, 1)
        self.assertEqual(p4.utility_decay_interval, 8)
        self.assertTrue(is_safety_invariant_compliant(p4))

        p5 = default_policy_for_mode(MODE_M5_CONSTRAINED_EVOLVED_V99)
        self.assertTrue(is_safety_invariant_compliant(p5))

    def test_sympy_symbolic_proof(self) -> None:
        res = verify_symbolic_v99_properties()
        self.assertEqual(res["status"], "sympy_symbolic_verified")
        self.assertTrue(res["prefix_commit_associative_equivalence_verified"])
        self.assertTrue(res["utility_half_life_decay_boundedness_verified"])
        self.assertTrue(res["safety_invariant_constraint_preservation_verified"])

    def test_workloads_constraints_and_oracle_determinism(self) -> None:
        workloads = build_v99_workloads(seed=9901)
        self.assertEqual(len(workloads), 6)
        train_wls = [w for w in workloads if w["split"] == "train"]
        test_wls = [w for w in workloads if w["split"] == "test"]
        self.assertEqual(len(train_wls), 3)
        self.assertEqual(len(test_wls), 3)

        init_state = make_initial_state(random.Random(9902))
        for wl in workloads:
            ops = wl["ops"]
            self.assertLessEqual(len(ops), MAX_OPS)
            for op in ops:
                flags = int(op.get("flags", 0))
                if not (flags & OP_IS_FENCE):
                    self.assertGreaterEqual(int(op["steps"]), 1)
                    self.assertLessEqual(int(op["steps"]), 15)
            for mat in wl["matrices"]:
                self.assertLessEqual(mat.nnz, MAX_NNZ)
            _, h1 = reference_oracle_python(init_state, wl["matrices"], ops)
            _, h2 = reference_oracle_python(init_state, wl["matrices"], ops)
            self.assertEqual(h1, h2)

    def test_safety_invariant_guardrail_helper(self) -> None:
        unsafe_vec = [4, 12, 3, 16, 3, 1, 0, 0, 1, 0, 1, 8]
        self.assertFalse(is_safety_invariant_compliant(policy_from_list(unsafe_vec)))
        safe_vec = enforce_safety_invariants(unsafe_vec)
        safe_pol = policy_from_list(safe_vec)
        self.assertTrue(is_safety_invariant_compliant(safe_pol))
        self.assertEqual(safe_pol.enable_prefix_commit, 1)
        self.assertEqual(safe_pol.utility_decay_interval, 8)

    def test_all_five_mutants_killed(self) -> None:
        rt = self._require_runtime()
        res = run_mutation_verification(rt, seed=9903)
        self.assertEqual(res["killed_count"], 5)
        self.assertEqual(res["total_mutants"], 5)
        for mname, killed in res["details"].items():
            self.assertTrue(killed, f"Mutant survived: {mname}")

    def test_exact_oracle_parity_all_6x6_modes_and_workloads(self) -> None:
        rt = self._require_runtime()
        workloads = build_v99_workloads(seed=9904)
        init_state = make_initial_state(random.Random(9905))
        checked = 0
        for wl in workloads:
            _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
            obuf = rt.pack_ops(wl["ops"])
            for mode in ALL_MODES:
                rt.reset()
                rt.register_matrices(wl["matrices"])
                sbuf = rt.pack_state(init_state)
                _, got_hash, _ = rt.run_packed(
                    sbuf,
                    obuf,
                    len(wl["ops"]),
                    default_policy_for_mode(mode),
                )
                self.assertEqual(
                    got_hash,
                    expected_hash,
                    f"Oracle mismatch on {wl['name']} mode={mode}",
                )
                checked += 1
        self.assertEqual(checked, 36)

    def test_prefix_commit_reduces_rollback_replays(self) -> None:
        rt = self._require_runtime()
        wl = build_v99_workloads(seed=9906)[0]  # train_late_fault_prefix_chains
        init_state = make_initial_state(random.Random(9907))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m2, st_m2 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M2_V98_UNIFIED),
        )
        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m3, st_m3 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M3_PREFIX_COMMIT),
        )
        self.assertEqual(h_m2, expected_hash)
        self.assertEqual(h_m3, expected_hash)
        self.assertGreater(int(st_m3["prefix_commits"]), 0)
        self.assertGreater(int(st_m3["prefix_ops_saved"]), 0)
        self.assertLess(int(st_m3["rollback_replays"]), int(st_m2["rollback_replays"]))

    def test_utility_half_life_decay_on_phase_shift(self) -> None:
        rt = self._require_runtime()
        wl = build_v99_workloads(seed=9908)[1]  # train_phase_shift_utility_decay
        init_state = make_initial_state(random.Random(9909))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m3, st_m3 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M3_PREFIX_COMMIT),
        )
        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m4, st_m4 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V99),
        )
        self.assertEqual(h_m3, expected_hash)
        self.assertEqual(h_m4, expected_hash)
        self.assertEqual(int(st_m3["l0c_utility_decays"]), 0)
        self.assertGreater(int(st_m4["l0c_utility_decays"]), 0)

    def test_weighted_admission_on_crosswarp_homog(self) -> None:
        rt = self._require_runtime()
        wl = build_v99_workloads(seed=9910)[2]  # train_crosswarp_homog_chains
        init_state = make_initial_state(random.Random(9911))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V99),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertGreater(int(stats["l0c_weighted_admits"]), 0)
        self.assertGreater(int(stats["l0c_hits"]), 0)

    def test_streaming_ghost_filter_zero_inserts(self) -> None:
        rt = self._require_runtime()
        wl = build_v99_workloads(seed=9912)[5]  # holdout_unique_chain_streaming
        init_state = make_initial_state(random.Random(9913))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V99),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertEqual(int(stats["l0c_inserts"]), 0)
        self.assertGreater(int(stats["l0c_ghost_filtered"]), 0)

    def test_constrained_policy_search_preserves_safety_invariants(self) -> None:
        rt = self._require_runtime()
        workloads = build_v99_workloads(seed=9914)
        init_state = make_initial_state(random.Random(9915))
        init_buf = rt.pack_state(init_state)

        packed_all = []
        baseline_m1_us = {}
        pol_m1 = default_policy_for_mode(MODE_M1_V96_BASELINE)
        for wl in workloads:
            _, oracle_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
            obuf = rt.pack_ops(wl["ops"])
            pw = {
                "name": wl["name"],
                "split": wl["split"],
                "matrices": wl["matrices"],
                "num_ops": len(wl["ops"]),
                "init_buf": init_buf,
                "op_buf": obuf,
                "oracle_hash": oracle_hash,
            }
            packed_all.append(pw)
            times = []
            for _ in range(3):
                rt.reset()
                rt.register_matrices(wl["matrices"])
                st = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                us, h, _ = rt.run_packed(st, obuf, len(wl["ops"]), pol_m1)
                self.assertEqual(h, oracle_hash)
                times.append(us)
            baseline_m1_us[str(wl["name"])] = statistics.median(times)

        packed_train = [pw for pw in packed_all if pw["split"] == "train"]
        packed_test = [pw for pw in packed_all if pw["split"] == "test"]
        evolved_pol, rows = run_policy_search_comparison(
            rt, packed_train, packed_test, baseline_m1_us, seed=9914, budget=6
        )
        self.assertEqual(len(rows), 3)
        self.assertTrue(is_safety_invariant_compliant(evolved_pol))
        constrained_row = [r for r in rows if r["optimizer"] == "evo_constrained_cvar_minimax"][0]
        self.assertEqual(constrained_row["safety_invariants_locked"], 1)
        self.assertEqual(constrained_row["streaming_l0c_inserts"], 0)


if __name__ == "__main__":
    unittest.main()
