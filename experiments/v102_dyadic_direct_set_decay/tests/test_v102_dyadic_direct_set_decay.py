"""Unit tests for v10.2 (GNO-OS-V102-DYADIC-DIRECT-SET-DECAY)."""

from __future__ import annotations

import ctypes
import random
import statistics
import unittest
from pathlib import Path

from experiments.v102_dyadic_direct_set_decay.experiment import (
    build_matrix_bank,
    build_v102_workloads,
    make_initial_state,
    run_mutation_verification,
    run_policy_search_comparison,
)
from experiments.v102_dyadic_direct_set_decay.runtime import (
    ADAPTIVE_MISS_STREAK_THRESH,
    ALL_MODES,
    DIM,
    GHOST_CAP,
    GnoV102Runtime,
    L0C_CAP,
    L0C_SETS,
    L0C_WAYS,
    MAX_CHAIN,
    MAX_MATS,
    MAX_NNZ,
    MAX_OPS,
    MAX_POWS,
    MIN_CONSTRAINED_CHAIN_LEN,
    MODE_M0_NO_CHAIN,
    MODE_M1_V96_BASELINE,
    MODE_M2_V101_UNIFIED,
    MODE_M3_V102_DYADIC_DIRECT,
    MODE_M4_UNIFIED_V102,
    MODE_M5_CONSTRAINED_EVOLVED_V102,
    N_WARPS,
    OP_INJECT_FAULT,
    OP_IS_FENCE,
    OP_VERSION_BUMP,
    OpV102,
    PolicyV102,
    SAFETY_INVARIANT_INDICES,
    SET_MISS_STREAK_THRESH,
    StatsV102,
    WARMUP_HITS_GATE,
    compute_replay_bounded_cvar_objective,
    default_policy_for_mode,
    enforce_safety_invariants,
    is_safety_invariant_compliant,
    policy_from_list,
    policy_to_list,
    reference_oracle_python,
    verify_symbolic_v102_properties,
)

_KERNEL_C = Path(__file__).resolve().parent.parent / "v102_kernel.c"


class TestV102DyadicDirectSetDecay(unittest.TestCase):
    rt: GnoV102Runtime | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if _KERNEL_C.exists():
            cls.rt = GnoV102Runtime()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.rt is not None:
            cls.rt.close()
            cls.rt = None

    def _require_runtime(self) -> GnoV102Runtime:
        if self.rt is None:
            self.skipTest("v102_kernel.c not present yet")
        return self.rt

    def test_01_abi_struct_layouts_and_constants(self) -> None:
        self.assertEqual(DIM, 256)
        self.assertEqual(N_WARPS, 4)
        self.assertEqual(MAX_NNZ, 2048)
        self.assertEqual(MAX_POWS, 4)
        self.assertEqual(MAX_CHAIN, 8)
        self.assertEqual(MAX_OPS, 512)
        self.assertEqual(L0C_SETS, 16)
        self.assertEqual(L0C_WAYS, 2)
        self.assertEqual(L0C_CAP, 32)
        self.assertEqual(GHOST_CAP, 64)
        self.assertEqual(MAX_MATS, 64)
        self.assertEqual(ADAPTIVE_MISS_STREAK_THRESH, 4)
        self.assertEqual(SET_MISS_STREAK_THRESH, 2)
        self.assertEqual(WARMUP_HITS_GATE, 2)
        self.assertEqual(MIN_CONSTRAINED_CHAIN_LEN, 4)
        self.assertEqual(SAFETY_INVARIANT_INDICES, (6, 7, 9, 10, 11, 12))

        self.assertEqual(ctypes.sizeof(PolicyV102), 68)
        self.assertEqual(ctypes.sizeof(OpV102), 24)
        self.assertEqual(ctypes.sizeof(StatsV102), 256)

        p0 = default_policy_for_mode(MODE_M0_NO_CHAIN)
        self.assertEqual(
            policy_to_list(p0),
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )

        p1 = default_policy_for_mode(MODE_M1_V96_BASELINE)
        self.assertEqual(
            policy_to_list(p1),
            [4, 12, 3, 256, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )

        p2 = default_policy_for_mode(MODE_M2_V101_UNIFIED)
        self.assertEqual(
            policy_to_list(p2),
            [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 8],
        )
        self.assertTrue(is_safety_invariant_compliant(p2))

        p3 = default_policy_for_mode(MODE_M3_V102_DYADIC_DIRECT)
        self.assertEqual(
            policy_to_list(p3),
            [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 8],
        )
        self.assertTrue(is_safety_invariant_compliant(p3))

        p4 = default_policy_for_mode(MODE_M4_UNIFIED_V102)
        self.assertEqual(
            policy_to_list(p4),
            [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 8],
        )
        self.assertTrue(is_safety_invariant_compliant(p4))

        p5 = default_policy_for_mode(MODE_M5_CONSTRAINED_EVOLVED_V102)
        self.assertTrue(is_safety_invariant_compliant(p5))

    def test_02_sympy_symbolic_proof(self) -> None:
        res = verify_symbolic_v102_properties()
        self.assertEqual(res["status"], "sympy_symbolic_verified")
        self.assertTrue(res["dyadic_direct_apply_equivalence_verified"])
        self.assertTrue(res["warmup_gated_set_scoped_decay_bound_verified"])
        self.assertTrue(res["seven_invariant_guardrail_and_replay_bound_verified"])

    def test_03_workloads_constraints_and_oracle_determinism(self) -> None:
        workloads = build_v102_workloads(seed=10201)
        self.assertEqual(len(workloads), 6)
        train_wls = [w for w in workloads if w["split"] == "train"]
        test_wls = [w for w in workloads if w["split"] == "test"]
        self.assertEqual(len(train_wls), 3)
        self.assertEqual(len(test_wls), 3)

        init_state = make_initial_state(random.Random(10202))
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

    def test_04_seven_invariant_guardrail_helper(self) -> None:
        # Violates all 6 boolean safety knobs and chain-length floor (max_chain_len=2 < 4)
        unsafe_vec = [2, 12, 3, 16, 3, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 8]
        self.assertFalse(is_safety_invariant_compliant(policy_from_list(unsafe_vec)))

        # Violating each locked knob individually fails compliance
        base_ok = [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 8]
        self.assertTrue(is_safety_invariant_compliant(policy_from_list(base_ok)))
        for idx in SAFETY_INVARIANT_INDICES:
            v = list(base_ok)
            v[idx] = 0
            self.assertFalse(is_safety_invariant_compliant(policy_from_list(v)))

        # Violating chain-length floor fails compliance
        short_chain = list(base_ok)
        short_chain[0] = 2
        self.assertFalse(is_safety_invariant_compliant(policy_from_list(short_chain)))

        # Enforcing restores all 7 invariants while preserving free knobs (14, 15, 16)
        safe_vec = enforce_safety_invariants(unsafe_vec)
        safe_pol = policy_from_list(safe_vec)
        self.assertTrue(is_safety_invariant_compliant(safe_pol))
        self.assertEqual(safe_pol.max_chain_len, MIN_CONSTRAINED_CHAIN_LEN)
        self.assertEqual(safe_pol.enable_weighted_admission, 1)
        self.assertEqual(safe_pol.enable_utility_eviction, 1)
        self.assertEqual(safe_pol.enable_ghost_filter, 1)
        self.assertEqual(safe_pol.enable_prefix_commit, 1)
        self.assertEqual(safe_pol.enable_direct_prefix_bypass, 1)
        self.assertEqual(safe_pol.enable_ghost_direct_exec, 1)
        # Free knobs remain untouched
        self.assertEqual(safe_pol.enable_dyadic_direct_apply, 0)
        self.assertEqual(safe_pol.enable_set_scoped_decay, 0)
        self.assertEqual(safe_pol.utility_decay_interval, 8)

    def test_05_oracle_rejects_invalid_steps_and_warp_id(self) -> None:
        wl = build_v102_workloads(seed=10299)[0]
        init_state = make_initial_state(random.Random(10298))
        bad_step_hi = [{"warp_id": 0, "mat_id": 0, "steps": 16, "flags": 0, "expected_version": 1}]
        bad_step_lo = [{"warp_id": 0, "mat_id": 0, "steps": 0, "flags": 0, "expected_version": 1}]
        with self.assertRaises(ValueError):
            reference_oracle_python(init_state, wl["matrices"], bad_step_hi)
        with self.assertRaises(ValueError):
            reference_oracle_python(init_state, wl["matrices"], bad_step_lo)
        with self.assertRaises(ValueError):
            GnoV102Runtime.pack_ops(bad_step_hi)
        with self.assertRaises(ValueError):
            GnoV102Runtime.pack_ops(bad_step_lo)

        bad_warp_op = [{"warp_id": 4, "mat_id": 0, "steps": 1, "flags": 0, "expected_version": 1}]
        with self.assertRaises(ValueError):
            reference_oracle_python(init_state, wl["matrices"], bad_warp_op)

    def test_06_oracle_fault_and_version_bump_semantics(self) -> None:
        rng = random.Random(10250)
        mats = build_matrix_bank(rng, num_mats=4, version=1)
        init_state = make_initial_state(rng)

        # Injected fault leaves state unchanged
        st_clean, h_clean = reference_oracle_python(init_state, mats, [])
        st_fault, h_fault = reference_oracle_python(
            init_state,
            mats,
            [{"warp_id": 0, "mat_id": 0, "steps": 7, "flags": OP_INJECT_FAULT, "expected_version": 1}],
        )
        self.assertEqual(h_fault, h_clean)
        self.assertEqual(st_fault, st_clean)

        # Version bump to v=2 makes subsequent expected_version=1 op fault (no-op)
        ops_bump = [
            {"warp_id": 0, "mat_id": 0, "steps": 3, "flags": OP_VERSION_BUMP, "expected_version": 2},
            {"warp_id": 0, "mat_id": 0, "steps": 5, "flags": 0, "expected_version": 1},
        ]
        ops_only_first = [
            {"warp_id": 0, "mat_id": 0, "steps": 3, "flags": OP_VERSION_BUMP, "expected_version": 2},
        ]
        _, h_bump = reference_oracle_python(init_state, mats, ops_bump)
        _, h_first = reference_oracle_python(init_state, mats, ops_only_first)
        self.assertEqual(h_bump, h_first)
        self.assertNotEqual(h_bump, h_clean)

    def test_07_replay_bounded_cvar_objective_helper(self) -> None:
        obj_zero = compute_replay_bounded_cvar_objective(1.5, 1.1, total_replays=0, total_ops=512)
        obj_some = compute_replay_bounded_cvar_objective(1.5, 1.1, total_replays=32, total_ops=512)
        self.assertAlmostEqual(obj_zero, 1.3, places=6)
        self.assertAlmostEqual(obj_some, 1.3 - 0.02 * (32.0 / 512.0), places=6)
        self.assertGreater(obj_zero, obj_some)

    def test_08_all_five_mutants_killed(self) -> None:
        rt = self._require_runtime()
        res = run_mutation_verification(rt, seed=10203)
        self.assertEqual(res["killed_count"], 5)
        self.assertEqual(res["total_mutants"], 5)
        for mname, killed in res["details"].items():
            self.assertTrue(killed, f"Mutant survived: {mname}")

    def test_09_exact_oracle_parity_all_6x6_modes_and_workloads(self) -> None:
        rt = self._require_runtime()
        workloads = build_v102_workloads(seed=10204)
        init_state = make_initial_state(random.Random(10205))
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

    def test_10_dyadic_direct_apply_counters_on_streaming_512_vs_m2(self) -> None:
        rt = self._require_runtime()
        wl = build_v102_workloads(seed=10206)[5]  # holdout_unique_chain_streaming_512
        init_state = make_initial_state(random.Random(10207))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        pol_m2 = default_policy_for_mode(MODE_M2_V101_UNIFIED)
        pol_m3 = default_policy_for_mode(MODE_M3_V102_DYADIC_DIRECT)
        pol_m4 = default_policy_for_mode(MODE_M4_UNIFIED_V102)

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h2, st_m2 = rt.run_packed(rt.pack_state(init_state), obuf, len(wl["ops"]), pol_m2)
        self.assertEqual(h2, expected_hash)

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h3, st_m3 = rt.run_packed(rt.pack_state(init_state), obuf, len(wl["ops"]), pol_m3)
        self.assertEqual(h3, expected_hash)

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h4, st_m4 = rt.run_packed(rt.pack_state(init_state), obuf, len(wl["ops"]), pol_m4)
        self.assertEqual(h4, expected_hash)

        self.assertEqual(int(st_m2["dyadic_direct_applies"]), 0)
        self.assertEqual(int(st_m2["dyadic_spmv_passes"]), 0)

        self.assertGreater(int(st_m3["dyadic_direct_applies"]), 0)
        self.assertGreater(int(st_m3["dyadic_spmv_passes"]), 0)
        self.assertEqual(int(st_m3["ghost_direct_exec_bypasses"]), 128)
        self.assertEqual(int(st_m3["ghost_direct_ops_bypassed"]), 512)
        self.assertEqual(int(st_m3["l0c_inserts"]), 0)
        self.assertEqual(int(st_m3["l0c_ghost_filtered"]), 128)

        self.assertGreater(int(st_m4["dyadic_direct_applies"]), 0)
        self.assertGreater(int(st_m4["dyadic_spmv_passes"]), 0)
        self.assertEqual(int(st_m4["ghost_direct_exec_bypasses"]), 128)
        self.assertEqual(int(st_m4["ghost_direct_ops_bypassed"]), 512)
        self.assertEqual(int(st_m4["l0c_inserts"]), 0)
        self.assertEqual(int(st_m4["l0c_ghost_filtered"]), 128)

    def test_11_set_scoped_decay_triggers_on_multiphase_workloads(self) -> None:
        rt = self._require_runtime()
        workloads = build_v102_workloads(seed=10208)
        init_state = make_initial_state(random.Random(10209))
        pol_m3 = default_policy_for_mode(MODE_M3_V102_DYADIC_DIRECT)
        pol_m4 = default_policy_for_mode(MODE_M4_UNIFIED_V102)

        for idx in (1, 4):  # train_long_multiphase_decay, holdout_long_multiphase_storm
            wl = workloads[idx]
            _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
            obuf = rt.pack_ops(wl["ops"])

            rt.reset()
            rt.register_matrices(wl["matrices"])
            _, h_m3, st_m3 = rt.run_packed(rt.pack_state(init_state), obuf, len(wl["ops"]), pol_m3)
            rt.reset()
            rt.register_matrices(wl["matrices"])
            _, h_m4, st_m4 = rt.run_packed(rt.pack_state(init_state), obuf, len(wl["ops"]), pol_m4)

            self.assertEqual(h_m3, expected_hash)
            self.assertEqual(h_m4, expected_hash)
            self.assertEqual(int(st_m3["l0c_set_scoped_decays"]), 0)
            if idx == 1:
                self.assertGreater(int(st_m4["l0c_set_scoped_decays"]), 0)
            else:
                self.assertGreater(int(st_m4["l0c_adaptive_decays"]), 0)
            self.assertGreater(int(st_m4["l0c_utility_decays"]), 0)

    def test_12_direct_prefix_bypass_preserves_late_fault_benefit(self) -> None:
        rt = self._require_runtime()
        wl = build_v102_workloads(seed=10210)[0]  # train_late_fault_direct_prefix
        init_state = make_initial_state(random.Random(10211))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V102),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertGreater(int(stats["prefix_l0c_bypasses"]), 0)
        self.assertGreater(int(stats["prefix_commits"]), 0)

    def test_13_weighted_admission_on_crosswarp_homog_512(self) -> None:
        rt = self._require_runtime()
        wl = build_v102_workloads(seed=10212)[2]  # train_crosswarp_homog_512
        init_state = make_initial_state(random.Random(10213))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V102),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertGreater(int(stats["l0c_weighted_admits"]), 0)
        self.assertGreater(int(stats["l0c_hits"]), 0)

    def test_14_constrained_policy_search_preserves_seven_invariants(self) -> None:
        rt = self._require_runtime()
        workloads = build_v102_workloads(seed=10214)
        init_state = make_initial_state(random.Random(10215))
        init_buf = rt.pack_state(init_state)

        packed_all = []
        baseline_m1_us = {}
        baseline_m2_us = {}
        pol_m1 = default_policy_for_mode(MODE_M1_V96_BASELINE)
        pol_m2 = default_policy_for_mode(MODE_M2_V101_UNIFIED)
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
            t1 = []
            t2 = []
            for _ in range(3):
                rt.reset()
                rt.register_matrices(wl["matrices"])
                st = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                us, h, _ = rt.run_packed(st, obuf, len(wl["ops"]), pol_m1)
                self.assertEqual(h, oracle_hash)
                t1.append(us)

                rt.reset()
                rt.register_matrices(wl["matrices"])
                st2 = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st2, init_buf, ctypes.sizeof(st2))
                us2, h2, _ = rt.run_packed(st2, obuf, len(wl["ops"]), pol_m2)
                self.assertEqual(h2, oracle_hash)
                t2.append(us2)
            baseline_m1_us[str(wl["name"])] = statistics.median(t1)
            baseline_m2_us[str(wl["name"])] = statistics.median(t2)

        packed_train = [pw for pw in packed_all if pw["split"] == "train"]
        packed_test = [pw for pw in packed_all if pw["split"] == "test"]
        evolved_pol, rows = run_policy_search_comparison(
            rt,
            packed_train,
            packed_test,
            baseline_m1_us,
            seed=10214,
            budget=6,
            baseline_m2_us=baseline_m2_us,
        )
        self.assertEqual(len(rows), 3)
        self.assertTrue(is_safety_invariant_compliant(evolved_pol))
        self.assertGreaterEqual(int(evolved_pol.max_chain_len), MIN_CONSTRAINED_CHAIN_LEN)
        constrained_row = [r for r in rows if r["optimizer"] == "evo_7inv_cvar_minimax"][0]
        self.assertEqual(constrained_row["seven_invariants_held"], 1)
        self.assertEqual(constrained_row["streaming_l0c_inserts"], 0)
        self.assertGreaterEqual(int(constrained_row["holdout_late_fault_replays"]), 0)

    def test_15_deterministic_thread_cpu_timing(self) -> None:
        rt = self._require_runtime()
        wl = build_v102_workloads(seed=10216)[2]  # train_crosswarp_homog_512
        init_state = make_initial_state(random.Random(10217))
        rt.reset()
        rt.register_matrices(wl["matrices"])
        elapsed_us, _, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V102),
        )
        self.assertGreater(elapsed_us, 0.0)
        if int(stats["total_ns"]) > 0:
            self.assertAlmostEqual(
                elapsed_us,
                float(stats["total_ns"]) / 1000.0,
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
