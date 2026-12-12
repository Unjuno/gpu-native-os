"""Unit tests for v10.1 (GNO-OS-V101-GHOST-GATED-DIRECT-EXEC)."""

from __future__ import annotations

import ctypes
import random
import statistics
import unittest
from pathlib import Path

from experiments.v101_ghost_gated_direct_exec.experiment import (
    build_v101_workloads,
    make_initial_state,
    run_mutation_verification,
    run_policy_search_comparison,
)
from experiments.v101_ghost_gated_direct_exec.runtime import (
    ADAPTIVE_MISS_STREAK_THRESH,
    ALL_MODES,
    DIM,
    GHOST_CAP,
    GnoV101Runtime,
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
    MODE_M2_V100_UNIFIED,
    MODE_M3_V101_GHOST_DIRECT,
    MODE_M4_UNIFIED_V101,
    MODE_M5_CONSTRAINED_EVOLVED_V101,
    N_WARPS,
    OP_IS_FENCE,
    OpV101,
    PolicyV101,
    SAFETY_INVARIANT_INDICES,
    StatsV101,
    default_policy_for_mode,
    enforce_safety_invariants,
    is_safety_invariant_compliant,
    policy_from_list,
    policy_to_list,
    reference_oracle_python,
    verify_symbolic_v101_properties,
)

_KERNEL_C = Path(__file__).resolve().parent.parent / "v101_kernel.c"


class TestV101GhostGatedDirectExec(unittest.TestCase):
    rt: GnoV101Runtime | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if _KERNEL_C.exists():
            cls.rt = GnoV101Runtime()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.rt is not None:
            cls.rt.close()
            cls.rt = None

    def _require_runtime(self) -> GnoV101Runtime:
        if self.rt is None:
            self.skipTest("v101_kernel.c not present yet")
        return self.rt

    def test_abi_struct_layouts_and_constants(self) -> None:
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
        self.assertEqual(MIN_CONSTRAINED_CHAIN_LEN, 4)
        self.assertEqual(SAFETY_INVARIANT_INDICES, (6, 7, 9, 12))

        self.assertEqual(ctypes.sizeof(PolicyV101), 60)
        self.assertEqual(ctypes.sizeof(OpV101), 24)
        self.assertEqual(ctypes.sizeof(StatsV101), 232)

        p0 = default_policy_for_mode(MODE_M0_NO_CHAIN)
        self.assertEqual(
            policy_to_list(p0),
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )

        p1 = default_policy_for_mode(MODE_M1_V96_BASELINE)
        self.assertEqual(
            policy_to_list(p1),
            [4, 12, 3, 256, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )

        p2 = default_policy_for_mode(MODE_M2_V100_UNIFIED)
        self.assertEqual(
            policy_to_list(p2),
            [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 0, 0, 8],
        )
        self.assertFalse(is_safety_invariant_compliant(p2))

        p3 = default_policy_for_mode(MODE_M3_V101_GHOST_DIRECT)
        self.assertEqual(
            policy_to_list(p3),
            [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 0, 8],
        )
        self.assertTrue(is_safety_invariant_compliant(p3))

        p4 = default_policy_for_mode(MODE_M4_UNIFIED_V101)
        self.assertEqual(
            policy_to_list(p4),
            [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 8],
        )
        self.assertTrue(is_safety_invariant_compliant(p4))

        p5 = default_policy_for_mode(MODE_M5_CONSTRAINED_EVOLVED_V101)
        self.assertTrue(is_safety_invariant_compliant(p5))

    def test_sympy_symbolic_proof(self) -> None:
        res = verify_symbolic_v101_properties()
        self.assertEqual(res["status"], "sympy_symbolic_verified")
        self.assertTrue(res["ghost_direct_exec_equivalence_verified"])
        self.assertTrue(res["adaptive_phase_shift_decay_dominance_verified"])
        self.assertTrue(res["five_invariant_safety_and_chain_floor_verified"])

    def test_workloads_constraints_and_oracle_determinism(self) -> None:
        workloads = build_v101_workloads(seed=10101)
        self.assertEqual(len(workloads), 6)
        train_wls = [w for w in workloads if w["split"] == "train"]
        test_wls = [w for w in workloads if w["split"] == "test"]
        self.assertEqual(len(train_wls), 3)
        self.assertEqual(len(test_wls), 3)

        init_state = make_initial_state(random.Random(10102))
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

    def test_five_invariant_guardrail_helper(self) -> None:
        # Violates safety knobs (6, 7, 9, 12) and chain-length floor (max_chain_len=2 < 4)
        unsafe_vec = [2, 12, 3, 16, 3, 1, 0, 0, 1, 0, 1, 1, 0, 1, 8]
        self.assertFalse(is_safety_invariant_compliant(policy_from_list(unsafe_vec)))

        # Violates only enable_ghost_direct_exec (index 12)
        no_ghost_direct = [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 0, 1, 8]
        self.assertFalse(is_safety_invariant_compliant(policy_from_list(no_ghost_direct)))

        # Violates only chain-length floor (max_chain_len=2 < 4)
        short_chain_vec = [2, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 8]
        self.assertFalse(is_safety_invariant_compliant(policy_from_list(short_chain_vec)))

        safe_vec = enforce_safety_invariants(unsafe_vec)
        safe_pol = policy_from_list(safe_vec)
        self.assertTrue(is_safety_invariant_compliant(safe_pol))
        self.assertEqual(safe_pol.max_chain_len, MIN_CONSTRAINED_CHAIN_LEN)
        self.assertEqual(safe_pol.enable_weighted_admission, 1)
        self.assertEqual(safe_pol.enable_utility_eviction, 1)
        self.assertEqual(safe_pol.enable_ghost_filter, 1)
        self.assertEqual(safe_pol.enable_ghost_direct_exec, 1)
        self.assertEqual(safe_pol.enable_adaptive_phase_decay, 1)
        self.assertEqual(safe_pol.utility_decay_interval, 8)

    def test_oracle_rejects_invalid_steps_and_warp_id(self) -> None:
        wl = build_v101_workloads(seed=10199)[0]
        init_state = make_initial_state(random.Random(10198))
        bad_step_op = [{"warp_id": 0, "mat_id": 0, "steps": 16, "flags": 0, "expected_version": 1}]
        with self.assertRaises(ValueError):
            reference_oracle_python(init_state, wl["matrices"], bad_step_op)
        with self.assertRaises(ValueError):
            GnoV101Runtime.pack_ops(bad_step_op)

        bad_warp_op = [{"warp_id": 4, "mat_id": 0, "steps": 1, "flags": 0, "expected_version": 1}]
        with self.assertRaises(ValueError):
            reference_oracle_python(init_state, wl["matrices"], bad_warp_op)

    def test_all_five_mutants_killed(self) -> None:
        rt = self._require_runtime()
        res = run_mutation_verification(rt, seed=10103)
        self.assertEqual(res["killed_count"], 5)
        self.assertEqual(res["total_mutants"], 5)
        for mname, killed in res["details"].items():
            self.assertTrue(killed, f"Mutant survived: {mname}")

    def test_exact_oracle_parity_all_6x6_modes_and_workloads(self) -> None:
        rt = self._require_runtime()
        workloads = build_v101_workloads(seed=10104)
        init_state = make_initial_state(random.Random(10105))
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

    def test_ghost_direct_exec_bypasses_and_speedup_on_streaming_512_vs_m2(self) -> None:
        rt = self._require_runtime()
        wl = build_v101_workloads(seed=10106)[5]  # holdout_unique_chain_streaming_512
        init_state = make_initial_state(random.Random(10107))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        pol_m2 = default_policy_for_mode(MODE_M2_V100_UNIFIED)
        pol_m3 = default_policy_for_mode(MODE_M3_V101_GHOST_DIRECT)
        pol_m4 = default_policy_for_mode(MODE_M4_UNIFIED_V101)

        m2_times = []
        m3_times = []
        m4_times = []
        st_m2 = {}
        st_m3 = {}
        st_m4 = {}

        for _ in range(5):
            rt.reset()
            rt.register_matrices(wl["matrices"])
            us2, h2, st_m2 = rt.run_packed(rt.pack_state(init_state), obuf, len(wl["ops"]), pol_m2)
            self.assertEqual(h2, expected_hash)
            m2_times.append(us2)

            rt.reset()
            rt.register_matrices(wl["matrices"])
            us3, h3, st_m3 = rt.run_packed(rt.pack_state(init_state), obuf, len(wl["ops"]), pol_m3)
            self.assertEqual(h3, expected_hash)
            m3_times.append(us3)

            rt.reset()
            rt.register_matrices(wl["matrices"])
            us4, h4, st_m4 = rt.run_packed(rt.pack_state(init_state), obuf, len(wl["ops"]), pol_m4)
            self.assertEqual(h4, expected_hash)
            m4_times.append(us4)

        self.assertEqual(int(st_m2["ghost_direct_exec_bypasses"]), 0)
        self.assertEqual(int(st_m2["ghost_direct_ops_bypassed"]), 0)

        self.assertEqual(int(st_m3["ghost_direct_exec_bypasses"]), 128)
        self.assertEqual(int(st_m3["ghost_direct_ops_bypassed"]), 512)
        self.assertEqual(int(st_m3["l0c_inserts"]), 0)
        self.assertEqual(int(st_m3["l0c_ghost_filtered"]), 128)

        self.assertEqual(int(st_m4["ghost_direct_exec_bypasses"]), 128)
        self.assertEqual(int(st_m4["ghost_direct_ops_bypassed"]), 512)
        self.assertEqual(int(st_m4["l0c_inserts"]), 0)
        self.assertEqual(int(st_m4["l0c_ghost_filtered"]), 128)

        med_m2 = statistics.median(m2_times)
        med_m3 = statistics.median(m3_times)
        med_m4 = statistics.median(m4_times)
        self.assertGreater(med_m2 / max(med_m3, 1e-9), 1.0)
        self.assertGreater(med_m2 / max(med_m4, 1e-9), 1.0)

    def test_adaptive_phase_shift_decay_triggers_on_multiphase_workloads(self) -> None:
        rt = self._require_runtime()
        workloads = build_v101_workloads(seed=10108)
        init_state = make_initial_state(random.Random(10109))
        pol_m3 = default_policy_for_mode(MODE_M3_V101_GHOST_DIRECT)
        pol_m4 = default_policy_for_mode(MODE_M4_UNIFIED_V101)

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
            self.assertEqual(int(st_m3["l0c_adaptive_decays"]), 0)
            self.assertGreater(int(st_m4["l0c_adaptive_decays"]), 0)
            self.assertGreater(int(st_m4["l0c_utility_decays"]), 0)

    def test_direct_prefix_bypass_preserves_v100_benefit_on_late_faults(self) -> None:
        rt = self._require_runtime()
        wl = build_v101_workloads(seed=10110)[0]  # train_late_fault_direct_prefix
        init_state = make_initial_state(random.Random(10111))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V101),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertGreater(int(stats["prefix_l0c_bypasses"]), 0)
        self.assertGreater(int(stats["prefix_commits"]), 0)

    def test_weighted_admission_on_crosswarp_homog_512(self) -> None:
        rt = self._require_runtime()
        wl = build_v101_workloads(seed=10112)[2]  # train_crosswarp_homog_512
        init_state = make_initial_state(random.Random(10113))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V101),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertGreater(int(stats["l0c_weighted_admits"]), 0)
        self.assertGreater(int(stats["l0c_hits"]), 0)

    def test_constrained_policy_search_preserves_five_invariants(self) -> None:
        rt = self._require_runtime()
        workloads = build_v101_workloads(seed=10114)
        init_state = make_initial_state(random.Random(10115))
        init_buf = rt.pack_state(init_state)

        packed_all = []
        baseline_m1_us = {}
        baseline_m2_us = {}
        pol_m1 = default_policy_for_mode(MODE_M1_V96_BASELINE)
        pol_m2 = default_policy_for_mode(MODE_M2_V100_UNIFIED)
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
            seed=10114,
            budget=6,
            baseline_m2_us=baseline_m2_us,
        )
        self.assertEqual(len(rows), 3)
        self.assertTrue(is_safety_invariant_compliant(evolved_pol))
        self.assertGreaterEqual(int(evolved_pol.max_chain_len), MIN_CONSTRAINED_CHAIN_LEN)
        constrained_row = [r for r in rows if r["optimizer"] == "evo_constrained_cvar_minimax"][0]
        self.assertEqual(constrained_row["five_invariants_held"], 1)
        self.assertEqual(constrained_row["streaming_l0c_inserts"], 0)
        self.assertGreater(float(constrained_row["streaming_speedup_vs_v100"]), 1.0)

    def test_deterministic_thread_cpu_timing(self) -> None:
        rt = self._require_runtime()
        wl = build_v101_workloads(seed=10116)[2]  # train_crosswarp_homog_512
        init_state = make_initial_state(random.Random(10117))
        rt.reset()
        rt.register_matrices(wl["matrices"])
        elapsed_us, _, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V101),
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
