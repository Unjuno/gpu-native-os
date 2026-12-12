"""Unit tests for v10.0 (GNO-OS-V100-DIRECT-PREFIX-MULTIPHASE)."""

from __future__ import annotations

import ctypes
import random
import statistics
import unittest
from pathlib import Path

from experiments.v100_direct_prefix_multiphase.experiment import (
    build_v100_workloads,
    make_initial_state,
    run_mutation_verification,
    run_policy_search_comparison,
)
from experiments.v100_direct_prefix_multiphase.runtime import (
    ALL_MODES,
    DIM,
    GHOST_CAP,
    GnoV100Runtime,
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
    MODE_M2_V99_PREFIX_L0C,
    MODE_M3_V100_DIRECT_PREFIX,
    MODE_M4_UNIFIED_V100,
    MODE_M5_CONSTRAINED_EVOLVED_V100,
    N_WARPS,
    OP_IS_FENCE,
    OpV100,
    PolicyV100,
    StatsV100,
    default_policy_for_mode,
    enforce_safety_invariants,
    is_safety_invariant_compliant,
    policy_from_list,
    reference_oracle_python,
    verify_symbolic_v100_properties,
)

_KERNEL_C = Path(__file__).resolve().parent.parent / "v100_kernel.c"


class TestV100DirectPrefixMultiphase(unittest.TestCase):
    rt: GnoV100Runtime | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if _KERNEL_C.exists():
            cls.rt = GnoV100Runtime()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.rt is not None:
            cls.rt.close()
            cls.rt = None

    def _require_runtime(self) -> GnoV100Runtime:
        if self.rt is None:
            self.skipTest("v100_kernel.c not present yet")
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
        self.assertEqual(MIN_CONSTRAINED_CHAIN_LEN, 4)

        self.assertEqual(ctypes.sizeof(PolicyV100), 52)
        self.assertEqual(ctypes.sizeof(OpV100), 24)
        self.assertEqual(ctypes.sizeof(StatsV100), 208)

        p0 = default_policy_for_mode(MODE_M0_NO_CHAIN)
        self.assertEqual(p0.max_chain_len, 1)
        self.assertEqual(p0.enable_prefix_commit, 0)
        self.assertEqual(p0.enable_direct_prefix_bypass, 0)
        self.assertEqual(p0.utility_decay_interval, 0)

        p1 = default_policy_for_mode(MODE_M1_V96_BASELINE)
        self.assertEqual(p1.max_chain_len, 4)
        self.assertEqual(p1.global_esc_thresh, 256)
        self.assertEqual(p1.enable_crosswarp_fusion, 0)

        p2 = default_policy_for_mode(MODE_M2_V99_PREFIX_L0C)
        self.assertEqual(p2.enable_prefix_commit, 1)
        self.assertEqual(p2.enable_direct_prefix_bypass, 0)
        self.assertEqual(p2.utility_decay_interval, 0)
        self.assertTrue(is_safety_invariant_compliant(p2))

        p3 = default_policy_for_mode(MODE_M3_V100_DIRECT_PREFIX)
        self.assertEqual(p3.enable_prefix_commit, 1)
        self.assertEqual(p3.enable_direct_prefix_bypass, 1)
        self.assertEqual(p3.utility_decay_interval, 0)
        self.assertTrue(is_safety_invariant_compliant(p3))

        p4 = default_policy_for_mode(MODE_M4_UNIFIED_V100)
        self.assertEqual(p4.enable_prefix_commit, 1)
        self.assertEqual(p4.enable_direct_prefix_bypass, 1)
        self.assertEqual(p4.utility_decay_interval, 8)
        self.assertTrue(is_safety_invariant_compliant(p4))

        p5 = default_policy_for_mode(MODE_M5_CONSTRAINED_EVOLVED_V100)
        self.assertTrue(is_safety_invariant_compliant(p5))

    def test_sympy_symbolic_proof(self) -> None:
        res = verify_symbolic_v100_properties()
        self.assertEqual(res["status"], "sympy_symbolic_verified")
        self.assertTrue(res["direct_prefix_bypass_equivalence_verified"])
        self.assertTrue(res["multiphase_half_life_decay_dominance_verified"])
        self.assertTrue(res["four_invariant_safety_and_chain_floor_verified"])

    def test_workloads_constraints_and_oracle_determinism(self) -> None:
        workloads = build_v100_workloads(seed=10001)
        self.assertEqual(len(workloads), 6)
        train_wls = [w for w in workloads if w["split"] == "train"]
        test_wls = [w for w in workloads if w["split"] == "test"]
        self.assertEqual(len(train_wls), 3)
        self.assertEqual(len(test_wls), 3)

        init_state = make_initial_state(random.Random(10002))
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

    def test_four_invariant_guardrail_helper(self) -> None:
        # Violates both safety knobs (6,7,9) and chain-length floor (max_chain_len=2 < 4)
        unsafe_vec = [2, 12, 3, 16, 3, 1, 0, 0, 1, 0, 1, 1, 8]
        self.assertFalse(is_safety_invariant_compliant(policy_from_list(unsafe_vec)))

        # Violates only chain-length floor (max_chain_len=2 < 4)
        short_chain_vec = [2, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 8]
        self.assertFalse(is_safety_invariant_compliant(policy_from_list(short_chain_vec)))

        safe_vec = enforce_safety_invariants(unsafe_vec)
        safe_pol = policy_from_list(safe_vec)
        self.assertTrue(is_safety_invariant_compliant(safe_pol))
        self.assertEqual(safe_pol.max_chain_len, MIN_CONSTRAINED_CHAIN_LEN)
        self.assertEqual(safe_pol.enable_weighted_admission, 1)
        self.assertEqual(safe_pol.enable_utility_eviction, 1)
        self.assertEqual(safe_pol.enable_ghost_filter, 1)
        self.assertEqual(safe_pol.enable_direct_prefix_bypass, 1)
        self.assertEqual(safe_pol.utility_decay_interval, 8)

    def test_all_five_mutants_killed(self) -> None:
        rt = self._require_runtime()
        res = run_mutation_verification(rt, seed=10003)
        self.assertEqual(res["killed_count"], 5)
        self.assertEqual(res["total_mutants"], 5)
        for mname, killed in res["details"].items():
            self.assertTrue(killed, f"Mutant survived: {mname}")

    def test_exact_oracle_parity_all_6x6_modes_and_workloads(self) -> None:
        rt = self._require_runtime()
        workloads = build_v100_workloads(seed=10004)
        init_state = make_initial_state(random.Random(10005))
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

    def test_direct_prefix_bypass_reduces_l0c_misses_vs_m2(self) -> None:
        rt = self._require_runtime()
        wl = build_v100_workloads(seed=10006)[0]  # train_late_fault_direct_prefix
        init_state = make_initial_state(random.Random(10007))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m2, st_m2 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M2_V99_PREFIX_L0C),
        )
        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m3, st_m3 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M3_V100_DIRECT_PREFIX),
        )
        self.assertEqual(h_m2, expected_hash)
        self.assertEqual(h_m3, expected_hash)
        self.assertEqual(int(st_m2["prefix_l0c_bypasses"]), 0)
        self.assertGreater(int(st_m3["prefix_l0c_bypasses"]), 0)
        self.assertGreater(int(st_m3["prefix_commits"]), 0)
        self.assertLess(int(st_m3["l0c_misses"]), int(st_m2["l0c_misses"]))

    def test_long_multiphase_decay_improves_hit_rate_vs_m3(self) -> None:
        rt = self._require_runtime()
        wl = build_v100_workloads(seed=10008)[1]  # train_long_multiphase_decay
        init_state = make_initial_state(random.Random(10009))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m3, st_m3 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M3_V100_DIRECT_PREFIX),
        )
        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m4, st_m4 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V100),
        )
        self.assertEqual(h_m3, expected_hash)
        self.assertEqual(h_m4, expected_hash)
        self.assertEqual(int(st_m3["l0c_utility_decays"]), 0)
        self.assertGreater(int(st_m4["l0c_utility_decays"]), 0)

        tot_m3 = int(st_m3["l0c_hits"]) + int(st_m3["l0c_misses"])
        tot_m4 = int(st_m4["l0c_hits"]) + int(st_m4["l0c_misses"])
        hr_m3 = int(st_m3["l0c_hits"]) / max(tot_m3, 1)
        hr_m4 = int(st_m4["l0c_hits"]) / max(tot_m4, 1)
        self.assertGreater(int(st_m4["l0c_hits"]), int(st_m3["l0c_hits"]))
        self.assertGreater(hr_m4, hr_m3)

    def test_weighted_admission_on_crosswarp_homog_512(self) -> None:
        rt = self._require_runtime()
        wl = build_v100_workloads(seed=10010)[2]  # train_crosswarp_homog_512
        init_state = make_initial_state(random.Random(10011))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V100),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertGreater(int(stats["l0c_weighted_admits"]), 0)
        self.assertGreater(int(stats["l0c_hits"]), 0)

    def test_streaming_512_ghost_filter_zero_inserts(self) -> None:
        rt = self._require_runtime()
        wl = build_v100_workloads(seed=10012)[5]  # holdout_unique_chain_streaming_512
        init_state = make_initial_state(random.Random(10013))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V100),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertEqual(int(stats["l0c_inserts"]), 0)
        self.assertEqual(int(stats["l0c_ghost_filtered"]), 128)

    def test_constrained_policy_search_preserves_four_invariants(self) -> None:
        rt = self._require_runtime()
        workloads = build_v100_workloads(seed=10014)
        init_state = make_initial_state(random.Random(10015))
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
            rt, packed_train, packed_test, baseline_m1_us, seed=10014, budget=6
        )
        self.assertEqual(len(rows), 3)
        self.assertTrue(is_safety_invariant_compliant(evolved_pol))
        self.assertGreaterEqual(int(evolved_pol.max_chain_len), MIN_CONSTRAINED_CHAIN_LEN)
        constrained_row = [r for r in rows if r["optimizer"] == "evo_constrained_cvar_minimax"][0]
        self.assertEqual(constrained_row["safety_invariants_locked"], 1)
        self.assertEqual(constrained_row["min_chain_len_held"], 1)
        self.assertEqual(constrained_row["streaming_l0c_inserts"], 0)

    def test_deterministic_thread_cpu_timing(self) -> None:
        rt = self._require_runtime()
        wl = build_v100_workloads(seed=10016)[2]  # train_crosswarp_homog_512
        init_state = make_initial_state(random.Random(10017))
        rt.reset()
        rt.register_matrices(wl["matrices"])
        elapsed_us, _, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V100),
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
