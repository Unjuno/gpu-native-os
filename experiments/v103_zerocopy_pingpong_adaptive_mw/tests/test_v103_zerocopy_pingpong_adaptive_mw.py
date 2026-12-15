"""Unit tests for v10.3 (GNO-OS-V103-ZEROCOPY-PINGPONG-ADAPTIVE-MW)."""

from __future__ import annotations

import ctypes
import random
import statistics
import unittest
from pathlib import Path

from experiments.v103_zerocopy_pingpong_adaptive_mw.experiment import (
    build_matrix_bank,
    build_v103_workloads,
    make_initial_state,
    run_policy_search_comparison,
)
from experiments.v103_zerocopy_pingpong_adaptive_mw.runtime import (
    ALL_MODES,
    DIM,
    GHOST_CAP,
    GNO_V103_DIM,
    GNO_V103_GHOST_CAP,
    GNO_V103_L0C_SETS,
    GNO_V103_L0C_WAYS,
    GNO_V103_MAX_CHAIN,
    GNO_V103_MAX_MATS,
    GNO_V103_MAX_NNZ,
    GNO_V103_MAX_POWS,
    GNO_V103_MW_STREAM_THRESH,
    GNO_V103_N_WARPS,
    GnoV103Op,
    GnoV103Policy,
    GnoV103Stats,
    L0C_CAP,
    L0C_SETS,
    L0C_WAYS,
    MAX_CHAIN,
    MAX_MATS,
    MAX_NNZ,
    MAX_OPS,
    MAX_POWS,
    MIN_CONSTRAINED_CHAIN_LEN,
    MODE_M0_SERIAL,
    MODE_M1_V96,
    MODE_M2_V101,
    MODE_M3_V102,
    MODE_M4_V103_FIXED,
    MODE_M5_V103_EVO9INV,
    MW_STREAM_THRESH,
    N_WARPS,
    OP_INJECT_FAULT,
    OP_IS_FENCE,
    OP_VERSION_BUMP,
    SAFETY_INVARIANT_INDICES,
    V103_NEW_FLAG_INDICES,
    V103KernelRuntime,
    compute_replay_bounded_cvar_objective,
    default_policy_for_mode,
    enforce_safety_invariants,
    fnv1a_hash_state,
    is_safety_invariant_compliant,
    oracle_execute_batch,
    policy_from_list,
    policy_to_list,
    run_mutation_tests,
    run_sympy_formal_proofs,
    verify_all_4_tiers,
)

_KERNEL_C = Path(__file__).resolve().parent.parent / "v103_kernel.c"


class TestV103ZeroCopyPingPongAdaptiveMW(unittest.TestCase):
    rt: V103KernelRuntime | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if _KERNEL_C.exists():
            cls.rt = V103KernelRuntime()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.rt is not None:
            cls.rt.close()
            cls.rt = None

    def _require_runtime(self) -> V103KernelRuntime:
        if self.rt is None:
            self.skipTest("v103_kernel.c not present yet")
        return self.rt

    def test_01_abi_struct_layouts_and_constants(self) -> None:
        self.assertEqual(GNO_V103_DIM, 64)
        self.assertEqual(GNO_V103_N_WARPS, 4)
        self.assertEqual(GNO_V103_MAX_MATS, 64)
        self.assertEqual(GNO_V103_MAX_NNZ, 2048)
        self.assertEqual(GNO_V103_MAX_CHAIN, 8)
        self.assertEqual(GNO_V103_MAX_POWS, 4)
        self.assertEqual(GNO_V103_L0C_SETS, 16)
        self.assertEqual(GNO_V103_L0C_WAYS, 2)
        self.assertEqual(L0C_CAP, 32)
        self.assertEqual(GNO_V103_GHOST_CAP, 64)
        self.assertEqual(GNO_V103_MW_STREAM_THRESH, 2)
        self.assertEqual(MIN_CONSTRAINED_CHAIN_LEN, 4)
        self.assertEqual(SAFETY_INVARIANT_INDICES, (6, 7, 9, 10, 11, 12, 14, 15))
        self.assertEqual(V103_NEW_FLAG_INDICES, (16, 17, 18))

        self.assertEqual(ctypes.sizeof(GnoV103Policy), 80)
        self.assertEqual(ctypes.sizeof(GnoV103Op), 24)
        self.assertEqual(ctypes.sizeof(GnoV103Stats), 304)

        self.assertEqual(len(GnoV103Policy._fields_), 20)
        self.assertEqual(len(GnoV103Op._fields_), 5)
        self.assertEqual(len(GnoV103Stats._fields_), 39)  # 34 u64 + 5 u32/array entries

        self.assertEqual(
            policy_to_list(default_policy_for_mode(MODE_M0_SERIAL)),
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )
        self.assertEqual(
            policy_to_list(default_policy_for_mode(MODE_M1_V96)),
            [4, 12, 3, 256, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )
        self.assertEqual(
            policy_to_list(default_policy_for_mode(MODE_M2_V101)),
            [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 8],
        )
        p3 = default_policy_for_mode(MODE_M3_V102)
        self.assertEqual(
            policy_to_list(p3),
            [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 8],
        )
        self.assertTrue(is_safety_invariant_compliant(p3))

        p4 = default_policy_for_mode(MODE_M4_V103_FIXED)
        self.assertEqual(
            policy_to_list(p4),
            [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 8],
        )
        self.assertTrue(is_safety_invariant_compliant(p4))

        p5 = default_policy_for_mode(MODE_M5_V103_EVO9INV)
        self.assertTrue(is_safety_invariant_compliant(p5))

    def test_02_four_sympy_formal_proofs(self) -> None:
        res = run_sympy_formal_proofs()
        self.assertEqual(res["status"], "sympy_symbolic_verified")
        self.assertTrue(res["all_verified"])
        self.assertTrue(res["proof1_dyadic_direct_apply_equivalence"])
        self.assertTrue(res["proof2_live_csr_copy_bandwidth_and_pingpong_invariance"])
        self.assertTrue(res["proof3_set_scoped_decay_and_adaptive_mw_insert_bound"])
        self.assertTrue(res["proof4_simd_12warp_row_nnz_associativity"])

    def test_03_workloads_constraints_and_oracle_determinism(self) -> None:
        workloads = build_v103_workloads(seed=10301)
        self.assertEqual(len(workloads), 7)
        train_wls = [w for w in workloads if w["split"] == "train"]
        test_wls = [w for w in workloads if w["split"] == "test"]
        self.assertEqual(len(train_wls), 3)
        self.assertEqual(len(test_wls), 4)

        # Verify new holdout_multiwarp_streaming_512 structure
        mw_wl = [w for w in workloads if w["name"] == "holdout_multiwarp_streaming_512"][0]
        self.assertEqual(mw_wl["split"], "test")
        self.assertEqual(len(mw_wl["ops"]), 512)
        for wave in range(128):
            chunk = mw_wl["ops"][wave * 4 : (wave + 1) * 4]
            self.assertEqual([op["warp_id"] for op in chunk], [0, 1, 2, 3])
            mat_ids = {op["mat_id"] for op in chunk}
            steps_set = {op["steps"] for op in chunk}
            self.assertEqual(len(mat_ids), 1)
            self.assertEqual(len(steps_set), 1)
            step_val = next(iter(steps_set))
            self.assertGreaterEqual(step_val, 2)
            self.assertLessEqual(step_val, 15)

        init_state = make_initial_state(random.Random(10302))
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
            _, h1 = oracle_execute_batch(init_state, wl["matrices"], ops)
            _, h2 = oracle_execute_batch(init_state, wl["matrices"], ops)
            self.assertEqual(h1, h2)
            self.assertEqual(fnv1a_hash_state(init_state), fnv1a_hash_state(init_state))

    def test_04_nine_invariant_guardrail_helper(self) -> None:
        unsafe_vec = [2, 12, 3, 16, 3, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 8]
        self.assertFalse(is_safety_invariant_compliant(policy_from_list(unsafe_vec)))

        base_ok = [4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 8]
        self.assertTrue(is_safety_invariant_compliant(policy_from_list(base_ok)))
        for idx in SAFETY_INVARIANT_INDICES:
            v = list(base_ok)
            v[idx] = 0
            self.assertFalse(is_safety_invariant_compliant(policy_from_list(v)))

        short_chain = list(base_ok)
        short_chain[0] = 2
        self.assertFalse(is_safety_invariant_compliant(policy_from_list(short_chain)))

        safe_vec = enforce_safety_invariants(unsafe_vec)
        safe_pol = policy_from_list(safe_vec)
        self.assertTrue(is_safety_invariant_compliant(safe_pol))
        self.assertEqual(safe_pol.max_chain_len, MIN_CONSTRAINED_CHAIN_LEN)
        for idx in SAFETY_INVARIANT_INDICES:
            self.assertEqual(safe_vec[idx], 1)
        # v10.3's 3 new flags (16, 17, 18) and decay interval (19) remain free
        self.assertEqual(safe_pol.enable_live_csr_copy_pingpong, 0)
        self.assertEqual(safe_pol.enable_adaptive_mw_direct, 0)
        self.assertEqual(safe_pol.enable_simd_12warp_spmv, 0)
        self.assertEqual(safe_pol.utility_decay_interval, 8)

    def test_05_oracle_rejects_invalid_steps_and_warp_id(self) -> None:
        wl = build_v103_workloads(seed=10399)[0]
        init_state = make_initial_state(random.Random(10398))
        bad_step_hi = [{"warp_id": 0, "mat_id": 0, "steps": 16, "flags": 0, "expected_version": 1}]
        bad_step_lo = [{"warp_id": 0, "mat_id": 0, "steps": 0, "flags": 0, "expected_version": 1}]
        with self.assertRaises(ValueError):
            oracle_execute_batch(init_state, wl["matrices"], bad_step_hi)
        with self.assertRaises(ValueError):
            oracle_execute_batch(init_state, wl["matrices"], bad_step_lo)
        with self.assertRaises(ValueError):
            V103KernelRuntime.pack_ops(bad_step_hi)
        with self.assertRaises(ValueError):
            V103KernelRuntime.pack_ops(bad_step_lo)

        bad_warp_op = [{"warp_id": 4, "mat_id": 0, "steps": 1, "flags": 0, "expected_version": 1}]
        with self.assertRaises(ValueError):
            oracle_execute_batch(init_state, wl["matrices"], bad_warp_op)

    def test_06_oracle_fault_and_version_bump_semantics(self) -> None:
        rng = random.Random(10350)
        mats = build_matrix_bank(rng, num_mats=4, version=1)
        init_state = make_initial_state(rng)

        st_clean, h_clean = oracle_execute_batch(init_state, mats, [])
        st_fault, h_fault = oracle_execute_batch(
            init_state,
            mats,
            [{"warp_id": 0, "mat_id": 0, "steps": 7, "flags": OP_INJECT_FAULT, "expected_version": 1}],
        )
        self.assertEqual(h_fault, h_clean)
        self.assertEqual(st_fault, st_clean)

        ops_bump = [
            {"warp_id": 0, "mat_id": 0, "steps": 3, "flags": OP_VERSION_BUMP, "expected_version": 2},
            {"warp_id": 0, "mat_id": 0, "steps": 5, "flags": 0, "expected_version": 1},
        ]
        ops_only_first = [
            {"warp_id": 0, "mat_id": 0, "steps": 3, "flags": OP_VERSION_BUMP, "expected_version": 2},
        ]
        _, h_bump = oracle_execute_batch(init_state, mats, ops_bump)
        _, h_first = oracle_execute_batch(init_state, mats, ops_only_first)
        self.assertEqual(h_bump, h_first)
        self.assertNotEqual(h_bump, h_clean)

    def test_07_replay_bounded_cvar_objective_helper(self) -> None:
        obj_zero = compute_replay_bounded_cvar_objective(1.5, 1.1, total_replays=0, total_ops=512)
        obj_some = compute_replay_bounded_cvar_objective(1.5, 1.1, total_replays=32, total_ops=512)
        self.assertAlmostEqual(obj_zero, 1.3, places=6)
        self.assertAlmostEqual(obj_some, 1.3 - 0.02 * (32.0 / 512.0), places=6)
        self.assertGreater(obj_zero, obj_some)

    def test_08_four_tier_compiler_and_runtime_verification(self) -> None:
        self._require_runtime()
        res = verify_all_4_tiers()
        self.assertTrue(res["all_passed"], f"4-tier verification failed: {res}")
        for tier in ("native_avx512", "avx2", "scalar", "asan_ubsan"):
            self.assertIn(tier, res["tiers"])
            self.assertTrue(res["tiers"][tier]["compiled"], f"Tier {tier} failed to compile")

    def test_09_all_six_c_source_mutants_killed(self) -> None:
        rt = self._require_runtime()
        res = run_mutation_tests(rt=rt, seed=10303)
        self.assertEqual(res["killed_count"], 6)
        self.assertEqual(res["total_mutants"], 6)
        self.assertTrue(res["all_killed"])
        for mname, killed in res["details"].items():
            self.assertTrue(killed, f"Mutant survived: {mname}")

    def test_10_exact_oracle_parity_all_7x6_workloads_and_modes(self) -> None:
        rt = self._require_runtime()
        workloads = build_v103_workloads(seed=10304)
        init_state = make_initial_state(random.Random(10305))
        checked = 0
        for wl in workloads:
            _, expected_hash = oracle_execute_batch(init_state, wl["matrices"], wl["ops"])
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
        self.assertEqual(checked, 42)

    def test_11_h1_live_csr_copy_pingpong_telemetry(self) -> None:
        rt = self._require_runtime()
        wl = build_v103_workloads(seed=10306)[2]  # train_crosswarp_homog_512
        init_state = make_initial_state(random.Random(10307))
        _, expected_hash = oracle_execute_batch(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h3, st3 = rt.run_packed(
            rt.pack_state(init_state), obuf, len(wl["ops"]), default_policy_for_mode(MODE_M3_V102)
        )
        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h4, st4 = rt.run_packed(
            rt.pack_state(init_state), obuf, len(wl["ops"]), default_policy_for_mode(MODE_M4_V103_FIXED)
        )
        self.assertEqual(h3, expected_hash)
        self.assertEqual(h4, expected_hash)
        self.assertEqual(int(st3["live_csr_copies"]), 0)
        self.assertEqual(int(st3["live_csr_bytes_saved"]), 0)
        self.assertGreater(int(st4["live_csr_copies"]), 0)
        self.assertGreater(int(st4["live_csr_bytes_saved"]), 0)

    def test_12_h2_adaptive_mw_direct_bounds_inserts_on_mw_streaming_512(self) -> None:
        rt = self._require_runtime()
        wl = build_v103_workloads(seed=10308)[6]  # holdout_multiwarp_streaming_512
        init_state = make_initial_state(random.Random(10309))
        _, expected_hash = oracle_execute_batch(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h3, st3 = rt.run_packed(
            rt.pack_state(init_state), obuf, len(wl["ops"]), default_policy_for_mode(MODE_M3_V102)
        )
        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h4, st4 = rt.run_packed(
            rt.pack_state(init_state), obuf, len(wl["ops"]), default_policy_for_mode(MODE_M4_V103_FIXED)
        )
        self.assertEqual(h3, expected_hash)
        self.assertEqual(h4, expected_hash)
        self.assertEqual(int(st3["mw_direct_bypasses"]), 0)
        self.assertGreater(int(st3["l0c_inserts"]), MW_STREAM_THRESH)

        self.assertGreater(int(st4["mw_direct_bypasses"]), 0)
        self.assertGreater(int(st4["mw_direct_ops_bypassed"]), 0)
        self.assertLessEqual(int(st4["l0c_inserts"]), MW_STREAM_THRESH)

    def test_13_h3_simd_12warp_spmv_telemetry(self) -> None:
        rt = self._require_runtime()
        wl = build_v103_workloads(seed=10310)[5]  # holdout_unique_chain_streaming_512 (1-warp ops)
        init_state = make_initial_state(random.Random(10311))
        _, expected_hash = oracle_execute_batch(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h3, st3 = rt.run_packed(
            rt.pack_state(init_state), obuf, len(wl["ops"]), default_policy_for_mode(MODE_M3_V102)
        )
        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h4, st4 = rt.run_packed(
            rt.pack_state(init_state), obuf, len(wl["ops"]), default_policy_for_mode(MODE_M4_V103_FIXED)
        )
        self.assertEqual(h3, expected_hash)
        self.assertEqual(h4, expected_hash)
        self.assertEqual(int(st3["simd_12warp_passes"]), 0)
        self.assertGreater(int(st4["simd_12warp_passes"]), 0)

    def test_14_dyadic_direct_apply_and_ghost_exec_on_streaming_512(self) -> None:
        rt = self._require_runtime()
        wl = build_v103_workloads(seed=10312)[5]  # holdout_unique_chain_streaming_512
        init_state = make_initial_state(random.Random(10313))
        _, expected_hash = oracle_execute_batch(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h4, st4 = rt.run_packed(
            rt.pack_state(init_state), obuf, len(wl["ops"]), default_policy_for_mode(MODE_M4_V103_FIXED)
        )
        self.assertEqual(h4, expected_hash)
        self.assertGreater(int(st4["dyadic_direct_applies"]), 0)
        self.assertGreater(int(st4["dyadic_spmv_passes"]), 0)
        self.assertEqual(int(st4["ghost_direct_exec_bypasses"]), 128)
        self.assertEqual(int(st4["ghost_direct_ops_bypassed"]), 512)
        self.assertEqual(int(st4["l0c_inserts"]), 0)
        self.assertEqual(int(st4["l0c_ghost_filtered"]), 128)

    def test_15_set_scoped_decay_on_multiphase_workloads(self) -> None:
        rt = self._require_runtime()
        workloads = build_v103_workloads(seed=10314)
        init_state = make_initial_state(random.Random(10315))
        pol_v103 = default_policy_for_mode(MODE_M4_V103_FIXED)

        for idx in (1, 4):  # train_long_multiphase_decay, holdout_long_multiphase_storm
            wl = workloads[idx]
            _, expected_hash = oracle_execute_batch(init_state, wl["matrices"], wl["ops"])
            rt.reset()
            rt.register_matrices(wl["matrices"])
            _, got_h, st = rt.run_packed(
                rt.pack_state(init_state), rt.pack_ops(wl["ops"]), len(wl["ops"]), pol_v103
            )
            self.assertEqual(got_h, expected_hash)
            self.assertGreater(int(st["l0c_utility_decays"]), 0)
            if idx == 1:
                self.assertGreater(int(st["l0c_set_scoped_decays"]), 0)
            else:
                self.assertGreater(int(st["l0c_adaptive_decays"]), 0)

    def test_16_direct_prefix_bypass_on_late_fault_workload(self) -> None:
        rt = self._require_runtime()
        wl = build_v103_workloads(seed=10316)[0]  # train_late_fault_direct_prefix
        init_state = make_initial_state(random.Random(10317))
        _, expected_hash = oracle_execute_batch(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_V103_FIXED),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertGreater(int(stats["prefix_l0c_bypasses"]), 0)
        self.assertGreater(int(stats["prefix_commits"]), 0)

    def test_17_nine_invariant_policy_search_smoke_test(self) -> None:
        rt = self._require_runtime()
        workloads = build_v103_workloads(seed=10318)
        init_state = make_initial_state(random.Random(10319))
        init_buf = rt.pack_state(init_state)

        packed_all = []
        baseline_m1_us = {}
        baseline_m3_us = {}
        pol_m1 = default_policy_for_mode(MODE_M1_V96)
        pol_m3 = default_policy_for_mode(MODE_M3_V102)
        for wl in workloads:
            _, oracle_hash = oracle_execute_batch(init_state, wl["matrices"], wl["ops"])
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
            t1, t3 = [], []
            for _ in range(3):
                rt.reset()
                rt.register_matrices(wl["matrices"])
                st1 = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st1, init_buf, ctypes.sizeof(st1))
                us1, h1, _ = rt.run_packed(st1, obuf, len(wl["ops"]), pol_m1)
                self.assertEqual(h1, oracle_hash)
                t1.append(us1)

                rt.reset()
                rt.register_matrices(wl["matrices"])
                st3 = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st3, init_buf, ctypes.sizeof(st3))
                us3, h3, _ = rt.run_packed(st3, obuf, len(wl["ops"]), pol_m3)
                self.assertEqual(h3, oracle_hash)
                t3.append(us3)
            baseline_m1_us[str(wl["name"])] = statistics.median(t1)
            baseline_m3_us[str(wl["name"])] = statistics.median(t3)

        packed_train = [pw for pw in packed_all if pw["split"] == "train"]
        packed_test = [pw for pw in packed_all if pw["split"] == "test"]
        evolved_pol, rows = run_policy_search_comparison(
            rt,
            packed_train,
            packed_test,
            baseline_m1_us,
            seed=10318,
            budget=6,
            baseline_m3_us=baseline_m3_us,
        )
        self.assertEqual(len(rows), 3)
        self.assertTrue(is_safety_invariant_compliant(evolved_pol))
        self.assertGreaterEqual(int(evolved_pol.max_chain_len), MIN_CONSTRAINED_CHAIN_LEN)
        constrained_row = [r for r in rows if r["optimizer"] == "evo_9inv_cvar_minimax"][0]
        self.assertEqual(constrained_row["nine_invariants_held"], 1)
        self.assertEqual(constrained_row["streaming_l0c_inserts"], 0)
        if int(evolved_pol.enable_adaptive_mw_direct) == 1:
            self.assertLessEqual(int(constrained_row["mw_streaming_l0c_inserts"]), MW_STREAM_THRESH)

    def test_18_deterministic_thread_cpu_timing(self) -> None:
        rt = self._require_runtime()
        wl = build_v103_workloads(seed=10320)[2]  # train_crosswarp_homog_512
        init_state = make_initial_state(random.Random(10321))
        rt.reset()
        rt.register_matrices(wl["matrices"])
        elapsed_us, _, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_V103_FIXED),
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
