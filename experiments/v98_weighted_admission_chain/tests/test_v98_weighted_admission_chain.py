"""Unit tests for v9.8 (GNO-OS-V98-WEIGHTED-ADMISSION-SPECULATIVE-CHAIN)."""

from __future__ import annotations

import ctypes
import random
import unittest
from pathlib import Path

from experiments.v98_weighted_admission_chain.experiment import (
    build_v98_workloads,
    make_initial_state,
    run_mutation_verification,
)
from experiments.v98_weighted_admission_chain.runtime import (
    ALL_MODES,
    DIM,
    GHOST_CAP,
    GnoV98Runtime,
    L0C_CAP,
    L0C_SETS,
    L0C_WAYS,
    MAX_CHAIN,
    MAX_MATS,
    MAX_NNZ,
    MAX_OPS,
    MAX_POWS,
    MODE_M0_NO_CHAIN,
    MODE_M2_V97_UNIFIED,
    MODE_M3_WEIGHTED_ADMIT,
    MODE_M4_UNIFIED_V98,
    N_WARPS,
    OP_INJECT_FAULT,
    OP_IS_FENCE,
    OP_VERSION_BUMP,
    OpV98,
    PolicyV98,
    StatsV98,
    default_policy_for_mode,
    reference_oracle_python,
    verify_symbolic_v98_properties,
)

_KERNEL_C = Path(__file__).resolve().parent.parent / "v98_kernel.c"


class TestV98WeightedAdmissionChain(unittest.TestCase):
    rt: GnoV98Runtime | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if _KERNEL_C.exists():
            cls.rt = GnoV98Runtime()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.rt is not None:
            cls.rt.close()
            cls.rt = None

    def _require_runtime(self) -> GnoV98Runtime:
        if self.rt is None:
            self.skipTest("v98_kernel.c not present yet")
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

        self.assertEqual(ctypes.sizeof(PolicyV98), 10 * 4)
        self.assertEqual(ctypes.sizeof(OpV98), 24)
        self.assertEqual(ctypes.sizeof(StatsV98), 176)

        p0 = default_policy_for_mode(MODE_M0_NO_CHAIN)
        self.assertEqual(p0.max_chain_len, 1)
        self.assertEqual(p0.enable_crosswarp_fusion, 0)

        p2 = default_policy_for_mode(MODE_M2_V97_UNIFIED)
        self.assertEqual(p2.enable_crosswarp_fusion, 1)
        self.assertEqual(p2.enable_ghost_filter, 1)
        self.assertEqual(p2.enable_weighted_admission, 0)

        p3 = default_policy_for_mode(MODE_M3_WEIGHTED_ADMIT)
        self.assertEqual(p3.enable_weighted_admission, 1)
        self.assertEqual(p3.enable_utility_eviction, 0)
        self.assertEqual(p3.enable_fast_decay, 0)

        p4 = default_policy_for_mode(MODE_M4_UNIFIED_V98)
        self.assertEqual(p4.enable_weighted_admission, 1)
        self.assertEqual(p4.enable_utility_eviction, 1)
        self.assertEqual(p4.enable_fast_decay, 1)

    def test_sympy_symbolic_proof(self) -> None:
        res = verify_symbolic_v98_properties()
        self.assertEqual(res["status"], "sympy_symbolic_verified")
        self.assertTrue(res["dyadic_chain_associativity_verified"])
        self.assertTrue(res["weighted_admission_threshold_invariance_verified"])
        self.assertTrue(res["asymmetric_fast_decay_monotonicity_verified"])

    def test_workloads_constraints_and_oracle_determinism(self) -> None:
        workloads = build_v98_workloads(seed=9801)
        self.assertEqual(len(workloads), 6)
        train_wls = [w for w in workloads if w["split"] == "train"]
        test_wls = [w for w in workloads if w["split"] == "test"]
        self.assertEqual(len(train_wls), 3)
        self.assertEqual(len(test_wls), 3)

        init_state = make_initial_state(random.Random(9802))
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

    def test_all_five_mutants_killed(self) -> None:
        rt = self._require_runtime()
        res = run_mutation_verification(rt, seed=9803)
        self.assertEqual(res["killed_count"], 5)
        self.assertEqual(res["total_mutants"], 5)
        for mname, killed in res["details"].items():
            self.assertTrue(killed, f"Mutant survived: {mname}")

    def test_exact_oracle_parity_all_6x6_modes_and_workloads(self) -> None:
        rt = self._require_runtime()
        workloads = build_v98_workloads(seed=9804)
        init_state = make_initial_state(random.Random(9805))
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

    def test_weighted_admission_fixes_l0c_hit_drop(self) -> None:
        rt = self._require_runtime()
        wl = build_v98_workloads(seed=9806)[0]  # train_crosswarp_homog_chains
        init_state = make_initial_state(random.Random(9807))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m2, st_m2 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M2_V97_UNIFIED),
        )
        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m3, st_m3 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M3_WEIGHTED_ADMIT),
        )
        self.assertEqual(h_m2, expected_hash)
        self.assertEqual(h_m3, expected_hash)
        self.assertGreater(int(st_m3["l0c_weighted_admits"]), 0)
        self.assertGreater(int(st_m3["l0c_hits"]), int(st_m2["l0c_hits"]))

    def test_utility_weighted_eviction_on_mixed_chains(self) -> None:
        rt = self._require_runtime()
        wl = build_v98_workloads(seed=9808)[1]  # train_mixed_utility_eviction
        init_state = make_initial_state(random.Random(9809))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V98),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertGreater(int(stats["l0c_utility_evictions"]), 0)

    def test_fast_decay_asymmetric_ewma_recovery(self) -> None:
        rt = self._require_runtime()
        wl = build_v98_workloads(seed=9810)[2]  # train_storm_recovery_burst
        init_state = make_initial_state(random.Random(9811))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        obuf = rt.pack_ops(wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m3, st_m3 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M3_WEIGHTED_ADMIT),
        )
        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, h_m4, st_m4 = rt.run_packed(
            rt.pack_state(init_state),
            obuf,
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V98),
        )
        self.assertEqual(h_m3, expected_hash)
        self.assertEqual(h_m4, expected_hash)
        self.assertGreater(int(st_m4["fast_decay_triggers"]), 0)
        self.assertLessEqual(int(st_m4["final_global_ewma"]), int(st_m3["final_global_ewma"]))

    def test_streaming_ghost_filter_zero_inserts_with_weighted_admission(self) -> None:
        rt = self._require_runtime()
        wl = build_v98_workloads(seed=9812)[5]  # holdout_unique_chain_streaming
        init_state = make_initial_state(random.Random(9813))
        _, expected_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])

        rt.reset()
        rt.register_matrices(wl["matrices"])
        _, got_hash, stats = rt.run_packed(
            rt.pack_state(init_state),
            rt.pack_ops(wl["ops"]),
            len(wl["ops"]),
            default_policy_for_mode(MODE_M4_UNIFIED_V98),
        )
        self.assertEqual(got_hash, expected_hash)
        self.assertEqual(int(stats["l0c_inserts"]), 0)
        self.assertGreater(int(stats["l0c_ghost_filtered"]), 0)


if __name__ == "__main__":
    unittest.main()
