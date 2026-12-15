"""Unit tests for Experiment v10.4 (GNO-V104-AOSOA-6D-NONGEOM-BIPARTITE-RS-122BIT)."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments.v104.gf256_6d_nongeom_experiment import (
    LIB_PATH,
    MODES_PART_A,
    load_lib,
    make_init_state,
    pure_python_clean_oracle,
    run_once,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_C = REPO_ROOT / "experiments" / "v104" / "gno_v104_6d_nongeom_rs_omp.c"


class TestV104NonGeomBipartiteRS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_lib(LIB_PATH)
        cls.X64 = make_init_state(64, 128, seed=10401)
        cls.oracle64 = pure_python_clean_oracle(cls.X64, epochs=16, dirty_per_epoch=4)

    def test_01_vandermonde_syzygy_shattered_geom_vs_nongeom(self) -> None:
        """Modes 20 (5x5-1), 21 (5x5), 22 (6x5) fail on Geometric 6D RS and repair 100% on Non-Geometric 6D RS."""
        expected = {20: 24, 21: 25, 22: 30}
        for mode_id, exp_rep in expected.items():
            res_geom = run_once(self.lib, self.X64, 16, 4, 1, tier=6, fault_mode=mode_id)
            res_nongeom = run_once(self.lib, self.X64, 16, 4, 1, tier=8, fault_mode=mode_id)
            # Geometric 6D RS must strictly reject due to Vandermonde syzygy (zero silent corruption)
            self.assertEqual(res_geom.faults_repaired, 0, f"Geom unexpectedly repaired mode {mode_id}")
            self.assertGreater(res_geom.uncorrectable_detected, 0)
            self.assertEqual(res_geom.nongeom_rs_used, 0)
            # Non-Geometric 6D RS must repair 100% and match independent Pure-Python scalar oracle
            self.assertEqual(res_nongeom.faults_repaired, exp_rep, f"NonGeom failed mode {mode_id}")
            self.assertEqual(res_nongeom.uncorrectable_detected, 0)
            self.assertEqual(res_nongeom.output_digest, self.oracle64)
            self.assertEqual(res_nongeom.nongeom_rs_used, 1)
            self.assertEqual(res_nongeom.rs_6d_used, 1)
            self.assertEqual(res_nongeom.gf256_solves, 1)

    def test_02_symmetric_5x4_and_6x4_repaired_vs_v103_fail(self) -> None:
        """Modes 18 (5x4) and 19 (6x4) fail on v10.3 (5D) and repair 100% on v10.4 (6D)."""
        for mode_id, exp_rep in [(18, 20), (19, 24)]:
            res_v103 = run_once(self.lib, self.X64, 16, 4, 1, tier=5, fault_mode=mode_id)
            res_v104 = run_once(self.lib, self.X64, 16, 4, 1, tier=8, fault_mode=mode_id)
            self.assertEqual(res_v103.faults_repaired, 0)
            self.assertGreater(res_v103.uncorrectable_detected, 0)
            self.assertEqual(res_v104.faults_repaired, exp_rep)
            self.assertEqual(res_v104.uncorrectable_detected, 0)
            self.assertEqual(res_v104.output_digest, self.oracle64)

    def test_03_exact_v32_rank_deficient_boundary_rejected(self) -> None:
        """Mode 23 (6x6 minus 4 corners, V=32 <= 32, rank=31 < 32) is strictly rejected with 0 silent corruption."""
        for tier_id in [5, 6, 7, 8, 9]:
            res = run_once(self.lib, self.X64, 16, 4, 1, tier=tier_id, fault_mode=23)
            self.assertEqual(res.faults_repaired, 0)
            self.assertEqual(res.gf256_solves, 0)
            self.assertGreater(res.uncorrectable_detected, 0)

    def test_04_adversarial_zero_silent_corruption(self) -> None:
        """Adversarial modes: 0 silent corruption across all 122-bit tiers; Mode 10 self-healed on s1 6D tiers, Modes 11 & 12 strictly detected."""
        for tier_id in [6, 7, 8]:
            res10 = run_once(self.lib, self.X64, 16, 4, 1, tier=tier_id, fault_mode=10)
            self.assertEqual(res10.output_digest, self.oracle64)
            self.assertEqual(res10.faults_repaired, 4)
            self.assertEqual(res10.uncorrectable_detected, 0)
        res10_ad = run_once(self.lib, self.X64, 16, 4, 1, tier=9, fault_mode=10)
        self.assertTrue(res10_ad.output_digest == self.oracle64 or res10_ad.uncorrectable_detected > 0)
        for tier_id in [6, 7, 8, 9]:
            for mode_id in [11, 12]:
                res = run_once(self.lib, self.X64, 16, 4, 1, tier=tier_id, fault_mode=mode_id)
                self.assertNotEqual(res.output_digest, self.oracle64)
                self.assertGreater(res.uncorrectable_detected, 0)

    def test_05_mixed_182w_storm_full_repair_ladder(self) -> None:
        """Mode 24 (182-word 8-burst storm): v102=0, v103=16, v104-geom=36, v104-nongeom=182/182."""
        X_s = make_init_state(96, 64, seed=10499)
        oracle_s = pure_python_clean_oracle(X_s, epochs=24, dirty_per_epoch=4)
        r102 = run_once(self.lib, X_s, 24, 4, 1, tier=4, fault_mode=24)
        r103 = run_once(self.lib, X_s, 24, 4, 1, tier=5, fault_mode=24)
        r104g = run_once(self.lib, X_s, 24, 4, 1, tier=6, fault_mode=24)
        r104n = run_once(self.lib, X_s, 24, 4, 1, tier=8, fault_mode=24)
        r104a = run_once(self.lib, X_s, 24, 4, 8, tier=9, fault_mode=24)
        self.assertEqual(r102.faults_repaired, 0)
        self.assertEqual(r103.faults_repaired, 16)
        self.assertEqual(r104g.faults_repaired, 36)
        self.assertEqual(r104n.faults_repaired, 182)
        self.assertEqual(r104n.output_digest, oracle_s)
        self.assertEqual(r104n.uncorrectable_detected, 0)
        self.assertEqual(r104a.faults_repaired, 182)
        self.assertEqual(r104a.output_digest, oracle_s)
        self.assertEqual(r104a.uncorrectable_detected, 0)

    def test_06_cross_isa_bit_exact_and_non_multiple_of_8_shape(self) -> None:
        """Bit-exact equality across Native GFNI, Non-GFNI AVX-512BW, and Pure Scalar on 64x128 and 37x45."""
        with tempfile.TemporaryDirectory() as tmp:
            nogfni_so = Path(tmp) / "lib_nogfni.so"
            scalar_so = Path(tmp) / "lib_scalar.so"
            subprocess.run(
                ["gcc", "-O3", "-march=native", "-mno-gfni", "-fopenmp", "-Wall", "-Wextra", "-Werror",
                 "-shared", "-fPIC", str(SRC_C), "-o", str(nogfni_so), "-lm"],
                check=True,
            )
            subprocess.run(
                ["gcc", "-O3", "-mno-avx512ifma", "-mno-avx512f", "-mno-gfni", "-fopenmp", "-Wall", "-Wextra", "-Werror",
                 "-shared", "-fPIC", str(SRC_C), "-o", str(scalar_so), "-lm"],
                check=True,
            )
            lib_ng = load_lib(nogfni_so)
            lib_sc = load_lib(scalar_so)

            X37 = make_init_state(37, 45, seed=10437)
            oracle37 = pure_python_clean_oracle(X37, epochs=16, dirty_per_epoch=4)
            for X, ora in [(self.X64, self.oracle64), (X37, oracle37)]:
                for mode_id, _ in MODES_PART_A:
                    r_nat = run_once(self.lib, X, 16, 4, 1, tier=8, fault_mode=mode_id)
                    r_ng = run_once(lib_ng, X, 16, 4, 1, tier=8, fault_mode=mode_id)
                    r_sc = run_once(lib_sc, X, 16, 4, 1, tier=8, fault_mode=mode_id)
                    self.assertEqual(r_nat.output_digest, r_ng.output_digest, f"Native vs Non-GFNI mismatch mode {mode_id}")
                    self.assertEqual(r_nat.output_digest, r_sc.output_digest, f"Native vs Scalar mismatch mode {mode_id}")
                    self.assertEqual(r_nat.faults_repaired, r_sc.faults_repaired)
                    self.assertEqual(r_nat.uncorrectable_detected, r_sc.uncorrectable_detected)
                    if mode_id in (0, 15, 16, 17, 18, 19, 20, 21, 22):
                        self.assertEqual(r_nat.output_digest, ora, f"Oracle mismatch mode {mode_id} shape {X.shape}")


if __name__ == "__main__":
    unittest.main()
