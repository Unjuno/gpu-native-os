"""Unit and verification tests for GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GF256-RS-REGCARRY-GFNI-122BIT)."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments.v103.gf256_rs_experiment import (
    HERE,
    load_v103_lib,
    make_init_state,
    python_v103_oracle,
    run_once,
    run_part_a,
)


class TestV103GF256RSRegCarryGFNI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v103_lib()

    def test_part_a_162_row_matrix_5d_gf256_rs_and_strict_rejection(self) -> None:
        rows = run_part_a(self.lib)
        self.assertEqual(len(rows), 162)  # 18 modes x 9 tiers
        by_key = {(int(r["tier"]), int(r["fault_mode"])): r for r in rows}

        # Metadata footprints at 64x128 (64 KB):
        # v9.9 & v10.0 = (3*64 + 1*128)*8 = 2560 B
        # v10.1        = (3*64 + 2*128)*8 = 3584 B
        # v10.2        = (3*64 + 3*128)*8 = 4608 B
        # v10.3        = (3*64 + 4*128)*8 = 5632 B (+1 KB over v10.2)
        meta_2d = (3 * 64 + 1 * 128) * 8
        meta_3d = (3 * 64 + 2 * 128) * 8
        meta_4d = (3 * 64 + 3 * 128) * 8
        meta_5d = (3 * 64 + 4 * 128) * 8

        # Modes 0..9, 13, 14, 15, 16 are all repairable in v10.3
        expected_repairs = {
            0: 0,
            1: 1,
            2: 2,
            3: 8,
            4: 8,
            5: 4,
            6: 5,
            7: 4,
            8: 4,
            9: 6,
            13: 6,
            14: 10,
            15: 8,
            16: 16,
        }
        v103_new_modes = {15, 16}
        adversarial_and_unsolvable = {10, 11, 12, 17}

        # Zero silent corruptions across ALL 122-bit tiers (1..8) and ALL 18 modes
        for r in rows:
            if int(r["tier"]) >= 1:
                self.assertEqual(int(r["silent_corruption"]), 0, msg=f"Silent corruption in {r}")
                self.assertEqual(int(r["auth_bits"]), 122)

        for fm, exp_rep in expected_repairs.items():
            self.assertEqual(int(by_key[(1, fm)]["ecc_meta_bytes"]), meta_2d)
            self.assertEqual(int(by_key[(2, fm)]["ecc_meta_bytes"]), meta_2d)
            self.assertEqual(int(by_key[(3, fm)]["ecc_meta_bytes"]), meta_3d)
            self.assertEqual(int(by_key[(4, fm)]["ecc_meta_bytes"]), meta_4d)

            if fm in v103_new_modes:
                # v9.9, v10.0, v10.1, AND v10.2 MUST FAIL on Modes 15 & 16
                for old_tier in (1, 2, 3, 4):
                    r_old = by_key[(old_tier, fm)]
                    self.assertEqual(int(r_old["faults_repaired"]), 0)
                    self.assertGreaterEqual(int(r_old["uncorrectable_detected"]), 1)
                    self.assertEqual(int(r_old["oracle_match"]), 0)
                    self.assertEqual(int(r_old["silent_corruption"]), 0)

            r_sc = by_key[(5, fm)]
            for tier in (5, 6, 7, 8):
                r = by_key[(tier, fm)]
                self.assertEqual(int(r["ecc_meta_bytes"]), meta_5d)
                self.assertEqual(int(r["faults_repaired"]), exp_rep)
                self.assertEqual(int(r["burst_events_repaired"]), 1 if exp_rep > 0 else 0)
                self.assertEqual(int(r["uncorrectable_detected"]), 0)
                self.assertEqual(int(r["oracle_match"]), 1)
                self.assertEqual(int(r["silent_corruption"]), 0)
                self.assertEqual(r["output_digest"], r_sc["output_digest"])
                if fm in (15, 16):
                    self.assertEqual(int(r["gf2_solves"]), 0)
                    self.assertGreaterEqual(int(r["gf256_solves"]), 1)
                elif fm == 14:
                    self.assertGreaterEqual(int(r["gf2_solves"]), 1)
                    self.assertEqual(int(r["gf256_solves"]), 0)

        # Modes 10, 11, 12 (adversarial) and 17 (5x4 rank-deficient GF(2^8) kernel) MUST be rejected
        for fm in adversarial_and_unsolvable:
            for tier in (1, 2, 3, 4, 5, 6, 7, 8):
                r = by_key[(tier, fm)]
                self.assertEqual(int(r["faults_repaired"]), 0)
                self.assertEqual(int(r["gf256_solves"]), 0)
                self.assertGreaterEqual(int(r["uncorrectable_detected"]), 1)
                self.assertEqual(int(r["oracle_match"]), 0)
                self.assertEqual(int(r["silent_corruption"]), 0)

    def test_non_multiple_of_8_shapes_bit_exact_and_portable_fallback(self) -> None:
        # Compile a portable non-SIMD, non-GFNI shared library to verify exact bit-level equivalence
        c_src = HERE / "gno_v103_5d_gf256_rs_regcarry.c"
        with tempfile.TemporaryDirectory() as td:
            portable_so = Path(td) / "libgno_v103_portable.so"
            subprocess.check_call([
                "gcc", "-O3", "-mno-avx512ifma", "-mno-gfni", "-fopenmp",
                "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                str(c_src), "-o", str(portable_so),
            ])
            portable_lib = load_v103_lib(portable_so)

            for N, K_live in ((19, 23), (37, 29)):
                X = make_init_state(N, K_live, seed=0x51A7E000 ^ (N * 131 + K_live))
                py_digest = python_v103_oracle(X, N, K_live, epochs=6, dirty_per_epoch=5)

                for fm, exp_rep, expect_ok in (
                    (0, 0, True),
                    (14, 10, True),
                    (15, 8, True),
                    (16, 16, True),
                    (17, 0, False),
                ):
                    for lib_under_test in (self.lib, portable_lib):
                        for tier in (5, 6, 7, 8):
                            res = run_once(
                                lib_under_test, X, N, K_live,
                                epochs=6, dirty_per_epoch=5, scrub_interval=2, tier=tier,
                                fault_mode=fm, n_threads=2,
                            )
                            self.assertEqual(int(res.wcol_5d_used), 1)
                            if expect_ok:
                                self.assertEqual(int(res.output_digest), py_digest)
                                self.assertEqual(int(res.faults_repaired), exp_rep)
                                self.assertEqual(int(res.uncorrectable_detected), 0)
                            else:
                                self.assertEqual(int(res.faults_repaired), 0)
                                self.assertGreaterEqual(int(res.uncorrectable_detected), 1)
                                self.assertNotEqual(int(res.output_digest), py_digest)

    def test_random_secret_keys_on_5d_gf256_and_adversarial_modes(self) -> None:
        N, K_live = 32, 64
        X = make_init_state(N, K_live, seed=0x77112233)
        py_digest = python_v103_oracle(X, N, K_live, epochs=4, dirty_per_epoch=8)

        for idx in range(16):
            ka = (0x13579BDF2468ACE0 ^ (idx * 0x9E3779B97F4A7C15)) & ((1 << 61) - 1)
            kb = (0x0FEDCBA987654321 ^ (idx * 0xBF58476D1CE4E5B9)) & ((1 << 61) - 1)
            ka = max(ka, 3)
            kb = max(kb, 5)
            for fm, expect_ok, exp_rep in (
                (15, True, 8),
                (16, True, 16),
                (17, False, 0),
                (10, False, 0),
                (11, False, 0),
                (12, False, 0),
            ):
                res = run_once(
                    self.lib, X, N, K_live, epochs=4, dirty_per_epoch=8,
                    scrub_interval=1, tier=6, fault_mode=fm, n_threads=1,
                    k0=ka, k1=kb,
                )
                if expect_ok:
                    self.assertEqual(int(res.output_digest), py_digest)
                    self.assertEqual(int(res.faults_repaired), exp_rep)
                    self.assertEqual(int(res.gf256_solves), 1)
                    self.assertEqual(int(res.uncorrectable_detected), 0)
                else:
                    self.assertEqual(int(res.faults_repaired), 0)
                    self.assertGreaterEqual(int(res.uncorrectable_detected), 1)
                    self.assertNotEqual(int(res.output_digest), py_digest)

    def test_4mb_auto_omp_v2_regcarry_and_mixed_5d_octagon_storm(self) -> None:
        N, K_live = 512, 1024  # 4 MB
        X = make_init_state(N, K_live, seed=10302)
        clean_ref = run_once(
            self.lib, X, N, K_live, epochs=64, dirty_per_epoch=16,
            scrub_interval=8, tier=6, fault_mode=0, n_threads=1,
        )

        # AUTO-OMP-v2 on 4 MB (<= 8 MB threshold -> 1 thread, RegCarry enabled)
        auto_clean = run_once(
            self.lib, X, N, K_live, epochs=64, dirty_per_epoch=16,
            scrub_interval=8, tier=7, fault_mode=0, n_threads=2,
        )
        self.assertEqual(int(auto_clean.output_digest), int(clean_ref.output_digest))
        self.assertEqual(int(auto_clean.threads_used), 1)
        self.assertEqual(int(auto_clean.regcarry_used), 1)

        # Mixed 5D Octagon Storm (fault_mode=18: 64 corrupted words across 8 epochs)
        # v10.2 fails (only repairs 16/64, fails on Modes 15 & 16)
        v102_storm = run_once(
            self.lib, X, N, K_live, epochs=64, dirty_per_epoch=16,
            scrub_interval=1, tier=4, fault_mode=18, n_threads=1,
        )
        self.assertNotEqual(int(v102_storm.output_digest), int(clean_ref.output_digest))
        self.assertGreaterEqual(int(v102_storm.uncorrectable_detected), 1)

        # v10.3 Adaptive S8->S1 repairs ALL 64/64 words with exact oracle digest
        v103_adapt = run_once(
            self.lib, X, N, K_live, epochs=64, dirty_per_epoch=16,
            scrub_interval=8, tier=8, fault_mode=18, n_threads=2,
        )
        self.assertEqual(int(v103_adapt.output_digest), int(clean_ref.output_digest))
        self.assertEqual(int(v103_adapt.faults_repaired), 64)
        self.assertEqual(int(v103_adapt.gf2_solves), 2)
        self.assertEqual(int(v103_adapt.gf256_solves), 4)
        self.assertEqual(int(v103_adapt.uncorrectable_detected), 0)
        self.assertEqual(int(v103_adapt.regcarry_used), 1)

    def test_16mb_auto_omp_v2_uses_2_threads_on_s8_when_available(self) -> None:
        N, K_live = 2048, 1024  # 16 MB
        X = make_init_state(N, K_live, seed=10303)
        ref = run_once(
            self.lib, X, N, K_live, epochs=8, dirty_per_epoch=16,
            scrub_interval=8, tier=6, fault_mode=0, n_threads=1,
        )
        auto = run_once(
            self.lib, X, N, K_live, epochs=8, dirty_per_epoch=16,
            scrub_interval=8, tier=7, fault_mode=0, n_threads=2,
        )
        self.assertEqual(int(auto.output_digest), int(ref.output_digest))
        self.assertEqual(int(auto.regcarry_used), 1)
        if (os.cpu_count() or 1) >= 2:
            self.assertEqual(int(auto.threads_used), 2)


if __name__ == "__main__":
    unittest.main()
