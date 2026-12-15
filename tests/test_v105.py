#!/usr/bin/env python3
"""
Unit & Algebraic Regression Tests for GPU-Native OS v10.5
(GNO-V105-AOSOA-7D-LAZY-NONGEOM-GF256-RS-122BIT).
"""

import tempfile
import unittest
from pathlib import Path

from experiments.v105.gf256_7d_lazy_experiment import (
    C_SRC,
    compile_library,
    load_library,
    make_init_state,
    pure_python_clean_oracle_digest,
    run_once,
)


class TestV105Lazy7DRS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compile_library()
        cls.lib = load_library()

    def test_01_part_a_oracle_and_zero_silent_corruption(self):
        N, K, epochs, dirty = 64, 128, 16, 4
        X = make_init_state(N, K, seed=10501)
        oracle = pure_python_clean_oracle_digest(X, epochs, dirty)

        # Tiers 3..6 (v10.5 7D Eager, 7D Lazy-1T, 7D Lazy-Adaptive, 7D Scalar Ref) must repair Modes 0..23
        for tier in (3, 4, 5, 6):
            for mode, exp_w in [(0, 0), (1, 1), (3, 8), (13, 6), (14, 10), (15, 8),
                                (16, 16), (17, 16), (18, 25), (19, 30), (20, 30),
                                (21, 36), (22, 49), (23, 56)]:
                r = run_once(self.lib, X, epochs, dirty, 1, tier, mode, n_threads=2)
                self.assertEqual(r.output_digest, oracle, f"tier={tier} mode={mode} oracle mismatch")
                self.assertEqual(r.faults_repaired, exp_w, f"tier={tier} mode={mode} repaired={r.faults_repaired}")
                self.assertEqual(r.uncorrectable_detected, 0, f"tier={tier} mode={mode} unexpected detect")
                self.assertEqual(r.auth_bits, 122)

            # Mode 11 (forged tag only): data untouched, must be detected with 0 false repairs
            r11 = run_once(self.lib, X, epochs, dirty, 1, tier, 11, n_threads=2)
            self.assertGreater(r11.uncorrectable_detected, 0, f"tier={tier} mode=11 missed forged tag!")
            self.assertEqual(r11.faults_repaired, 0)

            # Adversarial Modes 10, 12 and 8x8 Mode 24 must be strictly rejected with 0 silent corruptions
            for mode in (10, 12, 24):
                r = run_once(self.lib, X, epochs, dirty, 1, tier, mode, n_threads=2)
                self.assertNotEqual(r.output_digest, oracle, f"tier={tier} mode={mode} should not match clean oracle")
                self.assertGreater(r.uncorrectable_detected, 0, f"tier={tier} mode={mode} silent corruption!")

    def test_02_controlled_6d_vs_7d_ablation(self):
        """Controlled ablation: v10.4 6D (T2) fails 6x6 (Mode 21), whereas v10.5 7D (T3/T4) repairs 6x6, 7x7, 7x8."""
        N, K, epochs, dirty = 64, 128, 16, 4
        X = make_init_state(N, K, seed=10511)
        oracle = pure_python_clean_oracle_digest(X, epochs, dirty)

        # 6x6 (36w): T2 fails, T3 & T4 pass 36/36
        r_t2_21 = run_once(self.lib, X, epochs, dirty, 1, 2, 21, n_threads=1)
        self.assertEqual(r_t2_21.faults_repaired, 0)
        self.assertGreater(r_t2_21.uncorrectable_detected, 0)

        for tier in (3, 4):
            for mode, exp_w in ((21, 36), (22, 49), (23, 56)):
                r = run_once(self.lib, X, epochs, dirty, 1, tier, mode, n_threads=1)
                self.assertEqual(r.faults_repaired, exp_w, f"tier={tier} mode={mode}")
                self.assertEqual(r.uncorrectable_detected, 0)
                self.assertEqual(r.output_digest, oracle)
                self.assertEqual(r.gf256_solves, 1)

        # 8x8 (64w): rank 24/25 -> strict reject
        r_t4_24 = run_once(self.lib, X, epochs, dirty, 1, 4, 24, n_threads=1)
        self.assertEqual(r_t4_24.faults_repaired, 0)
        self.assertGreater(r_t4_24.uncorrectable_detected, 0)

    def test_03_lazy_7d_escalation_discipline(self):
        """Lazy-7D (T4) must have 0 escalations on clean & 5D-resolvable bursts, and 1 escalation on 6x6/7x7/7x8."""
        N, K, epochs, dirty = 64, 128, 16, 4
        X = make_init_state(N, K, seed=10522)
        oracle = pure_python_clean_oracle_digest(X, epochs, dirty)

        for mode in (0, 1, 3, 15, 16):
            r = run_once(self.lib, X, epochs, dirty, 1, 4, mode, n_threads=1)
            self.assertEqual(r.escalations_7d, 0, f"mode={mode} should resolve on 5D fast-path without 7D escalation")
            self.assertEqual(r.output_digest, oracle)

        for mode, exp_w in ((21, 36), (22, 49), (23, 56)):
            r = run_once(self.lib, X, epochs, dirty, 1, 4, mode, n_threads=1)
            self.assertEqual(r.escalations_7d, 1, f"mode={mode} should trigger exactly 1 on-demand 7D escalation")
            self.assertEqual(r.faults_repaired, exp_w)
            self.assertEqual(r.output_digest, oracle)

    def test_04_exhaustive_algebraic_7d_6x6_7x7_7x8_and_8x8_boundary(self):
        """Algebraic proof: 7D non-geom RS has 0/255 shift failures on 6x6, 7x7, 7x8, and 255/255 rank 24/25 on 8x8."""
        def gf_mul(a, b):
            res = 0
            for _ in range(8):
                if b & 1:
                    res ^= a
                hi = a & 0x80
                a = (a << 1) & 0xFF
                if hi:
                    a ^= 0x1B
                b >>= 1
            return res

        gf_inv = [0] * 256
        for a in range(1, 256):
            for b in range(1, 256):
                if gf_mul(a, b) == 1:
                    gf_inv[a] = b
                    break
        mul = [[gf_mul(a, b) for b in range(256)] for a in range(256)]
        tab = [gf_inv[((7 * i) % 255) + 1] for i in range(255)]

        def check_rect(R, C, expected_nullity, expect_full_rank):
            V = R * C
            coords = [(r, c) for r in range(R) for c in range(C)]
            eqs4 = []
            for fn in (lambda r, c: r, lambda r, c: c, lambda r, c: r - c, lambda r, c: r + c):
                for k in sorted({fn(r, c) for r, c in coords}):
                    eqs4.append([1 if fn(r, c) == k else 0 for r, c in coords])
            M = [row[:] for row in eqs4]
            pivs, rk = [], 0
            for col in range(V):
                p = next((r for r in range(rk, len(M)) if M[r][col]), -1)
                if p < 0:
                    continue
                M[rk], M[p] = M[p], M[rk]
                for r in range(len(M)):
                    if r != rk and M[r][col]:
                        M[r] = [M[r][c] ^ M[rk][c] for c in range(V)]
                pivs.append(col)
                rk += 1
            free_cols = [c for c in range(V) if c not in pivs]
            basis = []
            for fc in free_cols:
                vec = [0] * V
                vec[fc] = 1
                for i, pc in enumerate(pivs):
                    if M[i][fc]:
                        vec[pc] = 1
                basis.append(vec)
            nul = len(basis)
            self.assertEqual(nul, expected_nullity)

            for r0 in range(255):
                mat = []
                # wcol (C eqs)
                for c in range(C):
                    row = []
                    for b in basis:
                        acc = 0
                        for r in range(R):
                            if b[r * C + c]:
                                acc ^= tab[(r0 + r) % 255]
                        row.append(acc)
                    mat.append(row)
                # wrow (R eqs)
                for r in range(R):
                    row = []
                    for b in basis:
                        acc = 0
                        for c in range(C):
                            if b[r * C + c]:
                                acc ^= tab[c % 255]
                        row.append(acc)
                    mat.append(row)
                # wdiag (R + C - 1 eqs)
                for d in range(R + C - 1):
                    row = []
                    for b in basis:
                        acc = 0
                        for r in range(R):
                            c = d - r
                            if 0 <= c < C and b[r * C + c]:
                                acc ^= tab[(r0 + r) % 255]
                        row.append(acc)
                    mat.append(row)

                rk256 = 0
                for col in range(nul):
                    piv = next((r for r in range(rk256, len(mat)) if mat[r][col] != 0), -1)
                    if piv < 0:
                        continue
                    mat[rk256], mat[piv] = mat[piv], mat[rk256]
                    inv = gf_inv[mat[rk256][col]]
                    mat[rk256] = [mul[x][inv] for x in mat[rk256]]
                    for r in range(len(mat)):
                        if r != rk256 and mat[r][col] != 0:
                            fac = mat[r][col]
                            mat[r] = [mat[r][c] ^ mul[fac][mat[rk256][c]] for c in range(nul)]
                    rk256 += 1
                if expect_full_rank:
                    self.assertEqual(rk256, nul, f"{R}x{C} failed at r0={r0}")
                else:
                    self.assertEqual(rk256, nul - 1, f"{R}x{C} boundary mismatch at r0={r0}")

        check_rect(6, 6, 9, True)
        check_rect(7, 7, 16, True)
        check_rect(7, 8, 20, True)
        check_rect(8, 8, 25, False)

    def test_05_cross_isa_non_multiple_shapes_bit_exact(self):
        """Native GFNI, -mno-gfni, and Portable scalar builds must be bit-exact on 19x23 and 37x29."""
        with tempfile.TemporaryDirectory() as td:
            so_nogfni = compile_library(C_SRC, Path(td) / "lib_nogfni.so", ["-march=native", "-mno-gfni", "-fopenmp"])
            so_port = compile_library(C_SRC, Path(td) / "lib_port.so", ["-mno-avx512ifma", "-mno-gfni"])
            lib_nogfni = load_library(so_nogfni)
            lib_port = load_library(so_port)

            for N, K in ((19, 23), (37, 29)):
                X = make_init_state(N, K, seed=10500 + N)
                oracle = pure_python_clean_oracle_digest(X, 12, 3)
                for mode in (0, 18, 21, 22, 23, 24):
                    r_nat = run_once(self.lib, X, 12, 3, 1, 4, mode, n_threads=1)
                    r_ng = run_once(lib_nogfni, X, 12, 3, 1, 4, mode, n_threads=1)
                    r_pt = run_once(lib_port, X, 12, 3, 1, 4, mode, n_threads=1)
                    self.assertEqual(r_nat.output_digest, r_ng.output_digest)
                    self.assertEqual(r_nat.output_digest, r_pt.output_digest)
                    self.assertEqual(r_nat.faults_repaired, r_pt.faults_repaired)
                    if mode != 24:
                        self.assertEqual(r_nat.output_digest, oracle)
                    else:
                        self.assertGreater(r_nat.uncorrectable_detected, 0)

    def test_06_mixed_7d_storm_332w_adaptive_recovery(self):
        N, K, epochs, dirty = 64, 128, 24, 4
        X = make_init_state(N, K, seed=10599)
        oracle = pure_python_clean_oracle_digest(X, epochs, dirty)
        r = run_once(self.lib, X, epochs, dirty, 8, 5, 25, n_threads=2)
        self.assertEqual(r.faults_repaired, 332)
        self.assertEqual(r.uncorrectable_detected, 0)
        self.assertEqual(r.output_digest, oracle)


if __name__ == "__main__":
    unittest.main()
