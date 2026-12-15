#!/usr/bin/env python3
"""
Unit & Algebraic Regression Tests for GPU-Native OS v10.4
(GNO-V104-AOSOA-6D-NONGEOM-GF256-RS-REGCARRY-122BIT).
"""

import tempfile
import unittest
from pathlib import Path

from experiments.v104.gf256_6d_nongeom_experiment import (
    C_SRC,
    compile_library,
    load_library,
    make_init_state,
    pure_python_clean_oracle_digest,
    run_once,
)


class TestV104NonGeom6DRS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compile_library()
        cls.lib = load_library()

    def test_01_part_a_oracle_and_zero_silent_corruption(self):
        N, K, epochs, dirty = 64, 128, 16, 4
        X = make_init_state(N, K, seed=10401)
        oracle = pure_python_clean_oracle_digest(X, epochs, dirty)

        # Tiers 3..6 (v10.4 non-geom 1T, AUTO-OMP, adaptive, scalar ref) must repair Modes 0, 1, 3, 13..20
        for tier in (3, 4, 5, 6):
            for mode, exp_w in [(0, 0), (1, 1), (3, 8), (13, 6), (14, 10), (15, 8),
                                (16, 16), (17, 16), (18, 25), (19, 30), (20, 30)]:
                r = run_once(self.lib, X, epochs, dirty, 1, tier, mode, n_threads=2)
                self.assertEqual(r.output_digest, oracle, f"tier={tier} mode={mode} oracle mismatch")
                self.assertEqual(r.faults_repaired, exp_w, f"tier={tier} mode={mode} repaired={r.faults_repaired}")
                self.assertEqual(r.uncorrectable_detected, 0, f"tier={tier} mode={mode} unexpected detect")
                self.assertEqual(r.auth_bits, 122)

            # Mode 11 (forged tag only): data untouched, must be detected with 0 false repairs
            r11 = run_once(self.lib, X, epochs, dirty, 1, tier, 11, n_threads=2)
            self.assertGreater(r11.uncorrectable_detected, 0, f"tier={tier} mode=11 missed forged tag!")
            self.assertEqual(r11.faults_repaired, 0)

            # Adversarial Modes 10, 12 and 6x6 Mode 21 must be strictly rejected with 0 silent corruptions
            for mode in (10, 12, 21):
                r = run_once(self.lib, X, epochs, dirty, 1, tier, mode, n_threads=2)
                self.assertNotEqual(r.output_digest, oracle, f"tier={tier} mode={mode} should not match clean oracle")
                self.assertGreater(r.uncorrectable_detected, 0, f"tier={tier} mode={mode} silent corruption!")

    def test_02_controlled_geometric_vs_nongeometric_ablation(self):
        """Controlled ablation: identical 6D metadata; geometric 3^i fails 5x5 (Mode 18), non-geom GF_INV(7i+1) passes 25/25."""
        N, K, epochs, dirty = 64, 128, 16, 4
        X = make_init_state(N, K, seed=10411)
        oracle = pure_python_clean_oracle_digest(X, epochs, dirty)

        r_v103 = run_once(self.lib, X, epochs, dirty, 1, 1, 17, n_threads=1)
        r_geom_17 = run_once(self.lib, X, epochs, dirty, 1, 2, 17, n_threads=1)
        self.assertEqual(r_v103.faults_repaired, 0)
        self.assertGreater(r_v103.uncorrectable_detected, 0)
        self.assertEqual(r_geom_17.faults_repaired, 16)
        self.assertEqual(r_geom_17.output_digest, oracle)

        r_geom_18 = run_once(self.lib, X, epochs, dirty, 1, 2, 18, n_threads=1)
        r_nongeom_18 = run_once(self.lib, X, epochs, dirty, 1, 3, 18, n_threads=1)
        self.assertEqual(r_geom_18.ecc_meta_bytes, r_nongeom_18.ecc_meta_bytes, "Must have zero extra metadata!")
        self.assertEqual(r_geom_18.faults_repaired, 0, "Geometric 6D RS must fail intra-tile 5x5 dense")
        self.assertGreater(r_geom_18.uncorrectable_detected, 0)
        self.assertEqual(r_nongeom_18.faults_repaired, 25, "Non-geometric 6D RS must repair 25/25 intra-tile 5x5 dense")
        self.assertEqual(r_nongeom_18.output_digest, oracle)
        self.assertEqual(r_nongeom_18.gf256_solves, 1)

    def test_03_exhaustive_algebraic_5x5_zero_shift_failures(self):
        """Algebraic proof: w(i) = GF_INV[((7*i)%255)+1] is bijective and has 0/255 col-projection failures for 5x5."""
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
        self.assertEqual(len(set(tab)), 255)
        self.assertNotIn(0, tab)

        coords = [(r, c) for r in range(5) for c in range(5)]
        eqs4 = []
        for fn in (lambda r, c: r, lambda r, c: c, lambda r, c: r - c, lambda r, c: r + c):
            for k in sorted({fn(r, c) for r, c in coords}):
                eqs4.append([1 if fn(r, c) == k else 0 for r, c in coords])
        M = [row[:] for row in eqs4]
        pivs, rk = [], 0
        for col in range(25):
            p = next((r for r in range(rk, len(M)) if M[r][col]), -1)
            if p < 0:
                continue
            M[rk], M[p] = M[p], M[rk]
            for r in range(len(M)):
                if r != rk and M[r][col]:
                    M[r] = [M[r][c] ^ M[rk][c] for c in range(25)]
            pivs.append(col)
            rk += 1
        free_cols = [c for c in range(25) if c not in pivs]
        basis = []
        for fc in free_cols:
            vec = [0] * 25
            vec[fc] = 1
            for i, pc in enumerate(pivs):
                if M[i][fc]:
                    vec[pc] = 1
            basis.append(vec)
        self.assertEqual(len(basis), 4)

        for r0 in range(255):
            mat = []
            for c in range(5):
                row = []
                for b in basis:
                    acc = 0
                    for r in range(5):
                        if b[r * 5 + c]:
                            acc ^= tab[(r0 + r) % 255]
                    row.append(acc)
                mat.append(row)
            rk256 = 0
            for col in range(4):
                piv = next((r for r in range(rk256, 5) if mat[r][col] != 0), -1)
                if piv < 0:
                    continue
                mat[rk256], mat[piv] = mat[piv], mat[rk256]
                inv = gf_inv[mat[rk256][col]]
                mat[rk256] = [mul[x][inv] for x in mat[rk256]]
                for r in range(5):
                    if r != rk256 and mat[r][col] != 0:
                        fac = mat[r][col]
                        mat[r] = [mat[r][c] ^ mul[fac][mat[rk256][c]] for c in range(4)]
                rk256 += 1
            self.assertEqual(rk256, 4, f"5x5 shift failure at r0={r0}")

    def test_04_cross_isa_non_multiple_shapes_bit_exact(self):
        """Native GFNI, -mno-gfni, and Portable scalar builds must be bit-exact on 19x23 and 37x29."""
        with tempfile.TemporaryDirectory() as td:
            so_nogfni = compile_library(C_SRC, Path(td) / "lib_nogfni.so", ["-march=native", "-mno-gfni", "-fopenmp"])
            so_port = compile_library(C_SRC, Path(td) / "lib_port.so", ["-mno-avx512ifma", "-mno-gfni"])
            lib_nogfni = load_library(so_nogfni)
            lib_port = load_library(so_port)

            for N, K in ((19, 23), (37, 29)):
                X = make_init_state(N, K, seed=10400 + N)
                oracle = pure_python_clean_oracle_digest(X, 12, 3)
                for mode in (0, 15, 17, 18, 19, 20, 21):
                    r_nat = run_once(self.lib, X, 12, 3, 1, 3, mode, n_threads=1)
                    r_ng = run_once(lib_nogfni, X, 12, 3, 1, 3, mode, n_threads=1)
                    r_pt = run_once(lib_port, X, 12, 3, 1, 3, mode, n_threads=1)
                    self.assertEqual(r_nat.output_digest, r_ng.output_digest)
                    self.assertEqual(r_nat.output_digest, r_pt.output_digest)
                    self.assertEqual(r_nat.faults_repaired, r_pt.faults_repaired)
                    if mode != 21:
                        self.assertEqual(r_nat.output_digest, oracle)
                    else:
                        self.assertGreater(r_nat.uncorrectable_detected, 0)

    def test_05_mixed_6d_5x5_storm_158w_adaptive_recovery(self):
        N, K, epochs, dirty = 64, 128, 24, 4
        X = make_init_state(N, K, seed=10499)
        oracle = pure_python_clean_oracle_digest(X, epochs, dirty)
        r = run_once(self.lib, X, epochs, dirty, 8, 5, 22, n_threads=2)
        self.assertEqual(r.faults_repaired, 158)
        self.assertEqual(r.uncorrectable_detected, 0)
        self.assertEqual(r.output_digest, oracle)


if __name__ == "__main__":
    unittest.main()
