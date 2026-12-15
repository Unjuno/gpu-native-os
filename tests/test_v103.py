"""Unit and verification tests for GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GFNI-RS-LAZY-SCRUB-122BIT)."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments.v103.gfni_rs_lazy_experiment import (
    C_SRC,
    load_v103_lib,
    make_init_state,
    python_v103_oracle,
    run_part_a_equivalence_matrix,
    run_tier,
)


class TestV103GFNIRSLazyScrub(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v103_lib()

    def test_part_a_171_row_matrix_5d_rs_and_lazy_scrub(self) -> None:
        rows = run_part_a_equivalence_matrix(self.lib)
        self.assertEqual(len(rows), 171)
        by_key = {(r["tier"], r["fault_mode"]): r for r in rows}

        expected_repairs = {
            "none": 0,
            "single_word_64bit_burst": 1,
            "two_word_same_row": 2,
            "row_cacheline_8word_burst": 8,
            "col_tile_8word_burst": 8,
            "scattered_4word_burst": 4,
            "l_shaped_peel_5word_burst": 5,
            "non_peelable_2x2_ambiguous_collision": 4,
            "distinct_2x2_cycle_4word_burst": 4,
            "double_2x2_cluster_6word_burst": 6,
            "non_peelable_3d_hexagonal_6word_cycle": 6,
            "full_rank_4d_2core_gf2_burst": 10,
            "octagonal_8word_4d_kernel": 8,
            "hollow_diag_12word_3per_row_burst": 12,
            "solid_4x4_16word_tile_burst": 16,
        }
        new_5d_rs_modes = {
            "octagonal_8word_4d_kernel",
            "hollow_diag_12word_3per_row_burst",
            "solid_4x4_16word_tile_burst",
        }
        adversarial_and_boundary_modes = (
            "four_corner_msb_involution",
            "forged_tag_a_bypass_test",
            "stale_epoch_replay_attack",
            "non_solvable_5x5_hollow_20word_kernel",
        )
        v103_tiers = (
            "T2a122_aosoa_5d_rs_scalar",
            "T2a122_aosoa_5d_rs_eager_simd",
            "T2a122_aosoa_5d_rs_lazy_omp",
            "T2a122_aosoa_5d_rs_lazy_adapt",
        )

        # Metadata footprints at 64x128 (64 KB):
        # v10.2 = (3*64 + 3*128)*8 = 4608 B
        # v10.3 = (4*64 + 3*128)*8 = 5120 B (+512 B)
        meta_4d = (3 * 64 + 3 * 128) * 8
        meta_5d = (4 * 64 + 3 * 128) * 8

        for fm, exp_rep in expected_repairs.items():
            r_v102 = by_key[("T2a122_aosoa_v102_4d_gf2", fm)]
            r_sc = by_key[("T2a122_aosoa_5d_rs_scalar", fm)]
            self.assertEqual(r_v102["ecc_meta_bytes"], meta_4d)

            if fm in new_5d_rs_modes:
                # v10.2 STRICTLY FAILS on 8-word octagon, 12-word hollow-diag, and 16-word solid 4x4 block!
                self.assertEqual(r_v102["faults_repaired"], 0)
                self.assertGreaterEqual(r_v102["uncorrectable_detected"], 1)
                self.assertEqual(r_v102["oracle_match"], 0)
                self.assertEqual(r_v102["silent_corruption"], 0)

            for tier in v103_tiers:
                r = by_key[(tier, fm)]
                self.assertEqual(r["auth_bits"], 122)
                self.assertEqual(r["ecc_meta_bytes"], meta_5d)
                self.assertEqual(r["rs_5d_used"], 1)
                self.assertEqual(r["faults_repaired"], exp_rep)
                self.assertEqual(r["burst_events_repaired"], 1 if exp_rep > 0 else 0)
                self.assertEqual(r["uncorrectable_detected"], 0)
                self.assertEqual(r["oracle_match"], 1)
                self.assertEqual(r["silent_corruption"], 0)
                self.assertEqual(r["output_digest_hex"], r_sc["output_digest_hex"])
                if fm in new_5d_rs_modes:
                    self.assertGreaterEqual(r["gf256_solves"], 1)
                if tier == "T2a122_aosoa_5d_rs_lazy_omp":
                    self.assertEqual(r["lazy_scrub_used"], 1)
                    if fm == "none":
                        self.assertEqual(r["lazy_fast_exits"], r["scrub_count"])
                        self.assertEqual(r["lazy_parity_passes"], 0)
                    else:
                        self.assertEqual(r["lazy_parity_passes"], 1)
                        self.assertEqual(r["lazy_fast_exits"], r["scrub_count"] - 1)

        # All 4 adversarial & 5D rank-deficient boundary modes rejected with 0 silent corruption
        for fm in adversarial_and_boundary_modes:
            r_v99 = by_key[("T2a122_aosoa_v99_single_ecc", fm)]
            for tier in v103_tiers:
                r = by_key[(tier, fm)]
                self.assertEqual(r["faults_repaired"], 0)
                self.assertEqual(r["gf256_solves"], 0)
                self.assertGreaterEqual(r["uncorrectable_detected"], 1)
                self.assertEqual(r["silent_corruption"], 0)
                self.assertEqual(r["output_digest_hex"], r_v99["output_digest_hex"])

    def test_non_multiple_of_8_shapes_bit_exact_equivalence(self) -> None:
        expected_rep = {
            0: 0, 1: 1, 13: 6, 14: 10, 15: 8, 16: 12, 17: 16,
        }
        for N, K_live in ((19, 37), (11, 263)):
            X_init = make_init_state(N, K_live, seed=10310 + N + K_live)
            oracle = python_v103_oracle(X_init, N, K_live, epochs=8, dirty_per_epoch=4)
            for fm in (0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 18):
                r_sc = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 5, fm, n_threads=1)
                r_eg = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 6, fm, n_threads=2)
                r_lz = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 7, fm, n_threads=2)
                self.assertEqual(int(r_eg.output_digest), int(r_sc.output_digest))
                self.assertEqual(int(r_lz.output_digest), int(r_sc.output_digest))
                self.assertEqual(int(r_eg.faults_repaired), int(r_sc.faults_repaired))
                self.assertEqual(int(r_lz.faults_repaired), int(r_sc.faults_repaired))
                self.assertEqual(int(r_eg.gf256_solves), int(r_sc.gf256_solves))
                self.assertEqual(int(r_lz.gf256_solves), int(r_sc.gf256_solves))
                if fm in expected_rep:
                    self.assertEqual(int(r_lz.output_digest), oracle)
                    self.assertEqual(int(r_lz.faults_repaired), expected_rep[fm])
                    self.assertEqual(int(r_lz.uncorrectable_detected), 0)
                else:
                    self.assertEqual(int(r_lz.faults_repaired), 0)
                    self.assertGreaterEqual(int(r_lz.uncorrectable_detected), 1)

    def test_16_random_keys_solid_block_repair_and_5x5_boundary_rejection(self) -> None:
        N, K_live, epochs, dirty, scrub_iv = 64, 96, 8, 4, 4
        X_init = make_init_state(N, K_live, seed=10325)
        oracle = python_v103_oracle(X_init, N, K_live, epochs, dirty)
        for idx in range(16):
            k0 = (0xA5A5A5A512345678 ^ (idx * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            k1 = (0xFEDCBA9876543210 ^ (idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
            for fm, exp_rep in ((15, 8), (16, 12), (17, 16)):
                r = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 7, fm, 2, k0, k1)
                self.assertEqual(int(r.output_digest), oracle)
                self.assertEqual(int(r.faults_repaired), exp_rep)
                self.assertEqual(int(r.gf256_solves), 1)
                self.assertEqual(int(r.uncorrectable_detected), 0)
            r_rej = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 7, 18, 2, k0, k1)
            self.assertEqual(int(r_rej.faults_repaired), 0)
            self.assertEqual(int(r_rej.gf256_solves), 0)
            self.assertGreaterEqual(int(r_rej.uncorrectable_detected), 1)

    def test_cross_backend_gfni_vs_avx512bw_nibble_lut_vs_scalar(self) -> None:
        """Verify Native GFNI, AVX-512BW nibble-LUT (-mno-gfni), and Pure Scalar are bit-for-bit identical."""
        N, K_live, epochs, dirty, scrub_iv = 37, 131, 8, 5, 4
        X_init = make_init_state(N, K_live, seed=10399)
        oracle = python_v103_oracle(X_init, N, K_live, epochs, dirty)

        with tempfile.TemporaryDirectory() as tmpdir:
            nogfni_so = Path(tmpdir) / "lib_nogfni.so"
            scalar_so = Path(tmpdir) / "lib_scalar.so"
            subprocess.run(
                ["gcc", "-O3", "-march=native", "-mno-gfni", "-fopenmp", "-Wall", "-Wextra", "-Werror",
                 "-shared", "-fPIC", str(C_SRC), "-o", str(nogfni_so)],
                check=True,
            )
            subprocess.run(
                ["gcc", "-O3", "-mno-avx512ifma", "-mno-gfni", "-fopenmp", "-Wall", "-Wextra", "-Werror",
                 "-shared", "-fPIC", str(C_SRC), "-o", str(scalar_so)],
                check=True,
            )
            lib_nogfni = load_v103_lib(nogfni_so)
            lib_scalar = load_v103_lib(scalar_so)

            for fm, exp_rep in ((0, 0), (15, 8), (16, 12), (17, 16), (18, 0)):
                r_nat = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 7, fm, 2)
                r_nib = run_tier(lib_nogfni, X_init, N, K_live, epochs, dirty, scrub_iv, 7, fm, 2)
                r_sca = run_tier(lib_scalar, X_init, N, K_live, epochs, dirty, scrub_iv, 7, fm, 2)

                self.assertEqual(int(r_nib.gfni_used), 0)
                self.assertEqual(int(r_sca.avx512_ifma_used), 0)
                self.assertEqual(int(r_nat.output_digest), int(r_nib.output_digest))
                self.assertEqual(int(r_nat.output_digest), int(r_sca.output_digest))
                self.assertEqual(int(r_nat.faults_repaired), exp_rep)
                self.assertEqual(int(r_nib.faults_repaired), exp_rep)
                self.assertEqual(int(r_sca.faults_repaired), exp_rep)
                if fm != 18:
                    self.assertEqual(int(r_nat.output_digest), oracle)

    def test_mixed_5d_block_storm_82_of_82_adaptive_recovery(self) -> None:
        N, K_live, epochs, dirty = 128, 256, 24, 8
        X_init = make_init_state(N, K_live, seed=10355)
        oracle = python_v103_oracle(X_init, N, K_live, epochs, dirty)

        r_v102 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 4, 19, 2)
        self.assertLess(int(r_v102.faults_repaired), 82)
        self.assertGreaterEqual(int(r_v102.uncorrectable_detected), 1)
        self.assertNotEqual(int(r_v102.output_digest), oracle)

        r_adapt = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 8, 19, 2)
        self.assertEqual(int(r_adapt.output_digest), oracle)
        self.assertEqual(int(r_adapt.faults_repaired), 82)
        self.assertEqual(int(r_adapt.burst_events_repaired), 8)
        self.assertEqual(int(r_adapt.gf256_solves), 5)
        self.assertEqual(int(r_adapt.uncorrectable_detected), 0)
        self.assertGreater(int(r_adapt.lazy_fast_exits), 0)
        self.assertEqual(int(r_adapt.lazy_parity_passes), 8)


if __name__ == "__main__":
    unittest.main()
