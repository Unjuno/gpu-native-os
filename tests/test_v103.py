"""
Regression and correctness test suite for GPU-Native OS v10.3
(GNO-V103-AOSOA-GF256-WEIGHTED-RS-GFNI-122BIT).
"""
from __future__ import annotations

import csv
import ctypes
import unittest
from pathlib import Path

from experiments.v103.gf256_rs_experiment import (
    GF256RSResult,
    load_v103_lib,
    make_init_state,
    python_exact_oracle_digest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
V103_DIR = REPO_ROOT / "experiments" / "v103"


class TestV103GF256RS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v103_lib()

    def _run(
        self,
        X: object,
        epochs: int,
        dirty: int,
        scrub_iv: int,
        tier: int,
        mode: int,
        threads: int,
        kseed_a: int,
        kseed_b: int,
    ) -> GF256RSResult:
        N, K = X.shape
        res = GF256RSResult()
        rc = self.lib.gno_v103_run_5d_gf256_rs(
            N,
            K,
            epochs,
            dirty,
            scrub_iv,
            tier,
            mode,
            threads,
            kseed_a,
            kseed_b,
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.byref(res),
        )
        self.assertEqual(rc, 0, f"C engine returned error rc={rc}")
        return res

    def test_part_a_162_matrix_invariants(self) -> None:
        csv_path = V103_DIR / "gf256-rs-equivalence-v103.csv"
        self.assertTrue(csv_path.exists(), "Missing Part A CSV")
        with csv_path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 162, "Expected 18 modes x 9 tiers = 162 rows")

        by_key = {(int(r["tier_id"]), int(r["fault_mode_id"])): r for r in rows}

        # Clean mode 0: 100% oracle match across all 9 tiers
        for t in range(9):
            r = by_key[(t, 0)]
            self.assertEqual(int(r["oracle_match"]), 1, f"tier {t} clean oracle mismatch")
            self.assertEqual(int(r["silent_corruption"]), 0)

        # Mode 15 (8-word 4D octagon): v10.2 fails; v10.3 T5..T8 repair 8/8 via GF(2^8)
        r102_m15 = by_key[(4, 15)]
        self.assertEqual(int(r102_m15["faults_repaired"]), 0)
        self.assertEqual(int(r102_m15["oracle_match"]), 0)
        self.assertEqual(int(r102_m15["silent_corruption"]), 0)
        for t in (5, 6, 7, 8):
            r = by_key[(t, 15)]
            self.assertEqual(int(r["faults_repaired"]), 8, f"tier {t} mode 15")
            self.assertEqual(int(r["uncorrectable_detected"]), 0)
            self.assertEqual(int(r["gf256_solves"]), 1)
            self.assertEqual(int(r["oracle_match"]), 1)
            self.assertEqual(int(r["silent_corruption"]), 0)

        # Mode 16 (16-word 4x4 dense tile): v10.2 fails; v10.3 T5..T8 repair 16/16 via GF(2^8)
        r102_m16 = by_key[(4, 16)]
        self.assertEqual(int(r102_m16["faults_repaired"]), 0)
        self.assertEqual(int(r102_m16["oracle_match"]), 0)
        self.assertEqual(int(r102_m16["silent_corruption"]), 0)
        for t in (5, 6, 7, 8):
            r = by_key[(t, 16)]
            self.assertEqual(int(r["faults_repaired"]), 16, f"tier {t} mode 16")
            self.assertEqual(int(r["uncorrectable_detected"]), 0)
            self.assertEqual(int(r["gf256_solves"]), 1)
            self.assertEqual(int(r["oracle_match"]), 1)
            self.assertEqual(int(r["silent_corruption"]), 0)

        # Mode 17 (20-word 5x4 rank-deficient 5D kernel): strictly rejected with 0 silent corruption
        for t in (5, 6, 7, 8):
            r = by_key[(t, 17)]
            self.assertEqual(int(r["faults_repaired"]), 0)
            self.assertGreaterEqual(int(r["uncorrectable_detected"]), 1)
            self.assertEqual(int(r["gf256_solves"]), 0)
            self.assertEqual(int(r["silent_corruption"]), 0)

        # All 122-bit tiers (1..8) must have 0 silent corruption across ALL 18 modes
        for t in range(1, 9):
            for m in range(18):
                r = by_key[(t, m)]
                self.assertEqual(
                    int(r["silent_corruption"]),
                    0,
                    f"Silent corruption on tier={t} mode={m}",
                )

    def test_16_random_key_fuzz_modes_15_16_17_and_adversarial(self) -> None:
        X = make_init_state(64, 128, 10301)
        oracle_dig = python_exact_oracle_digest(X, 16, 8)
        for idx in range(16):
            ka = 0x100003 + idx * 9973
            kb = 0x900007 + idx * 12347

            # Mode 15: 8-word octagon repaired bit-exact
            r15 = self._run(X, 16, 8, 4, 6, 15, 1, ka, kb)
            self.assertEqual(r15.output_digest, oracle_dig)
            self.assertEqual(r15.faults_repaired, 8)
            self.assertEqual(r15.gf256_solves, 1)
            self.assertEqual(r15.uncorrectable_detected, 0)

            # Mode 16: 16-word 4x4 dense tile repaired bit-exact
            r16 = self._run(X, 16, 8, 4, 6, 16, 1, ka, kb)
            self.assertEqual(r16.output_digest, oracle_dig)
            self.assertEqual(r16.faults_repaired, 16)
            self.assertEqual(r16.gf256_solves, 1)
            self.assertEqual(r16.uncorrectable_detected, 0)

            # Mode 17: 20-word 5x4 rank-deficient kernel strictly rejected
            r17 = self._run(X, 16, 8, 4, 6, 17, 1, ka, kb)
            self.assertEqual(r17.faults_repaired, 0)
            self.assertGreaterEqual(r17.uncorrectable_detected, 1)
            self.assertEqual(r17.gf256_solves, 0)

            # Adversarial modes 10, 11, 12: detected with 0 silent bypass
            for adv in (10, 11, 12):
                ra = self._run(X, 16, 8, 4, 6, adv, 1, ka, kb)
                self.assertGreaterEqual(ra.uncorrectable_detected, 1, f"adv={adv} key={idx}")

    def test_non_multiple_of_8_tail_shapes(self) -> None:
        for N, K, seed in ((19, 27, 10311), (37, 53, 10312)):
            X = make_init_state(N, K, seed)
            oracle_dig = python_exact_oracle_digest(X, 8, 4)
            for mode, exp_rep in ((0, 0), (15, 8), (16, 16)):
                for tier, thr in ((5, 1), (6, 1), (7, 2)):
                    res = self._run(X, 8, 4, 4, tier, mode, thr, 50001, 60001)
                    self.assertEqual(
                        res.output_digest,
                        oracle_dig,
                        f"Tail shape {N}x{K} mode={mode} tier={tier} oracle mismatch",
                    )
                    self.assertEqual(res.faults_repaired, exp_rep)
                    self.assertEqual(res.uncorrectable_detected, 0)

    def test_auto_omp_v2_thread_selection_4mb_vs_16mb(self) -> None:
        X4 = make_init_state(512, 1024, 10302)
        r4_s8 = self._run(X4, 8, 16, 8, 7, 0, 2, 10302, 20302)
        r4_s1 = self._run(X4, 8, 16, 1, 7, 0, 2, 10302, 20302)
        self.assertEqual(r4_s8.threads_used, 1, "4 MB s8 should use 1 thread")
        self.assertEqual(r4_s1.threads_used, 1, "4 MB s1 should use 1 thread")

        X16 = make_init_state(2048, 1024, 10303)
        r16_s8 = self._run(X16, 8, 16, 8, 7, 0, 2, 10303, 20303)
        r16_s1 = self._run(X16, 4, 16, 1, 7, 0, 2, 10303, 20303)
        self.assertGreaterEqual(r16_s8.threads_used, 1)
        self.assertEqual(r16_s1.threads_used, 1, "16 MB s1 should stay 1 thread under AUTO-OMP-v2")

    def test_80word_mixed_5d_octagon_tile_storm_4mb(self) -> None:
        X4 = make_init_state(512, 1024, 10302)
        clean = self._run(X4, 64, 16, 8, 6, 0, 1, 10302, 20302)
        storm = self._run(X4, 64, 16, 8, 8, 18, 2, 10302, 20302)
        self.assertEqual(storm.output_digest, clean.output_digest)
        self.assertEqual(storm.faults_repaired, 80)
        self.assertEqual(storm.uncorrectable_detected, 0)
        self.assertEqual(storm.gf2_solves, 2)
        self.assertEqual(storm.gf256_solves, 4)

    def test_roofline_csv_and_cuda_honesty_markers(self) -> None:
        roof_csv = V103_DIR / "gf256-rs-roofline-v103.csv"
        self.assertTrue(roof_csv.exists())
        with roof_csv.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 72)
        for r in rows:
            self.assertEqual(int(r["is_measured_gpu"]), 0)
            self.assertEqual(r["physical_gpu_ready"], "false")
        v103_burst = [
            r for r in rows
            if r["architecture"] == "v103_aosoa_5d_gf256_rs_adaptive_S8_S1"
            and r["regime"] == "mixed_5d_octagon_tile_burst"
        ]
        self.assertEqual(len(v103_burst), 6)
        for r in v103_burst:
            self.assertEqual(int(r["bursts_repaired"]), 8)
            self.assertEqual(int(r["rollbacks_64ep"]), 0)

        cu_text = (V103_DIR / "gno_v103_cuda_5d_helpers.cuh").read_text() + (V103_DIR / "gno_v103_cuda_5d_gf256_rs.cu").read_text()
        self.assertIn("GNO_IS_MEASURED_GPU = 0", cu_text)
        self.assertIn("GNO_PHYSICAL_GPU_READY = false", cu_text)


if __name__ == "__main__":
    unittest.main()
