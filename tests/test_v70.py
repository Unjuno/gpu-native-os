"""Fast unit, bit-exactness, telemetry gating, Invariant (m) Huber-IRLS & CLI smoke tests for v7.0 (GNO-ROBUST16)."""
import os
import subprocess
import sys
import tempfile
import unittest

from experiments.v70.experiment import (
    BASE_ROBUST16_CFG,
    COMMTSPhysOptimizerV70,
    DOMAINS_V70,
    EQUAL_OP_BUDGET,
    PHI_PHYS_DIM_V70,
    PSI_PHYS_DIM_V70,
    TRAIN_N_OPS,
    _encode_phi_phys_v70,
)
from experiments.v70.formal_verify import verify_v70_dense_hot_recfast_and_huber_irls
from experiments.v70.runtime import (
    DEFAULT_GT_CONFIG,
    GnoV70NativeKernel,
    MODE_MAP,
    emit_v70_cuda_megakernel,
    eval_robust16_python_oracle,
)


class TestGnoV70Robust16(unittest.TestCase):
    def setUp(self) -> None:
        self.posix_mode = "v70_posix" if "v70_posix" in MODE_MAP else "posix_pipe_criu"

    def test_bit_exact_v70(self) -> None:
        self.assertEqual(len(DOMAINS_V70), 25)
        self.assertEqual(DEFAULT_GT_CONFIG["dense_hot_spec_mode"], 1)
        self.assertEqual(DEFAULT_GT_CONFIG["rec_fast_opt_mode"], 1)
        self.assertEqual(BASE_ROBUST16_CFG["dense_hot_spec_mode"], 1)
        self.assertEqual(BASE_ROBUST16_CFG["rec_fast_opt_mode"], 1)

        k = GnoV70NativeKernel()
        try:
            for regime in (0, 1, 2):
                oracle = eval_robust16_python_oracle(n_ops=9_600, regime=regime, seed=3301)
                rp = k.run_gt_bench(mode=self.posix_mode, workers=1, n_ops=9_600, regime=regime, seed=3301)
                self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
                self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])
                self.assertEqual(rp["fault_cnt"], oracle["fault_cnt"])
                self.assertEqual(rp["cap_fault_cnt"], oracle["cap_fault_cnt"])

                for mode, bpol in (
                    ("v70_gt_b4", 0),
                    ("v70_gt_b8", 1),
                    ("v70_gt_b16", 2),
                    ("v70_gt_adapt", 3),
                ):
                    for dh in (0, 1):
                        for rf in (0, 1):
                            r = k.run_gt_bench(
                                mode=mode,
                                workers=2,
                                n_ops=9_600,
                                regime=regime,
                                seed=3301,
                                config={
                                    **BASE_ROBUST16_CFG,
                                    "bucket_policy": bpol,
                                    "dense_hot_spec_mode": dh,
                                    "rec_fast_opt_mode": rf,
                                },
                            )
                            tag = f"{mode} r={regime} dh={dh} rf={rf}"
                            self.assertEqual(r["read_xor_64"], rp["read_xor_64"], f"{tag} read_xor")
                            self.assertEqual(r["ipc_xor_64"], rp["ipc_xor_64"], f"{tag} ipc_xor")
                            self.assertEqual(r["recovered_xor_64"], rp["recovered_xor_64"], f"{tag} rec_xor")
                            self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                            self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
        finally:
            k.close()

    def test_telemetry_gating_v70(self) -> None:
        k = GnoV70NativeKernel()
        try:
            for regime in (0, 1, 2):
                for dh in (0, 1):
                    for rf in (0, 1):
                        r = k.run_gt_bench(
                            mode="v70_gt_b16",
                            workers=2,
                            n_ops=9_600,
                            regime=regime,
                            seed=3301,
                            config=dict(BASE_ROBUST16_CFG, dense_hot_spec_mode=dh, rec_fast_opt_mode=rf),
                        )
                        tag = f"r={regime} dh={dh} rf={rf}"
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0, f"{tag} zero_copy")
                        self.assertEqual(r["ckpt_alloc_calls"], 0, f"{tag} zero_alloc")
                        self.assertLessEqual(r["slab_hwm_max_bytes"], 131_072, f"{tag} hwm")

                        if dh == 0:
                            self.assertEqual(r["dense_hot_spec_batches"], 0, f"{tag} dh_off")
                        elif regime in (0, 2):
                            self.assertGreater(r["dense_hot_spec_batches"], 0, f"{tag} dh_on")

                        if rf == 0:
                            self.assertEqual(r["rec_branchless_commits"], 0, f"{tag} rbc_off")
                            self.assertEqual(r["rec_dense_rev_skips"], 0, f"{tag} rds_off")
                            self.assertEqual(r["rec_ver_dense_free_blks"], 0, f"{tag} rdf_off")
                        else:
                            if regime in (0, 1):
                                self.assertGreater(r["rec_branchless_commits"], 0, f"{tag} rbc_on")
                            if regime in (0, 2):
                                self.assertGreater(r["rec_dense_rev_skips"], 0, f"{tag} rdrs_on")
                            self.assertGreaterEqual(r["rec_dense_rev_skips"], 0, f"{tag} rds_on")
                            if regime in (0, 1):
                                self.assertGreater(r["rec_ver_dense_free_blks"], 0, f"{tag} rdf_on")
        finally:
            k.close()

    def test_formal_invariant_m_and_huber_irls_v70(self) -> None:
        rep = verify_v70_dense_hot_recfast_and_huber_irls()
        self.assertEqual(rep["sequences_checked"], 5_000)
        self.assertTrue(rep["rev_skip_neg_control_caught"])
        self.assertEqual(rep["live_v70_diff_checks"], 36)
        self.assertLessEqual(rep["max_kg_hwm_bytes"], 131_072)
        self.assertGreater(rep["total_dense_hot_spec_batches_on"], 0)
        self.assertGreater(rep["total_rec_branchless_commits_on"], 0)
        self.assertGreater(rep["total_rec_ver_dense_free_blks_on"], 0)

        # Huber-IRLS stability & outlier-rejection proof checks
        self.assertEqual(rep["huber_mm_matrices_checked"], 20)
        self.assertLessEqual(rep["huber_max_iters"], 25)
        self.assertLess(rep["huber_w_spike_10x"], 0.15)
        self.assertLess(rep["huber_w_spike_100x"], 0.08)
        self.assertGreaterEqual(rep["huber_drift_ratio_10x"], 3.0)
        self.assertGreaterEqual(rep["huber_drift_ratio_100x"], 3.0)
        self.assertLess(rep["huber_plateau_10x_100x"], 0.05)
        self.assertEqual(rep["huber_recovery_1spike_10"], 10)
        self.assertEqual(rep["huber_recovery_2spike_10"], 10)
        self.assertEqual(rep["eb_unweighted_neg_control_drops_10"], 10)

        # Basis dimensions & equal-op budget checks
        self.assertEqual(PHI_PHYS_DIM_V70, 17)
        self.assertEqual(PSI_PHYS_DIM_V70, 19)
        self.assertEqual(len(_encode_phi_phys_v70(BASE_ROBUST16_CFG)), 17)
        pool = [dict(BASE_ROBUST16_CFG), dict(BASE_ROBUST16_CFG, load_factor_pct=55)]
        opt_phys = COMMTSPhysOptimizerV70(pool, BASE_ROBUST16_CFG, seed=1)
        self.assertEqual(opt_phys.d, 19)
        self.assertEqual(EQUAL_OP_BUDGET, 460_800)
        self.assertEqual(TRAIN_N_OPS % 960, 0)
        self.assertEqual((8 * 3 + 2 * 3) * TRAIN_N_OPS, EQUAL_OP_BUDGET)
        self.assertEqual(30 * TRAIN_N_OPS, EQUAL_OP_BUDGET)
        self.assertEqual(10 * 3 * TRAIN_N_OPS, EQUAL_OP_BUDGET)

    def test_cli_smoke_v70(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cu_path = os.path.join(tmpdir, "gno_v70_robust16_megakernel.cu")
            sha = emit_v70_cuda_megakernel(cu_path)
            self.assertEqual(len(sha), 12)
            self.assertTrue(os.path.exists(cu_path))
            with open(cu_path, encoding="utf-8") as f:
                content = f.read()
            self.assertGreater(len(content), 200)
            self.assertIn("__global__", content)

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(
            [sys.executable, "-m", "experiments.v70.cli"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"CLI failed: stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertTrue(len(proc.stdout.strip()) > 0, "CLI produced empty stdout")


if __name__ == "__main__":
    unittest.main()
