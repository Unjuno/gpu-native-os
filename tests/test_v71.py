"""Fast unit, bit-exactness, telemetry gating, CUDA blueprint, CLI/shell & Invariant (n) smoke tests for v7.1 (GNO-DPTR16)."""
import importlib
import inspect
import os
import subprocess
import sys
import tempfile
import unittest

from experiments.v71.experiment import (
    BASE_DPTR16_CFG,
    COMMTSPhysOptimizerV71,
    DOMAINS_V71,
    EQUAL_OP_BUDGET,
    PHI_PHYS_DIM_V71,
    PSI_PHYS_DIM_V71,
    TRAIN_HALF_N_OPS,
    TRAIN_N_OPS,
    _encode_phi_phys_v71,
)
from experiments.v71.formal_verify import verify_v71_dense_ptr_recpf_and_loc_search
from experiments.v71.runtime import (
    DEFAULT_GT_CONFIG,
    GnoV71NativeKernel,
    MODE_MAP,
    emit_v71_cuda_megakernel,
    eval_dptr16_python_oracle,
)


class TestGnoV71Dptr16(unittest.TestCase):
    def setUp(self) -> None:
        self.posix_mode = "v71_posix" if "v71_posix" in MODE_MAP else "posix_pipe_criu"

    def test_bit_exact_and_telemetry_v71(self) -> None:
        self.assertEqual(len(DOMAINS_V71), 27)
        self.assertEqual(DEFAULT_GT_CONFIG["dense_ptr_mode"], 1)
        self.assertEqual(DEFAULT_GT_CONFIG["rec_pf_decoupled_mode"], 1)
        self.assertEqual(BASE_DPTR16_CFG["dense_ptr_mode"], 1)
        self.assertEqual(BASE_DPTR16_CFG["rec_pf_decoupled_mode"], 1)

        k = GnoV71NativeKernel()
        try:
            for regime in (0, 1, 2):
                oracle = eval_dptr16_python_oracle(n_ops=9_600, regime=regime, seed=3301)
                rp = k.run_gt_bench(mode=self.posix_mode, workers=1, n_ops=9_600, regime=regime, seed=3301)
                self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
                self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])
                self.assertEqual(rp["fault_cnt"], oracle["fault_cnt"])
                self.assertEqual(rp["cap_fault_cnt"], oracle["cap_fault_cnt"])

                for rpf in (0, 1, 2):
                    hits_by_dp = {}
                    for dp in (0, 1):
                        r = k.run_gt_bench(
                            mode="v71_gt_b16",
                            workers=2,
                            n_ops=9_600,
                            regime=regime,
                            seed=3301,
                            config=dict(BASE_DPTR16_CFG, dense_ptr_mode=dp, rec_pf_decoupled_mode=rpf),
                        )
                        tag = f"r={regime} dp={dp} rpf={rpf}"
                        self.assertEqual(r["read_xor_64"], rp["read_xor_64"], f"{tag} read_xor")
                        self.assertEqual(r["ipc_xor_64"], rp["ipc_xor_64"], f"{tag} ipc_xor")
                        self.assertEqual(r["recovered_xor_64"], rp["recovered_xor_64"], f"{tag} rec_xor")
                        self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                        self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0, f"{tag} zero_copy")
                        self.assertEqual(r["ckpt_alloc_calls"], 0, f"{tag} zero_alloc")
                        self.assertLessEqual(r["slab_hwm_max_bytes"], 131_072, f"{tag} hwm")

                        hits_by_dp[dp] = r["dense_epoch_fast_hits"]
                        if dp == 0:
                            self.assertEqual(r["dense_ptr_spec_batches"], 0, f"{tag} dp_off")
                        elif regime in (0, 2):
                            self.assertGreater(r["dense_ptr_spec_batches"], 0, f"{tag} dp_on")

                        if rpf == 0:
                            self.assertEqual(r["rec_pf_decoupled_batches"], 0, f"{tag} rpf_off")

                    self.assertEqual(
                        hits_by_dp[0], hits_by_dp[1],
                        f"r={regime} rpf={rpf} dense_epoch_fast_hits parity mismatch",
                    )
            # High-record scale (N=48,000 >= GNO_GT_REC_PF_MIN_RECS) to verify decoupled Phase-A/B prefetch gating
            for regime in (0, 1):
                r0 = k.run_gt_bench(
                    mode="v71_gt_b16", workers=2, n_ops=48_000, regime=regime, seed=3301,
                    config=dict(BASE_DPTR16_CFG, dense_ptr_mode=1, rec_pf_decoupled_mode=0),
                )
                self.assertEqual(r0["rec_pf_decoupled_batches"], 0)
                for rpf in (1, 2):
                    rx = k.run_gt_bench(
                        mode="v71_gt_b16", workers=2, n_ops=48_000, regime=regime, seed=3301,
                        config=dict(BASE_DPTR16_CFG, dense_ptr_mode=1, rec_pf_decoupled_mode=rpf),
                    )
                    self.assertEqual(rx["recovered_xor_64"], r0["recovered_xor_64"])
                    self.assertGreater(rx["rec_pf_decoupled_batches"], 0)
                    self.assertGreater(rx["rec_pf_val_lines"], 0)
        finally:
            k.close()

    def test_cuda_blueprint_v71(self) -> None:
        sig = inspect.signature(emit_v71_cuda_megakernel)
        required = [
            p for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(required) == 0:
            content = emit_v71_cuda_megakernel()
            self.assertIsInstance(content, str)
            self.assertGreater(len(content), 200)
            self.assertIn("__global__", content)
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                cu_path = os.path.join(tmpdir, "gno_v71_dptr16_megakernel.cu")
                sha = emit_v71_cuda_megakernel(cu_path)
                self.assertEqual(len(sha), 12)
                self.assertTrue(os.path.exists(cu_path))
                with open(cu_path, encoding="utf-8") as f:
                    content = f.read()
                self.assertGreater(len(content), 200)
                self.assertIn("__global__", content)

    def test_cli_and_shell_smoke_v71(self) -> None:
        shell_mod = importlib.import_module("experiments.v71.shell")
        self.assertIsNotNone(shell_mod)

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(
            [sys.executable, "-m", "experiments.v71.cli"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"CLI failed: stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertTrue(len(proc.stdout.strip()) > 0, "CLI produced empty stdout")

    def test_formal_invariant_n_v71(self) -> None:
        rep = verify_v71_dense_ptr_recpf_and_loc_search()
        self.assertEqual(rep["sequences_checked"], 5_000)
        self.assertEqual(rep["neg_controls_caught"], 3)
        self.assertEqual(rep["live_v71_diff_checks"], 40)
        self.assertEqual(rep["dense_epoch_fast_hits_parity_checks"], 18)
        self.assertLessEqual(rep["max_kg_hwm_bytes"], 131_072)
        self.assertGreater(rep["total_dense_ptr_spec_batches_on"], 0)
        self.assertGreater(rep["total_rec_pf_decoupled_batches_on"], 0)

        # Stage-2 coordinate local refinement checks
        self.assertEqual(rep["loc_seeds_checked"], 20)
        self.assertEqual(rep["loc_monotone_20"], 20)
        self.assertEqual(rep["loc_clean_recovery_20"], 20)
        self.assertEqual(rep["loc_1spike_recovery_20"], 20)
        self.assertGreaterEqual(rep["v70_huber_linear_failures_20"], 15)

        # Basis dimensions & equal-op budget checks
        self.assertEqual(PHI_PHYS_DIM_V71, 20)
        self.assertEqual(PSI_PHYS_DIM_V71, 22)
        self.assertEqual(len(_encode_phi_phys_v71(BASE_DPTR16_CFG)), 20)
        pool = [dict(BASE_DPTR16_CFG), dict(BASE_DPTR16_CFG, load_factor_pct=55)]
        opt_phys = COMMTSPhysOptimizerV71(pool, BASE_DPTR16_CFG, seed=1)
        self.assertEqual(opt_phys.d, 22)
        self.assertEqual(EQUAL_OP_BUDGET, 460_800)
        self.assertEqual(TRAIN_N_OPS % 960, 0)
        self.assertEqual(TRAIN_HALF_N_OPS % 960, 0)
        self.assertEqual(8 * 3 * TRAIN_HALF_N_OPS + 8 * 3 * TRAIN_HALF_N_OPS + 2 * 3 * TRAIN_N_OPS, EQUAL_OP_BUDGET)
        self.assertEqual((8 * 3 + 2 * 3) * TRAIN_N_OPS, EQUAL_OP_BUDGET)
        self.assertEqual((6 * 3 + 12) * TRAIN_N_OPS, EQUAL_OP_BUDGET)
        self.assertEqual(10 * 3 * TRAIN_N_OPS, EQUAL_OP_BUDGET)


if __name__ == "__main__":
    unittest.main()
