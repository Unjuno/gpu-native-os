"""Fast unit, oracle parity, telemetry/fastpath coverage, Adaptive Paired-Delta equal-op budget, CUDA blueprint & Invariant (p) tests for v7.3 (GNO-SIMT16)."""
import math
import os
import tempfile
import unittest

import numpy as np

from experiments.v73.experiment import (
    BASE_SIMT16_CFG,
    COMMTSPhysOptimizerV73,
    DOMAINS_V73,
    EQUAL_OP_BUDGET,
    PDELTA_FRONTIER_V73,
    PHI_PHYS_DIM_V73,
    PHI_PHYS_NAMES_V73,
    PSI_PHYS_DIM_V73,
    TAU_SPIKE_DEFAULT,
    TRAIN_HALF_N_OPS,
    TRAIN_N_OPS,
    _agg_same_arm_robust,
    _cfg_key,
    _encode_phi_phys_v73,
    _generate_pdelta_neighbors_v73,
    _robust_arm_score_3r,
    _select_pdelta_knobs_v73,
)
from experiments.v73.formal_verify import verify_simt_pred_dense_and_rec_pf_all_v73
from experiments.v73.runtime import (
    DEFAULT_GT_CONFIG,
    GnoV73NativeKernel,
    MODE_MAP,
    emit_v73_cuda_megakernel,
    eval_simt16_python_oracle,
)


class TestGnoV73Simt16(unittest.TestCase):
    def setUp(self) -> None:
        self.posix_mode = "v73_posix" if "v73_posix" in MODE_MAP else "posix_pipe_criu"

    def test_v73_oracle_and_ablation_parity(self) -> None:
        self.assertEqual(len(DOMAINS_V73), 31)
        self.assertEqual(len(DEFAULT_GT_CONFIG), 31)
        self.assertEqual(DEFAULT_GT_CONFIG["pred_dense_exec_mode"], 1)
        self.assertEqual(DEFAULT_GT_CONFIG["rec_pf_val_all_mode"], 1)
        self.assertEqual(BASE_SIMT16_CFG["pred_dense_exec_mode"], 1)
        self.assertEqual(BASE_SIMT16_CFG["rec_pf_val_all_mode"], 1)

        k = GnoV73NativeKernel()
        try:
            for regime in (0, 1, 2):
                oracle = eval_simt16_python_oracle(n_ops=9_600, regime=regime, seed=3601)
                rp = k.run_gt_bench(mode=self.posix_mode, workers=1, n_ops=9_600, regime=regime, seed=3601)
                self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
                self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])
                self.assertEqual(rp["fault_cnt"], oracle["fault_cnt"])
                self.assertEqual(rp["cap_fault_cnt"], oracle["cap_fault_cnt"])

                ref_written = None
                for pd_mode in (0, 1):
                    for rv_mode in (0, 1):
                        r = k.run_gt_bench(
                            mode="v73_gt_b16",
                            workers=2,
                            n_ops=9_600,
                            regime=regime,
                            seed=3601,
                            config=dict(
                                BASE_SIMT16_CFG,
                                pred_dense_exec_mode=pd_mode,
                                rec_pf_val_all_mode=rv_mode,
                            ),
                        )
                        tag = f"r={regime} pd={pd_mode} rv={rv_mode}"
                        self.assertEqual(r["read_xor_64"], rp["read_xor_64"], f"{tag} read_xor")
                        self.assertEqual(r["ipc_xor_64"], rp["ipc_xor_64"], f"{tag} ipc_xor")
                        self.assertEqual(r["recovered_xor_64"], rp["recovered_xor_64"], f"{tag} rec_xor")
                        self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                        self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
                        if ref_written is None:
                            ref_written = r["written_bytes"]
                        else:
                            self.assertEqual(r["written_bytes"], ref_written, f"{tag} written_bytes")
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0, f"{tag} zero_copy")
                        self.assertEqual(r["ckpt_alloc_calls"], 0, f"{tag} zero_alloc")
                        self.assertLessEqual(r["slab_hwm_max_bytes"], 131_072, f"{tag} hwm")
        finally:
            k.close()

    def test_v73_telemetry_and_fastpath_coverage(self) -> None:
        k = GnoV73NativeKernel()
        try:
            for regime in (0, 1, 2):
                r_off = k.run_gt_bench(
                    mode="v73_gt_b16",
                    workers=2,
                    n_ops=9_600,
                    regime=regime,
                    seed=3601,
                    config=dict(BASE_SIMT16_CFG, pred_dense_exec_mode=0, rec_pf_val_all_mode=0),
                )
                self.assertEqual(r_off["hash_fallback_dispatches"], 0)
                self.assertEqual(r_off["pred_dense_ops"], 0)
                self.assertEqual(r_off["rec_pf_older_val_lines"], 0)

                r_on = k.run_gt_bench(
                    mode="v73_gt_b16",
                    workers=2,
                    n_ops=9_600,
                    regime=regime,
                    seed=3601,
                    config=dict(BASE_SIMT16_CFG, pred_dense_exec_mode=1, rec_pf_val_all_mode=1),
                )
                self.assertEqual(r_on["hash_fallback_dispatches"], 0)
                if regime in (0, 2):
                    self.assertGreater(r_on["pred_dense_ops"], 0)

            # High-scale massive_sparse (regime=1, n_ops=48,000) parity & telemetry check
            r48_off = k.run_gt_bench(
                mode="v73_gt_b16",
                workers=2,
                n_ops=48_000,
                regime=1,
                seed=3601,
                config=dict(BASE_SIMT16_CFG, pred_dense_exec_mode=0, rec_pf_val_all_mode=0),
            )
            r48_on = k.run_gt_bench(
                mode="v73_gt_b16",
                workers=2,
                n_ops=48_000,
                regime=1,
                seed=3601,
                config=dict(BASE_SIMT16_CFG, pred_dense_exec_mode=1, rec_pf_val_all_mode=1),
            )
            self.assertEqual(r48_on["read_xor_64"], r48_off["read_xor_64"])
            self.assertEqual(r48_on["ipc_xor_64"], r48_off["ipc_xor_64"])
            self.assertEqual(r48_on["recovered_xor_64"], r48_off["recovered_xor_64"])
            self.assertEqual(r48_on["written_bytes"], r48_off["written_bytes"])
            self.assertEqual(r48_on["hash_fallback_dispatches"], 0)
            self.assertEqual(r48_off["pred_dense_ops"], 0)
            self.assertEqual(r48_off["rec_pf_older_val_lines"], 0)
            self.assertGreater(r48_on["rec_pf_older_val_lines"], 0)
        finally:
            k.close()

    def test_v73_adaptive_pdelta_equal_op_budget_and_helpers(self) -> None:
        self.assertEqual(PHI_PHYS_DIM_V73, 24)
        self.assertEqual(PSI_PHYS_DIM_V73, 26)
        self.assertEqual(len(PHI_PHYS_NAMES_V73), 24)
        self.assertEqual(len(_encode_phi_phys_v73(BASE_SIMT16_CFG)), 24)
        self.assertEqual(
            PDELTA_FRONTIER_V73,
            (
                "pred_dense_exec_mode",
                "rec_pf_val_all_mode",
                "lazy_dense_bm_mode",
                "epoch_slot_bm_mode",
                "dense_ptr_mode",
                "rec_pf_decoupled_mode",
            ),
        )

        pool = [dict(BASE_SIMT16_CFG), dict(BASE_SIMT16_CFG, load_factor_pct=55)]
        opt_phys = COMMTSPhysOptimizerV73(pool, BASE_SIMT16_CFG, seed=1)
        self.assertEqual(opt_phys.d, 26)

        # Equal-op budget verification across all 4 methods
        self.assertEqual(EQUAL_OP_BUDGET, 460_800)
        self.assertEqual(TRAIN_N_OPS % 960, 0)
        self.assertEqual(TRAIN_HALF_N_OPS % 960, 0)
        self.assertEqual(
            6 * 3 * TRAIN_N_OPS + 4 * 3 * TRAIN_HALF_N_OPS + 2 * 3 * TRAIN_N_OPS,
            EQUAL_OP_BUDGET,
        )
        self.assertEqual((8 * 3 + 2 * 3) * TRAIN_N_OPS, EQUAL_OP_BUDGET)
        self.assertEqual((6 * 3 + 12) * TRAIN_N_OPS, EQUAL_OP_BUDGET)
        self.assertEqual(10 * 3 * TRAIN_N_OPS, EQUAL_OP_BUDGET)

        # Adaptive Ridge-Leverage selector: tie-breaking favors frontier order
        X_zero = np.asarray([_encode_phi_phys_v73(BASE_SIMT16_CFG)], dtype=np.float64)
        Y_zero = np.zeros((1, 3), dtype=np.float64)
        knobs_tie = _select_pdelta_knobs_v73(X_zero, Y_zero, PHI_PHYS_NAMES_V73)
        self.assertEqual(knobs_tie, PDELTA_FRONTIER_V73[:4])

        # Adaptive Ridge-Leverage selector: strong signal on dense_ptr_mode & rec_pf_decoupled_mode
        synth_cfgs = [
            dict(BASE_SIMT16_CFG),
            dict(BASE_SIMT16_CFG, dense_ptr_mode=0),
            dict(BASE_SIMT16_CFG, rec_pf_decoupled_mode=2),
            dict(BASE_SIMT16_CFG, dense_ptr_mode=0, rec_pf_decoupled_mode=0),
        ]
        X_s = np.asarray([_encode_phi_phys_v73(c) for c in synth_cfgs], dtype=np.float64)
        Y_s = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.5, 1.5, 1.5],
                [1.2, 1.2, 1.2],
                [2.5, 2.5, 2.5],
            ],
            dtype=np.float64,
        )
        knobs_sel = _select_pdelta_knobs_v73(X_s, Y_s, PHI_PHYS_NAMES_V73, frontier=PDELTA_FRONTIER_V73, k_knobs=4)
        self.assertEqual(len(knobs_sel), 4)
        self.assertEqual(len(set(knobs_sel)), 4)
        self.assertTrue(set(knobs_sel).issubset(set(PDELTA_FRONTIER_V73)))
        self.assertIn("dense_ptr_mode", knobs_sel)
        self.assertIn("rec_pf_decoupled_mode", knobs_sel)

        # 4-knob 1-flip Paired-Delta neighbor coverage + deduplication
        nbs = _generate_pdelta_neighbors_v73(
            BASE_SIMT16_CFG,
            seen_keys={_cfg_key(BASE_SIMT16_CFG)},
            knobs=knobs_sel,
            k_target=4,
        )
        self.assertEqual(len(nbs), 4)
        covered = set()
        for nb in nbs:
            diffs = [k for k in BASE_SIMT16_CFG if nb[k] != BASE_SIMT16_CFG[k]]
            self.assertEqual(len(diffs), 1)
            covered.add(diffs[0])
        self.assertEqual(covered, set(knobs_sel))

        # Spike-robust helpers reject 10x CFS outliers
        self.assertAlmostEqual(_agg_same_arm_robust(0.05 + math.log(10.0), 0.04, tau_spike=TAU_SPIKE_DEFAULT), 0.04)
        self.assertAlmostEqual(_agg_same_arm_robust(0.04, 0.05 + math.log(10.0), tau_spike=TAU_SPIKE_DEFAULT), 0.04)
        self.assertAlmostEqual(_robust_arm_score_3r([0.02, 0.04, 0.04 + math.log(10.0)]), 0.04 + 0.25 * (0.10 / 3.0), places=6)

    def test_v73_cuda_blueprint_and_formal_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cu_path = os.path.join(tmpdir, "gno_v73_simt16_megakernel.cu")
            sha = emit_v73_cuda_megakernel(cu_path)
            self.assertEqual(len(sha), 12)
            self.assertTrue(os.path.exists(cu_path))
            with open(cu_path, encoding="utf-8") as f:
                content = f.read()
            self.assertGreater(len(content), 200)
            self.assertIn("__global__", content)

        rep = verify_simt_pred_dense_and_rec_pf_all_v73()
        self.assertEqual(rep["sequences_checked"], 5_000)
        self.assertEqual(rep["neg_controls_caught"], 3)
        self.assertEqual(rep["live_v73_9600_checks"], 24)
        self.assertEqual(rep["live_v73_48k_checks"], 2)
        self.assertEqual(rep["live_v73_diff_checks"], 26)
        self.assertLessEqual(rep["max_kg_hwm_bytes"], 131_072)
        self.assertGreater(rep["total_pred_dense_ops_on"], 0)
        self.assertGreater(rep["total_rec_pf_older_val_lines_on"], 0)
        self.assertEqual(rep["pdelta_seeds_checked"], 20)
        self.assertEqual(rep["pdelta_budget_ops"], 460_800)
        self.assertEqual(rep["pdelta_knobs_valid_20"], 20)
        self.assertTrue(rep["pdelta_tie_break_ok"])
        self.assertEqual(rep["pdelta_monotone_20"], 20)
        self.assertEqual(rep["pdelta_clean_recovery_20"], 20)
        self.assertEqual(rep["pdelta_1spike_recovery_20"], 20)


if __name__ == "__main__":
    unittest.main()
