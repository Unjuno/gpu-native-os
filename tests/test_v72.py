"""Fast unit, oracle parity, telemetry/fastpath coverage, Paired-Delta equal-op budget, CUDA blueprint & Invariant (o) tests for v7.2 (GNO-LAZYBM16)."""
import inspect
import math
import os
import tempfile
import unittest

from experiments.v72.experiment import (
    BASE_LAZYBM16_CFG,
    COMMTSPhysOptimizerV72,
    DOMAINS_V72,
    EQUAL_OP_BUDGET,
    PDELTA_KNOBS,
    PHI_PHYS_DIM_V72,
    PSI_PHYS_DIM_V72,
    TAU_SPIKE_DEFAULT,
    TRAIN_HALF_N_OPS,
    TRAIN_N_OPS,
    _agg_same_arm_robust,
    _cfg_key,
    _encode_phi_phys_v72,
    _generate_pdelta_neighbors_v72,
    _robust_arm_score_3r,
)
from experiments.v72.formal_verify import verify_lazy_dense_bm_and_epoch_bm_v72
from experiments.v72.runtime import (
    DEFAULT_GT_CONFIG,
    GnoV72NativeKernel,
    MODE_MAP,
    emit_v72_cuda_megakernel,
    eval_lazybm16_python_oracle,
)


class TestGnoV72LazyBm16(unittest.TestCase):
    def setUp(self) -> None:
        self.posix_mode = "v72_posix" if "v72_posix" in MODE_MAP else "posix_pipe_criu"

    def test_v72_oracle_and_ablation_parity(self) -> None:
        self.assertEqual(len(DOMAINS_V72), 29)
        self.assertEqual(len(DEFAULT_GT_CONFIG), 29)
        self.assertEqual(DEFAULT_GT_CONFIG["lazy_dense_bm_mode"], 1)
        self.assertEqual(DEFAULT_GT_CONFIG["epoch_slot_bm_mode"], 1)
        self.assertEqual(BASE_LAZYBM16_CFG["lazy_dense_bm_mode"], 1)
        self.assertEqual(BASE_LAZYBM16_CFG["epoch_slot_bm_mode"], 1)

        k = GnoV72NativeKernel()
        try:
            for regime in (0, 1, 2):
                oracle = eval_lazybm16_python_oracle(n_ops=9_600, regime=regime, seed=3501)
                rp = k.run_gt_bench(mode=self.posix_mode, workers=1, n_ops=9_600, regime=regime, seed=3501)
                self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
                self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])
                self.assertEqual(rp["fault_cnt"], oracle["fault_cnt"])
                self.assertEqual(rp["cap_fault_cnt"], oracle["cap_fault_cnt"])

                ref_written = None
                for lbm in (0, 1):
                    for ebm in (0, 1):
                        r = k.run_gt_bench(
                            mode="v72_gt_b16",
                            workers=2,
                            n_ops=9_600,
                            regime=regime,
                            seed=3501,
                            config=dict(BASE_LAZYBM16_CFG, lazy_dense_bm_mode=lbm, epoch_slot_bm_mode=ebm),
                        )
                        tag = f"r={regime} lbm={lbm} ebm={ebm}"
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

    def test_v72_telemetry_and_fastpath_coverage(self) -> None:
        k = GnoV72NativeKernel()
        try:
            for regime in (0, 1, 2):
                r_off = k.run_gt_bench(
                    mode="v72_gt_b16",
                    workers=2,
                    n_ops=9_600,
                    regime=regime,
                    seed=3501,
                    config=dict(BASE_LAZYBM16_CFG, lazy_dense_bm_mode=0, epoch_slot_bm_mode=0),
                )
                self.assertEqual(r_off["hash_fallback_dispatches"], 0)
                self.assertEqual(r_off["dense_lazy_writes"], 0)
                self.assertEqual(r_off["epoch_bm_marks"], 0)
                self.assertEqual(r_off["epoch_bm_sparse_clears"], 0)

                r_on = k.run_gt_bench(
                    mode="v72_gt_b16",
                    workers=2,
                    n_ops=9_600,
                    regime=regime,
                    seed=3501,
                    config=dict(BASE_LAZYBM16_CFG, lazy_dense_bm_mode=1, epoch_slot_bm_mode=1),
                )
                self.assertEqual(r_on["hash_fallback_dispatches"], 0)
                self.assertEqual(r_on["dense_lazy_writes"], r_on["dense_ptr_writes"])
                self.assertEqual(r_on["dense_ptr_epoch_misses"], 0)
                self.assertGreater(r_on["epoch_bm_marks"], 0)
                self.assertIn("dense_meta_syncs", r_on)
                self.assertIn("epoch_bm_sparse_clears", r_on)

            # High-scale massive_sparse (regime=1, n_ops=48,000) parity & telemetry check
            r48_off = k.run_gt_bench(
                mode="v72_gt_b16",
                workers=2,
                n_ops=48_000,
                regime=1,
                seed=3501,
                config=dict(BASE_LAZYBM16_CFG, lazy_dense_bm_mode=0, epoch_slot_bm_mode=0),
            )
            r48_on = k.run_gt_bench(
                mode="v72_gt_b16",
                workers=2,
                n_ops=48_000,
                regime=1,
                seed=3501,
                config=dict(BASE_LAZYBM16_CFG, lazy_dense_bm_mode=1, epoch_slot_bm_mode=1),
            )
            self.assertEqual(r48_on["read_xor_64"], r48_off["read_xor_64"])
            self.assertEqual(r48_on["ipc_xor_64"], r48_off["ipc_xor_64"])
            self.assertEqual(r48_on["recovered_xor_64"], r48_off["recovered_xor_64"])
            self.assertEqual(r48_on["written_bytes"], r48_off["written_bytes"])
            self.assertEqual(r48_on["hash_fallback_dispatches"], 0)
            self.assertEqual(r48_on["dense_lazy_writes"], r48_on["dense_ptr_writes"])
            self.assertEqual(r48_on["dense_ptr_epoch_misses"], 0)
            self.assertGreater(r48_on["epoch_bm_marks"], 0)
        finally:
            k.close()

    def test_v72_pdelta_equal_op_budget_and_helpers(self) -> None:
        self.assertEqual(PHI_PHYS_DIM_V72, 22)
        self.assertEqual(PSI_PHYS_DIM_V72, 24)
        self.assertEqual(len(_encode_phi_phys_v72(BASE_LAZYBM16_CFG)), 22)
        self.assertEqual(
            PDELTA_KNOBS,
            ("lazy_dense_bm_mode", "epoch_slot_bm_mode", "dense_ptr_mode", "rec_pf_decoupled_mode"),
        )

        pool = [dict(BASE_LAZYBM16_CFG), dict(BASE_LAZYBM16_CFG, load_factor_pct=55)]
        opt_phys = COMMTSPhysOptimizerV72(pool, BASE_LAZYBM16_CFG, seed=1)
        self.assertEqual(opt_phys.d, 24)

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

        # 4-knob 1-flip Paired-Delta neighbor coverage + deduplication
        nbs = _generate_pdelta_neighbors_v72(
            BASE_LAZYBM16_CFG,
            seen_keys={_cfg_key(BASE_LAZYBM16_CFG)},
            k_target=4,
        )
        self.assertEqual(len(nbs), 4)
        covered = set()
        for nb in nbs:
            diffs = [k for k in BASE_LAZYBM16_CFG if nb[k] != BASE_LAZYBM16_CFG[k]]
            self.assertEqual(len(diffs), 1)
            covered.add(diffs[0])
        self.assertEqual(covered, set(PDELTA_KNOBS))

        # Spike-robust helpers reject 10x CFS outliers
        self.assertAlmostEqual(_agg_same_arm_robust(0.05 + math.log(10.0), 0.04, tau_spike=TAU_SPIKE_DEFAULT), 0.04)
        self.assertAlmostEqual(_agg_same_arm_robust(0.04, 0.05 + math.log(10.0), tau_spike=TAU_SPIKE_DEFAULT), 0.04)
        self.assertAlmostEqual(_robust_arm_score_3r([0.02, 0.04, 0.04 + math.log(10.0)]), 0.04 + 0.25 * (0.10 / 3.0), places=6)

    def test_v72_cuda_blueprint_and_formal_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cu_path = os.path.join(tmpdir, "gno_v72_lazybm16_megakernel.cu")
            sha = emit_v72_cuda_megakernel(cu_path)
            self.assertEqual(len(sha), 12)
            self.assertTrue(os.path.exists(cu_path))
            with open(cu_path, encoding="utf-8") as f:
                content = f.read()
            self.assertGreater(len(content), 200)
            self.assertIn("__global__", content)

        rep = verify_lazy_dense_bm_and_epoch_bm_v72()
        self.assertEqual(rep["sequences_checked"], 5_000)
        self.assertEqual(rep["neg_controls_caught"], 3)
        self.assertEqual(rep["live_v72_9600_checks"], 24)
        self.assertGreaterEqual(rep["live_v72_48k_checks"], 2)
        self.assertLessEqual(rep["max_kg_hwm_bytes"], 131_072)
        self.assertGreater(rep["total_epoch_bm_marks_on"], 0)
        self.assertEqual(rep["pdelta_seeds_checked"], 20)
        self.assertEqual(rep["pdelta_budget_ops"], 460_800)
        self.assertTrue(rep["pdelta_knob_coverage_ok"])
        self.assertEqual(rep["pdelta_monotone_20"], 20)
        self.assertEqual(rep["pdelta_clean_recovery_20"], 20)
        self.assertEqual(rep["pdelta_1spike_recovery_20"], 20)


if __name__ == "__main__":
    unittest.main()
