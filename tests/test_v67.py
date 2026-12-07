"""Unit & invariant test suite for GPU-Native OS v6.7 (`GNO-BATCH16`)."""
import math
import unittest
import numpy as np

from experiments.v67.experiment import (
    ANCHOR_INDICES_V67,
    B_TOTAL_V67,
    PeriodicCVRegimeBanditV67,
    build_pruned_qr_features_v67,
    dopt_warm_start_v67,
    enumerate_pruned_configs_v67,
)
from experiments.v67.runtime import GnoV67NativeKernel, eval_batch16_python_oracle


class TestV67Batch16(unittest.TestCase):
    def tearDown(self) -> None:
        GnoV67NativeKernel().close()

    def test_oracle_bit_exact_all_rw_split_and_rec_pf_modes(self) -> None:
        k67 = GnoV67NativeKernel()
        for reg in (0, 1, 2):
            orc = eval_batch16_python_oracle(n_ops=4096, regime=reg, seed=4201)
            for rws in (0, 1, 2):
                for rpf in (0, 1):
                    r = k67.run_batch16_bench(
                        "v67_batch16_avx512", 2, 4096, reg, 4201,
                        {"bucket_way": 16, "load_factor_pct": 85, "rw_split_mode": rws, "rec_ver_pf_mode": rpf},
                    )
                    self.assertEqual(r["read_xor_64"], orc["read_xor_64"])
                    self.assertEqual(r["ipc_xor_64"], orc["ipc_xor_64"])
                    self.assertEqual(r["recovered_xor_64"], orc["recovered_xor_64"])
                    self.assertEqual(r["fault_cnt"], orc["fault_cnt"])
                    self.assertEqual(r["cap_fault_cnt"], orc["cap_fault_cnt"])

    def test_rw_split_adaptive_gating_and_hazard_free_rate(self) -> None:
        k67 = GnoV67NativeKernel()
        # Warmup flat IPC ring
        k67.run_batch16_bench("v67_batch16_avx512", 2, 46_080, 1, 4201, {"rw_split_mode": 2, "rec_ver_pf_mode": 1})

        # massive_sparse: >= 98% hazard-free batches with vectorized union-read gather active & 0 steady-state mallocs
        r_sp = k67.run_batch16_bench("v67_batch16_avx512", 2, 46_080, 1, 4201, {"rw_split_mode": 2, "rec_ver_pf_mode": 1})
        self.assertGreater(r_sp["rw_split_batches_total"], 0)
        self.assertGreater(r_sp["rw_split_batches_fast"] / r_sp["rw_split_batches_total"], 0.98)
        self.assertGreater(r_sp["rw_split_vec8_reads"], 0)
        self.assertEqual(r_sp["ipc_malloc_calls"], 0)

        # hot_overwrite: adaptive rw_split_mode=2 must bypass split (0 split batches) since use_union == 0
        r_hot = k67.run_batch16_bench("v67_batch16_avx512", 2, 46_080, 2, 4201, {"rw_split_mode": 2, "rec_ver_pf_mode": 1})
        self.assertEqual(r_hot["rw_split_batches_total"], 0)
        self.assertEqual(r_hot["ipc_malloc_calls"], 0)

    def test_periodic_cv_exact_linear_drift_cancellation(self) -> None:
        cfgs = enumerate_pruned_configs_v67()
        self.assertEqual(len(cfgs), 108)
        Phi, meta = build_pruned_qr_features_v67(cfgs)
        self.assertEqual(Phi.shape, (108, 8))
        self.assertLess(meta["orth_err"], 1e-12)
        self.assertAlmostEqual(meta["kappa2"], 1.0, places=6)

        # Synthetic exact linear thermal drift: log(lat) = 8.0 + 0.02 * t - phi(x) @ theta_true
        rng = np.random.default_rng(7)
        theta_true = np.array([0.0, 0.04, -0.02, 0.03, -0.01, 0.02, 0.0, -0.01])
        warm = dopt_warm_start_v67(Phi, rng, k_init=8, lam0=1.0)
        b = PeriodicCVRegimeBanditV67(Phi, rng, warm, anchor_indices=ANCHOR_INDICES_V67)
        warm_q = list(warm)
        used = np.zeros(len(cfgs), dtype=bool)
        for t in range(B_TOTAL_V67):
            drift = 8.0 + 0.02 * t
            if b.is_anchor_step(t):
                b.observe_anchor(t, math.exp(drift))
            else:
                idx = warm_q.pop(0) if warm_q else int(np.argmax(np.where(used, -np.inf, Phi @ b.mu)))
                used[idx] = True
                b.observe_candidate(t, idx, math.exp(drift - float(Phi[idx] @ theta_true)))

        ref = b.retroactive_pwl_refit(irls_iters=5)
        # Every PWL-interpolated y_t must match true signal phi @ theta_true to machine precision
        for k, (t, idx, _) in enumerate(b.cand_records):
            self.assertAlmostEqual(float(ref["y_pwl"][k]), float(Phi[idx] @ theta_true), places=10)


if __name__ == "__main__":
    unittest.main()
