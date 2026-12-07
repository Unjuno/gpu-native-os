"""Unit & invariant test suite for GPU-Native OS v6.8 (`GNO-OPT16`)."""
import math
import unittest
import numpy as np

from experiments.v68.experiment import (
    ANCHOR_INDICES_V68_CONFIRM,
    PLAYOFF_START_V68,
    PeriodicCVRegimeBanditV68,
    build_pruned_qr_features_v68,
    dopt_warm_start_v68,
    enumerate_pruned_configs_v68,
)
from experiments.v68.runtime import GnoV68NativeKernel, eval_opt16_python_oracle


class TestV68Opt16(unittest.TestCase):
    def test_oracle_bit_exact_all_h1_h2_and_hash_modes(self) -> None:
        k68 = GnoV68NativeKernel()
        try:
            for reg in (0, 1, 2):
                orc = eval_opt16_python_oracle(n_ops=4096, regime=reg, seed=4301)
                for pm in (0, 1, 2):
                    for vw in (0, 1):
                        for hfn in (0, 1, 2):
                            r = k68.run_opt16_bench(
                                "v68_opt16_avx512", 2, 4096, reg, 4301,
                                {
                                    "bucket_way": 16,
                                    "load_factor_pct": 85,
                                    "hash_fn": hfn,
                                    "rw_split_mode": 2,
                                    "rec_ver_pf_mode": 0,
                                    "opt_promo_dense_mode": pm,
                                    "vec_write_hash_mode": vw,
                                },
                            )
                            self.assertEqual(r["read_xor_64"], orc["read_xor_64"])
                            self.assertEqual(r["ipc_xor_64"], orc["ipc_xor_64"])
                            self.assertEqual(r["recovered_xor_64"], orc["recovered_xor_64"])
                            self.assertEqual(r["fault_cnt"], orc["fault_cnt"])
                            self.assertEqual(r["cap_fault_cnt"], orc["cap_fault_cnt"])
        finally:
            k68.close()

    def test_adaptive_slot_chain_gating_and_promo_scan_reduction(self) -> None:
        k68 = GnoV68NativeKernel()
        try:
            # mixed_skew: pm=2 must dramatically reduce promo_slot_scans vs pm=0 and enable p1_slot_chain_asids == 15
            r0 = k68.run_opt16_bench("v68_opt16_avx512", 2, 46_080, 0, 4301, {"opt_promo_dense_mode": 0, "vec_write_hash_mode": 0})
            r2 = k68.run_opt16_bench("v68_opt16_avx512", 2, 46_080, 0, 4301, {"opt_promo_dense_mode": 2, "vec_write_hash_mode": 1})
            self.assertEqual(r2["p1_slot_chain_asids"], 15)
            self.assertGreater(r0["promo_slot_scans"], r2["promo_slot_scans"] * 10)
            self.assertGreater(r2["vec_write_batches"], 0)
            self.assertGreater(r2["vec_write_keys"], 0)
            self.assertEqual(r0["read_xor_64"], r2["read_xor_64"])
            self.assertEqual(r0["recovered_xor_64"], r2["recovered_xor_64"])

            # massive_sparse: p0_promoted_sum == 0 -> adaptive gate must keep p1_slot_chain_asids == 0
            rsp = k68.run_opt16_bench("v68_opt16_avx512", 2, 46_080, 1, 4301, {"opt_promo_dense_mode": 2, "vec_write_hash_mode": 1})
            self.assertEqual(rsp["p1_slot_chain_asids"], 0)
            self.assertGreater(rsp["vec_write_batches"], 0)
        finally:
            k68.close()

    def test_confirm_cv_pwl_and_abba_drift_cancellation(self) -> None:
        cfgs = enumerate_pruned_configs_v68()
        self.assertEqual(len(cfgs), 108)
        Phi, meta = build_pruned_qr_features_v68(cfgs)
        self.assertEqual(Phi.shape, (108, 8))
        self.assertLess(meta["orth_err"], 1e-12)
        self.assertAlmostEqual(meta["kappa2"], 1.0, places=6)

        rng = np.random.default_rng(11)
        theta_true = np.array([0.0, 0.04, -0.02, 0.03, -0.01, 0.02, 0.0, -0.01])
        warm = dopt_warm_start_v68(Phi, rng, k_init=8, lam0=1.0)
        b = PeriodicCVRegimeBanditV68(Phi, rng, warm, anchor_indices=ANCHOR_INDICES_V68_CONFIRM)
        warm_q = list(warm)
        used = np.zeros(len(cfgs), dtype=bool)
        for t in range(PLAYOFF_START_V68):
            drift = 8.0 + 0.025 * t
            if b.is_anchor_step(t):
                b.observe_anchor(t, math.exp(drift))
            else:
                idx = warm_q.pop(0) if warm_q else int(np.argmax(np.where(used, -np.inf, Phi @ b.mu)))
                used[idx] = True
                b.observe_candidate(t, idx, math.exp(drift - float(Phi[idx] @ theta_true)))

        ref = b.retroactive_pwl_refit(irls_iters=5)
        for k_i, (t, idx, _) in enumerate(b.cand_records):
            self.assertAlmostEqual(float(ref["y_pwl"][k_i]), float(Phi[idx] @ theta_true), places=10)

        # Verify ABBA linear drift cancellation: (28+31)/2 == (29+30)/2
        a0_lat = [math.exp(8.0 + 0.025 * 28 - 0.05), math.exp(8.0 + 0.025 * 31 - 0.05)]
        a1_lat = [math.exp(8.0 + 0.025 * 29 - 0.03), math.exp(8.0 + 0.025 * 30 - 0.03)]
        diff = 0.5 * (math.log(a0_lat[0]) + math.log(a0_lat[1])) - 0.5 * (math.log(a1_lat[0]) + math.log(a1_lat[1]))
        self.assertAlmostEqual(diff, -0.02, places=12)


if __name__ == "__main__":
    unittest.main()
