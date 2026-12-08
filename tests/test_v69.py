"""Fast unit, bit-exactness, Python oracle, Invariant (l) & search budget tests for v6.9 (GNO-DENSE16)."""
import os
import tempfile
import unittest

from experiments.v69.experiment import (
    BASE_DENSE16_CFG,
    COMMTSFullOptimizerV69,
    COMMTSPhysOptimizerV69,
    DOMAINS_V69,
    EQUAL_OP_BUDGET,
    PHI_MAIN_DIM_V69,
    PHI_PHYS_DIM_V69,
    TRAIN_N_OPS,
    _encode_phi_phys_v69,
)
from experiments.v69.formal_verify import verify_v69_dense_epoch_subset_and_ipc_inc_hash
from experiments.v69.runtime import (
    GnoV69NativeKernel,
    MODE_MAP,
    emit_v69_cuda_megakernel,
    eval_dense16_python_oracle,
)


class TestGnoV69Dense16(unittest.TestCase):
    def setUp(self) -> None:
        self.posix_mode = "v69_posix" if "v69_posix" in MODE_MAP else "posix_pipe_criu"

    def test_bit_exact_and_telemetry_v69(self) -> None:
        self.assertEqual(len(DOMAINS_V69), 23)
        self.assertEqual(BASE_DENSE16_CFG["dense_opt_mode"], 1)
        self.assertEqual(BASE_DENSE16_CFG["ipc_rec_opt_mode"], 1)

        k = GnoV69NativeKernel()
        try:
            for regime in (0, 1, 2):
                rp = k.run_gt_bench(mode=self.posix_mode, workers=1, n_ops=9_600, regime=regime, seed=3201)
                for mode, bpol in (
                    ("v69_gt_b4", 0),
                    ("v69_gt_b8", 1),
                    ("v69_gt_b16", 2),
                    ("v69_gt_adapt", 3),
                ):
                    for dm in (0, 1):
                        for im in (0, 1):
                            r = k.run_gt_bench(
                                mode=mode,
                                workers=2,
                                n_ops=9_600,
                                regime=regime,
                                seed=3201,
                                config={
                                    **BASE_DENSE16_CFG,
                                    "bucket_policy": bpol,
                                    "dense_opt_mode": dm,
                                    "ipc_rec_opt_mode": im,
                                },
                            )
                            tag = f"{mode} r={regime} dm={dm} im={im}"
                            self.assertEqual(r["read_xor_64"], rp["read_xor_64"], f"{tag} read_xor")
                            self.assertEqual(r["ipc_xor_64"], rp["ipc_xor_64"], f"{tag} ipc_xor")
                            self.assertEqual(r["recovered_xor_64"], rp["recovered_xor_64"], f"{tag} rec_xor")
                            self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                            self.assertEqual(r["ckpt_alloc_calls"], 0)
                            self.assertLessEqual(r["slab_hwm_max_bytes"], 131_072)

                            if dm == 0:
                                self.assertEqual(r["dense_epoch_fast_hits"], 0, f"{tag} dense_hits_off")
                            elif regime == 2:
                                self.assertGreater(r["dense_epoch_fast_hits"], 0, f"{tag} dense_hits_on")

                            if im == 0:
                                self.assertEqual(r["ipc_inc_hash_sectors"], 0, f"{tag} ipc_inc_off")
                                self.assertEqual(r["rec_sr_ver_pages"], 0, f"{tag} rec_sr_off")
                            else:
                                if regime in (0, 1):
                                    self.assertGreater(r["ipc_inc_hash_sectors"], 0, f"{tag} ipc_inc_on")
                                self.assertGreater(r["rec_sr_ver_pages"], 0, f"{tag} rec_sr_on")
        finally:
            k.close()

    def test_python_oracle_equivalence_v69(self) -> None:
        k = GnoV69NativeKernel()
        try:
            for regime in (0, 1, 2):
                oracle = eval_dense16_python_oracle(n_ops=9_600, regime=regime, seed=3201)
                rp = k.run_gt_bench(mode=self.posix_mode, workers=1, n_ops=9_600, regime=regime, seed=3201)
                self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
                self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])
                self.assertEqual(rp["fault_cnt"], oracle["fault_cnt"])
                self.assertEqual(rp["cap_fault_cnt"], oracle["cap_fault_cnt"])

                for dm in (0, 1):
                    for im in (0, 1):
                        r = k.run_gt_bench(
                            mode="v69_gt_b16",
                            workers=2,
                            n_ops=9_600,
                            regime=regime,
                            seed=3201,
                            config=dict(BASE_DENSE16_CFG, dense_opt_mode=dm, ipc_rec_opt_mode=im),
                        )
                        self.assertEqual(r["read_xor_64"], oracle["read_xor_64"])
                        self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"])
                        self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"])
                        self.assertEqual(r["fault_cnt"], oracle["fault_cnt"])
                        self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"])
        finally:
            k.close()

    def test_formal_invariants_v69(self) -> None:
        rep = verify_v69_dense_epoch_subset_and_ipc_inc_hash()
        self.assertEqual(rep["sequences_checked"], 5_000)
        self.assertTrue(rep["subset_neg_control_caught"])
        self.assertEqual(rep["ipc_inc_bases_checked"], 16_384)
        self.assertEqual(rep["rec_sr_states_checked"], 61_440)
        self.assertEqual(rep["live_v69_diff_checks"], 36)
        self.assertLessEqual(rep["max_kg_hwm_bytes"], 131_072)
        self.assertGreater(rep["total_dense_epoch_fast_hits_on"], 0)
        self.assertGreater(rep["total_ipc_inc_hash_sectors_on"], 0)
        self.assertGreater(rep["total_rec_sr_ver_pages_on"], 0)

    def test_cuda_megakernel_and_search_budget_v69(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cu_path = os.path.join(tmpdir, "gno_v69_dense16_megakernel.cu")
            sha = emit_v69_cuda_megakernel(cu_path)
            self.assertEqual(len(sha), 12)
            self.assertTrue(os.path.exists(cu_path))
            with open(cu_path, encoding="utf-8") as f:
                content = f.read()
            self.assertGreater(len(content), 200)
            self.assertIn("__global__", content)

        self.assertEqual(len(DOMAINS_V69), 23)
        self.assertIn("dense_opt_mode", DOMAINS_V69)
        self.assertIn("ipc_rec_opt_mode", DOMAINS_V69)
        self.assertEqual(PHI_MAIN_DIM_V69, 30)
        self.assertEqual(PHI_PHYS_DIM_V69, 15)
        self.assertEqual(len(_encode_phi_phys_v69(BASE_DENSE16_CFG)), 15)

        pool = [dict(BASE_DENSE16_CFG), dict(BASE_DENSE16_CFG, load_factor_pct=55)]
        opt_phys = COMMTSPhysOptimizerV69(pool, BASE_DENSE16_CFG, seed=1)
        opt_full = COMMTSFullOptimizerV69(pool, BASE_DENSE16_CFG, seed=1)
        self.assertEqual(opt_phys.d, 17)
        self.assertEqual(opt_full.d, 93)

        self.assertEqual(EQUAL_OP_BUDGET, 460_800)
        self.assertEqual(TRAIN_N_OPS % 960, 0)
        self.assertEqual((8 * 3 + 2 * 3) * TRAIN_N_OPS, EQUAL_OP_BUDGET)
        self.assertEqual(30 * TRAIN_N_OPS, EQUAL_OP_BUDGET)
        self.assertEqual(10 * 3 * TRAIN_N_OPS, EQUAL_OP_BUDGET)


if __name__ == "__main__":
    unittest.main()
