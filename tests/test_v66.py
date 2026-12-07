"""Unit & invariant test suite for GPU-Native OS v6.6 (`GNO-SPEC16`)."""
import unittest

from experiments.v66.experiment import build_pruned_qr_features_v66, enumerate_pruned_configs_v66
from experiments.v66.runtime import GnoV66NativeKernel, eval_spec16_python_oracle


class TestV66Spec16(unittest.TestCase):
    def tearDown(self) -> None:
        GnoV66NativeKernel().close()

    def test_oracle_bit_exact_all_spec_and_ipc_modes(self) -> None:
        k66 = GnoV66NativeKernel()
        for reg in (0, 1, 2):
            orc = eval_spec16_python_oracle(n_ops=4096, regime=reg, seed=4101)
            for rh in (0, 1, 2):
                for ipc_m in (0, 1):
                    r = k66.run_spec16_bench(
                        "v66_spec16_avx512", 2, 4096, reg, 4101,
                        {"bucket_way": 16, "load_factor_pct": 85, "union_filter_mode": 2, "read_hash_mode": rh, "ipc_ring_mode": ipc_m},
                    )
                    self.assertEqual(r["read_xor_64"], orc["read_xor_64"])
                    self.assertEqual(r["ipc_xor_64"], orc["ipc_xor_64"])
                    self.assertEqual(r["recovered_xor_64"], orc["recovered_xor_64"])
                    self.assertEqual(r["fault_cnt"], orc["fault_cnt"])
                    self.assertEqual(r["cap_fault_cnt"], orc["cap_fault_cnt"])

    def test_adaptive_spec_gating_and_zero_malloc_steady_state(self) -> None:
        k66 = GnoV66NativeKernel()
        # Warmup flat IPC ring & checkpoint slabs
        k66.run_spec16_bench("v66_spec16_avx512", 2, 46_080, 1, 4101, {"read_hash_mode": 2, "ipc_ring_mode": 1})
        # massive_sparse: adaptive_spec should activate vec_rhash on all 15 Phase-1 ASIDs with 0 steady-state mallocs
        r_sp = k66.run_spec16_bench("v66_spec16_avx512", 2, 46_080, 1, 4101, {"read_hash_mode": 2, "ipc_ring_mode": 1})
        self.assertEqual(r_sp["asid_union_enabled_p1"], 15)
        self.assertEqual(r_sp["asid_vec_rhash_p1"], 15)
        self.assertEqual(r_sp["ipc_malloc_calls"], 0)
        self.assertEqual(r_sp["ckpt_malloc_calls"], 0)

        # hot_overwrite: adaptive_spec should keep vec_rhash OFF (0/15) on dense ASIDs
        r_hot = k66.run_spec16_bench("v66_spec16_avx512", 2, 46_080, 2, 4101, {"read_hash_mode": 2, "ipc_ring_mode": 1})
        self.assertEqual(r_hot["asid_union_enabled_p1"], 0)
        self.assertEqual(r_hot["asid_vec_rhash_p1"], 0)
        self.assertEqual(r_hot["ipc_malloc_calls"], 0)

        # mixed_skew: adaptive_spec should match union_enabled exactly (9/15)
        r_mix = k66.run_spec16_bench("v66_spec16_avx512", 2, 46_080, 0, 4101, {"read_hash_mode": 2, "ipc_ring_mode": 1})
        self.assertEqual(r_mix["asid_vec_rhash_p1"], r_mix["asid_union_enabled_p1"])
        self.assertGreater(r_mix["asid_vec_rhash_p1"], 0)
        self.assertLess(r_mix["asid_vec_rhash_p1"], 15)

    def test_pruned_qr_feature_orthogonality(self) -> None:
        cfgs = enumerate_pruned_configs_v66()
        self.assertEqual(len(cfgs), 108)
        phi_qr, meta = build_pruned_qr_features_v66(cfgs)
        self.assertEqual(phi_qr.shape, (108, 8))
        self.assertLess(meta["orth_err"], 1e-12)
        self.assertAlmostEqual(meta["kappa2"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
