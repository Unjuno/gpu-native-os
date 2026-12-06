"""Unit, bit-exactness, Split-SoA B16, key_gen-only HWM & Invariant (h) tests for v6.5 (GNO-SOA16)."""
import unittest
from experiments.v65.formal_verify import verify_soa_b16_and_hwm_v65
from experiments.v65.runtime import GnoV65NativeKernel, eval_soa16_python_oracle
from experiments.v65.shell import GnoShellV65


class TestGnoV65Soa16(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV65NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v65_bit_exact_all_bucket_modes(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_soa16_python_oracle(n_ops=1_920, regime=regime, seed=3101)
            rp = self.k.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=1_920, regime=regime, seed=3101)
            self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
            self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
            self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])

            for mode in ("v65_gt_b4", "v65_gt_b8", "v65_gt_b16", "v65_gt_adapt"):
                for hfn in (1, 3):
                    r = self.k.run_gt_bench(
                        mode=mode, workers=2, n_ops=1_920, regime=regime, seed=3101,
                        config={"hash_fn": hfn, "filter_gran": 2, "prefetch_mode": 0, "bucket_policy": 3},
                    )
                    tag = f"{mode} r={regime} hfn={hfn}"
                    self.assertEqual(r["read_xor_64"], oracle["read_xor_64"], f"{tag} read_xor")
                    self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{tag} ipc_xor")
                    self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{tag} rec_xor")
                    self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                    self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
                    self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                    self.assertEqual(r["ckpt_alloc_calls"], 0)
                    self.assertEqual(r["arena_slab_bytes"], 524_288)
                    self.assertLessEqual(r["slab_hwm_max_bytes"], 131_072)
                    self.assertGreater(r["ipc_fastpath_slices"], 0)

    def test_v65_b16_overflow_reduction_and_gate(self) -> None:
        cfg_b4 = {"hash_fn": 3, "prefetch_mode": 0, "bucket_policy": 0, "load_factor_pct": 70}
        cfg_b16 = {"hash_fn": 3, "prefetch_mode": 0, "bucket_policy": 2, "load_factor_pct": 70}
        cfg_ad = {"hash_fn": 3, "prefetch_mode": 0, "bucket_policy": 3, "load_factor_pct": 70, "b16_ovf_thresh": 32}
        r_b4 = self.k.run_gt_bench(mode="v65_gt_b4", workers=2, n_ops=46_080, regime=1, seed=3101, config=cfg_b4)
        r_b16 = self.k.run_gt_bench(mode="v65_gt_b16", workers=2, n_ops=46_080, regime=1, seed=3101, config=cfg_b16)
        r_ad_sp = self.k.run_gt_bench(mode="v65_gt_adapt", workers=2, n_ops=46_080, regime=1, seed=3101, config=cfg_ad)
        r_ad_hot = self.k.run_gt_bench(mode="v65_gt_adapt", workers=2, n_ops=46_080, regime=2, seed=3101, config=cfg_ad)
        self.assertEqual(r_b4["recovered_xor_64"], r_b16["recovered_xor_64"])
        self.assertEqual(r_b4["recovered_xor_64"], r_ad_sp["recovered_xor_64"])
        self.assertLess(r_b16["bucket_overflows"], r_b4["bucket_overflows"] // 5)
        self.assertGreater(r_ad_sp["b16_gate_triggered"], 0)
        self.assertEqual(r_ad_hot["b16_gate_triggered"], 0)

    def test_v65_formal_invariant_h_pass(self) -> None:
        rep = verify_soa_b16_and_hwm_v65()
        self.assertEqual(rep["hwm_transitions"], 26)
        self.assertTrue(rep["neg_control_caught"])
        self.assertEqual(rep["cross_mode_bisim_configs"], 90)
        self.assertEqual(rep["live_v65_diff_checks"], 18)
        self.assertLessEqual(rep["max_kg_hwm_bytes"], 131_072)

    def test_v65_shell_commands(self) -> None:
        sh = GnoShellV65(self.k, boot_banner=False)
        out1 = sh.execute("soa16stat", echo_prompt=False)
        out2 = sh.execute("soa16_bench 1920 1 3101", echo_prompt=False)
        self.assertIn("GNO-SOA16", out1)
        self.assertIn("Hash=fib_high", out2)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("SlabKiB=512", out2)


if __name__ == "__main__":
    unittest.main()
