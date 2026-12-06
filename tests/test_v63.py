"""Unit, bit-exactness, top-bit Fibonacci hash dispersion, telemetry-gate & formal verification tests for v6.3 (GNO-HASH)."""
import unittest
from experiments.v63.formal_verify import run_all_verifications
from experiments.v63.runtime import GnoV63NativeKernel, eval_hash_python_oracle
from experiments.v63.shell import GnoShellV63


class TestGnoV63Hash(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV63NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v63_bit_exact_across_all_hash_modes(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_hash_python_oracle(n_ops=1_920, regime=regime, seed=3101)
            rp = self.k.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=1_920, regime=regime, seed=3101)
            self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
            self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
            self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])

            for mode in ("v63_gt_b4", "v63_gt_b8", "v63_gt_adapt"):
                for hfn in (0, 1, 2, 3):
                    r = self.k.run_gt_bench(
                        mode=mode,
                        workers=2,
                        n_ops=1_920,
                        regime=regime,
                        seed=3101,
                        config={"hash_fn": hfn, "filter_gran": 2, "prefetch_mode": 2, "prefetch_dist": 8},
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
                    self.assertEqual(r["hash_fn_used"], hfn)
                    self.assertGreaterEqual(r["bucket_shift_min"], 19)
                    self.assertLessEqual(r["bucket_shift_max"], 27)
                    if hfn in (1, 3):
                        self.assertGreater(r["hash_fastpath_dispatches"], 0)
                        self.assertEqual(r["hash_fallback_dispatches"], 0)
                    else:
                        self.assertEqual(r["hash_fastpath_dispatches"], 0)
                        self.assertGreater(r["hash_fallback_dispatches"], 0)

    def test_v63_fib_high_and_b8_overflow_reduction(self) -> None:
        r_b4_low = self.k.run_gt_bench(
            mode="v63_gt_b4", workers=2, n_ops=46_080, regime=1, seed=3101,
            config={"hash_fn": 0, "filter_gran": 2, "load_factor_pct": 70},
        )
        r_b8_low = self.k.run_gt_bench(
            mode="v63_gt_b8", workers=2, n_ops=46_080, regime=1, seed=3101,
            config={"hash_fn": 0, "filter_gran": 2, "load_factor_pct": 70},
        )
        r_b8_high = self.k.run_gt_bench(
            mode="v63_gt_b8", workers=2, n_ops=46_080, regime=1, seed=3101,
            config={"hash_fn": 3, "filter_gran": 2, "load_factor_pct": 70},
        )
        self.assertEqual(r_b4_low["read_xor_64"], r_b8_high["read_xor_64"])
        self.assertEqual(r_b4_low["recovered_xor_64"], r_b8_high["recovered_xor_64"])
        self.assertEqual(r_b8_high["hash_fastpath_dispatches"], 35)
        self.assertEqual(r_b8_low["hash_fallback_dispatches"], 35)
        self.assertGreater(r_b4_low["bucket_overflows"], r_b8_high["bucket_overflows"] * 3)

    def test_v63_telemetry_gate_bypasses_hot_and_enables_sparse(self) -> None:
        cfg = {"hash_fn": 3, "prefetch_mode": 2, "prefetch_dist": 8, "pf_gate_pages": 64, "adaptive_b8_mode": 0}
        r_hot = self.k.run_gt_bench(mode="v63_gt_b4", workers=2, n_ops=46_080, regime=2, seed=3101, config=cfg)
        r_sparse = self.k.run_gt_bench(mode="v63_gt_b4", workers=2, n_ops=46_080, regime=1, seed=3101, config=cfg)
        self.assertEqual(r_hot["pf_gate_enabled_asids"], 0)
        self.assertEqual(r_hot["pf_gate_bypassed_asids"], 15)
        self.assertEqual(r_sparse["pf_gate_enabled_asids"], 15)
        self.assertEqual(r_sparse["pf_gate_bypassed_asids"], 0)

    def test_v63_formal_invariants_pass(self) -> None:
        rep = run_all_verifications()
        self.assertEqual(rep["mix64_bijection_and_simd8"]["exhaustive_16bit_states"], 65536)
        self.assertEqual(rep["capability_noninterference"]["exhaustive_states"], 864)
        self.assertTrue(rep["union_slab_hwm_safety"]["mutation_bug_caught"])
        self.assertEqual(rep["fib_high_hash_and_live_v63"]["fib_bijection_16bit"], 65536)
        self.assertEqual(rep["fib_high_hash_and_live_v63"]["shift_safety_configs"], 16)
        self.assertGreaterEqual(rep["fib_high_hash_and_live_v63"]["live_c_kernel_checks"], 24)

    def test_v63_shell_commands(self) -> None:
        sh = GnoShellV63(self.k, boot_banner=False)
        out1 = sh.execute("gtstat", echo_prompt=False)
        out2 = sh.execute("gt_bench 1920 1 3101", echo_prompt=False)
        self.assertIn("GNO-HASH", out1)
        self.assertIn("Hash=fib_high", out2)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("SlabKiB=512", out2)


if __name__ == "__main__":
    unittest.main()
