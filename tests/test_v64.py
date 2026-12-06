"""Unit, bit-exactness, overflow-gated adaptive B8, specialized IPC & formal verification tests for v6.4 (GNO-ADAPT)."""
import unittest
from experiments.v64.formal_verify import run_all_verifications
from experiments.v64.runtime import GnoV64NativeKernel, eval_adapt_python_oracle
from experiments.v64.shell import GnoShellV64


class TestGnoV64Adapt(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV64NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v64_bit_exact_and_ipc_fastpath(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_adapt_python_oracle(n_ops=1_920, regime=regime, seed=3101)
            rp = self.k.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=1_920, regime=regime, seed=3101)
            self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
            self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
            self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])

            for mode in ("v64_gt_b4", "v64_gt_b8", "v64_gt_adapt"):
                for hfn in (0, 1, 2, 3):
                    r = self.k.run_gt_bench(
                        mode=mode, workers=2, n_ops=1_920, regime=regime, seed=3101,
                        config={"hash_fn": hfn, "filter_gran": 2, "prefetch_mode": 0, "b8_ovf_thresh": 16},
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
                    self.assertGreater(r["dense_free_tx_batches"], 0)
                    if hfn in (1, 3):
                        self.assertGreater(r["ipc_fastpath_slices"], 0)
                    else:
                        self.assertEqual(r["ipc_fastpath_slices"], 0)

    def test_v64_overflow_gate_separates_hot_and_sparse(self) -> None:
        cfg = {"hash_fn": 3, "prefetch_mode": 0, "adaptive_b8_mode": 2, "load_factor_pct": 70, "b8_ovf_thresh": 32}
        r_hot = self.k.run_gt_bench(mode="v64_gt_adapt", workers=2, n_ops=46_080, regime=2, seed=3101, config=cfg)
        r_sp = self.k.run_gt_bench(mode="v64_gt_adapt", workers=2, n_ops=46_080, regime=1, seed=3101, config=cfg)
        r_sp_b4 = self.k.run_gt_bench(mode="v64_gt_b4", workers=2, n_ops=46_080, regime=1, seed=3101, config=cfg)
        self.assertEqual(r_hot["b8_gate_triggered"], 0)
        self.assertGreater(r_sp["b8_gate_triggered"], 0)
        self.assertEqual(r_sp["recovered_xor_64"], r_sp_b4["recovered_xor_64"])
        self.assertLess(r_sp["bucket_overflows"], r_sp_b4["bucket_overflows"])

    def test_v64_formal_invariants_pass(self) -> None:
        rep = run_all_verifications()
        self.assertEqual(rep["adapt_b8_and_ipc_v64"]["cross_mode_bisim_traces"], 200)
        self.assertTrue(rep["adapt_b8_and_ipc_v64"]["cross_mode_neg_control_caught"])
        self.assertEqual(rep["adapt_b8_and_ipc_v64"]["ovf_gate_exhaustive_cases"], 5140)
        self.assertGreaterEqual(rep["adapt_b8_and_ipc_v64"]["live_v64_diff_checks"], 20)
        self.assertEqual(rep["adapt_b8_and_ipc_v64"]["hot_overwrite_b8_gate_triggered"], 0)
        self.assertGreater(rep["adapt_b8_and_ipc_v64"]["massive_sparse_b8_gate_triggered"], 0)

    def test_v64_shell_commands(self) -> None:
        sh = GnoShellV64(self.k, boot_banner=False)
        out1 = sh.execute("adaptstat", echo_prompt=False)
        out2 = sh.execute("adapt_bench 1920 1 3101", echo_prompt=False)
        self.assertIn("GNO-ADAPT", out1)
        self.assertIn("Hash=fib_high", out2)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("SlabKiB=512", out2)


if __name__ == "__main__":
    unittest.main()
