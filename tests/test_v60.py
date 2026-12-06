"""Unit, bit-exactness, 1-load dense directory, AVX-512DQ mix64, zero-malloc CkptSlab & Bucket8 tests for v6.0 (GNO-SPEC)."""
import unittest
from experiments.v60.runtime import GnoV60NativeKernel, eval_spec_python_oracle
from experiments.v60.shell import GnoShellV60


class TestGnoV60Spec(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV60NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v60_bit_exact_across_modes_bucket_widths_and_specializations(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_spec_python_oracle(n_ops=9_600, regime=regime, seed=3001)
            for mode in ("posix_pipe_criu", "v60_spec_b4", "v60_spec_b8"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"filter_gran": 0, "load_factor_pct": 55, "probe_step_mode": 0, "hash_fn": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"filter_gran": 1, "load_factor_pct": 70, "probe_step_mode": 1, "hash_fn": 1, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1},
                        {"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 0, "hash_fn": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 2, "hash_fn": 0, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1},
                        {"filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "hash_fn": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 0},
                    ]
                    if mode != "posix_pipe_criu"
                    else [{"promote_thresh": 16, "skew_mult": 12}]
                )
                for cfg in cfgs:
                    r = self.k.run_spec_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=3001, config=cfg
                    )
                    tag = f"{mode} r={regime} cfg={cfg}"
                    self.assertEqual(r["read_xor_64"], oracle["read_xor_64"], f"{tag} read_xor")
                    self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{tag} ipc_xor")
                    self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{tag} rec_xor")
                    self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                    self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
                    self.assertEqual(r["committed_writes"], oracle["committed_writes"])
                    self.assertEqual(r["aborted_writes"], oracle["aborted_writes"])
                    self.assertEqual(r["ipc_msgs_committed"], oracle["ipc_msgs_committed"])
                    self.assertEqual(r["ipc_msgs_aborted"], oracle["ipc_msgs_aborted"])
                    if mode != "posix_pipe_criu":
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                        self.assertEqual(r["exec_p0_alloc_calls"], 0)
                        self.assertEqual(r["exec_p1_alloc_calls"], 0)
                        self.assertEqual(r["ckpt_alloc_calls"], 0)
                        self.assertEqual(r["recovery_alloc_calls"], 0)
                        self.assertEqual(r["exec_rehashes"], 0)
                        self.assertEqual(r["recovery_rehashes"], 0)
                        self.assertEqual(r["slot_direct_undos"], oracle["aborted_writes"])

    def test_v60_zero_alloc_4phase_and_bucket8_overflow_reduction(self) -> None:
        cfg = {"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 2, "hash_fn": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1}
        r_b4_sparse = self.k.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=92_160, regime=1, seed=3001, config=cfg)
        r_b8_sparse = self.k.run_spec_bench(mode="v60_spec_b8", workers=2, n_ops=92_160, regime=1, seed=3001, config=cfg)
        r_b4_hot = self.k.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=92_160, regime=2, seed=3001, config=cfg)

        self.assertEqual(r_b4_sparse["read_xor_64"], r_b8_sparse["read_xor_64"])
        self.assertEqual(r_b4_sparse["ipc_xor_64"], r_b8_sparse["ipc_xor_64"])
        self.assertEqual(r_b4_sparse["recovered_xor_64"], r_b8_sparse["recovered_xor_64"])
        self.assertEqual(r_b4_sparse["ckpt_alloc_calls"], 0)
        self.assertEqual(r_b8_sparse["ckpt_alloc_calls"], 0)
        self.assertEqual(r_b4_sparse["adaptive_quad_selected"], 0)
        self.assertGreater(r_b4_hot["adaptive_quad_selected"], 0)
        self.assertLess(r_b8_sparse["bucket_overflows"], r_b4_sparse["bucket_overflows"])

    def test_v60_shell_commands(self) -> None:
        sh = GnoShellV60(self.k, boot_banner=False)
        out1 = sh.execute("specstat", echo_prompt=False)
        out2 = sh.execute("spec_bench 9600 1 3001", echo_prompt=False)
        self.assertIn("GNO-SPEC", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-4Phase=True", out2)


if __name__ == "__main__":
    unittest.main()
