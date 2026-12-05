"""Unit, bit-exactness, fused 16B PageMeta, quadratic vs linear probing & zero-alloc tests for v5.7 (GNO-FUSE)."""
import unittest
from experiments.v57.runtime import GnoV57NativeKernel, eval_fuse_python_oracle
from experiments.v57.shell import GnoShellV57


class TestGnoV57Fuse(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV57NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v57_bit_exact_across_modes_probe_steps_and_load_factors(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_fuse_python_oracle(n_ops=9_600, regime=regime, seed=2701)
            for mode in ("posix_pipe_criu", "v57_fuse_simd4"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"filter_gran": 0, "load_factor_pct": 55, "probe_step_mode": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"filter_gran": 1, "load_factor_pct": 70, "probe_step_mode": 1, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1},
                        {"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 1, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 0},
                        {"filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 1, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                    ]
                    if mode == "v57_fuse_simd4"
                    else [{"promote_thresh": 16, "skew_mult": 12}]
                )
                for cfg in cfgs:
                    r = self.k.run_fuse_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=2701, config=cfg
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
                        self.assertEqual(r["recovery_alloc_calls"], 0)
                        self.assertEqual(r["exec_rehashes"], 0)
                        self.assertEqual(r["recovery_rehashes"], 0)
                        self.assertEqual(r["slot_direct_undos"], oracle["aborted_writes"])

    def test_v57_fused_pagemeta_sparse_resets_and_quad_probing(self) -> None:
        r_lin = self.k.run_fuse_bench(
            mode="v57_fuse_simd4", workers=2, n_ops=46_080, regime=1, seed=2701,
            config={"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
        )
        r_quad = self.k.run_fuse_bench(
            mode="v57_fuse_simd4", workers=2, n_ops=46_080, regime=1, seed=2701,
            config={"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 1, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
        )
        self.assertEqual(r_lin["read_xor_64"], r_quad["read_xor_64"])
        self.assertEqual(r_lin["ipc_xor_64"], r_quad["ipc_xor_64"])
        self.assertEqual(r_lin["recovered_xor_64"], r_quad["recovered_xor_64"])
        self.assertGreater(r_lin["filter_ipc_chunks_skipped"], 0)
        self.assertGreater(r_lin["filter_rec_probes_skipped"], 0)

        r_hot = self.k.run_fuse_bench(
            mode="v57_fuse_simd4", workers=2, n_ops=46_080, regime=2, seed=2701,
            config={"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
        )
        self.assertGreater(r_hot["sparse_resets"], 0)

    def test_v57_shell_commands(self) -> None:
        sh = GnoShellV57(self.k, boot_banner=False)
        out1 = sh.execute("fusestat", echo_prompt=False)
        out2 = sh.execute("fuse_bench 9600 1 2701", echo_prompt=False)
        self.assertIn("GNO-FUSE", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-AllPhase=True", out2)


if __name__ == "__main__":
    unittest.main()
