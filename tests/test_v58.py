"""Unit, bit-exactness, hybrid SoA-HotSplit metadata, adaptive probing & zero-alloc tests for v5.8 (GNO-SPLIT)."""
import unittest
from experiments.v58.runtime import GnoV58NativeKernel, eval_split_python_oracle
from experiments.v58.shell import GnoShellV58


class TestGnoV58Split(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV58NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v58_bit_exact_across_modes_probe_modes_and_load_factors(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_split_python_oracle(n_ops=9_600, regime=regime, seed=2801)
            for mode in ("posix_pipe_criu", "v58_split_simd4"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"filter_gran": 0, "load_factor_pct": 55, "probe_step_mode": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"filter_gran": 1, "load_factor_pct": 70, "probe_step_mode": 1, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1},
                        {"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 0},
                    ]
                    if mode == "v58_split_simd4"
                    else [{"promote_thresh": 16, "skew_mult": 12}]
                )
                for cfg in cfgs:
                    r = self.k.run_split_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=2801, config=cfg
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

    def test_v58_adaptive_probing_distinguishes_sparse_vs_skewed(self) -> None:
        # At N=92,160: massive_sparse (regime=1) touches ~880+ pages in Phase 0 -> linear probing (0 quad)
        # mixed_skew (regime=0) and hot_overwrite (regime=2) touch < 640 pages -> quadratic probing (>0 quad)
        cfg = {"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1}
        r_sparse = self.k.run_split_bench(mode="v58_split_simd4", workers=2, n_ops=92_160, regime=1, seed=2801, config=cfg)
        r_skew = self.k.run_split_bench(mode="v58_split_simd4", workers=2, n_ops=92_160, regime=0, seed=2801, config=cfg)
        r_hot = self.k.run_split_bench(mode="v58_split_simd4", workers=2, n_ops=92_160, regime=2, seed=2801, config=cfg)
        self.assertEqual(r_sparse["adaptive_quad_selected"], 0)
        self.assertGreater(r_skew["adaptive_quad_selected"], 0)
        self.assertGreater(r_hot["adaptive_quad_selected"], 0)
        self.assertGreater(r_sparse["filter_ipc_chunks_skipped"], 0)
        self.assertGreater(r_hot["sparse_resets"], 0)

    def test_v58_shell_commands(self) -> None:
        sh = GnoShellV58(self.k, boot_banner=False)
        out1 = sh.execute("splitstat", echo_prompt=False)
        out2 = sh.execute("split_bench 9600 1 2801", echo_prompt=False)
        self.assertIn("GNO-SPLIT", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-AllPhase=True", out2)


if __name__ == "__main__":
    unittest.main()
