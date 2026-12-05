"""Unit, bit-exactness, zero-alloc, and scale-invariance tests for GPU-Native OS v5.1 (GNO-SCALE)."""
import unittest
from experiments.v51.runtime import GnoV51NativeKernel, eval_scale_python_oracle
from experiments.v51.shell import GnoShellV51


class TestGnoV51Scale(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV51NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v51_bit_exact_and_zero_alloc_exec_rec(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_scale_python_oracle(n_ops=9_600, regime=regime, seed=2101)
            for mode in ("posix_pipe_criu", "v50_arena_raw", "v51_scale_packed"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"rho_thresh_pct": 150, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1},
                        {"rho_thresh_pct": 150, "promote_thresh": 16, "skew_mult": 4, "pre_promote_rec": 1},
                        {"rho_thresh_pct": 150, "promote_thresh": 32, "skew_mult": 0, "pre_promote_rec": 1},
                    ]
                    if mode == "v51_scale_packed"
                    else [{"rho_thresh_pct": 150, "promote_thresh": 32, "skew_mult": 0, "pre_promote_rec": 1}]
                )
                for cfg in cfgs:
                    r = self.k.run_scale_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=2101, config=cfg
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
                        self.assertEqual(r["recovery_rehashes"], 0)
                        self.assertEqual(r["recovery_alloc_calls"], 0)
                    if mode == "v51_scale_packed":
                        self.assertEqual(r["exec_p1_alloc_calls"], 0, f"{tag} Phase-1 zero-alloc violated")

    def test_v51_scale_invariant_guard_blocks_sparse_false_promotions(self) -> None:
        # Even with aggressive d_min=8 (which caused 1,394 false promotions in v5.0),
        # skew_mult=8 must block false promotions on large uniform sparse workloads (N=92,160)
        # while still promoting hot pages on hot_overwrite (regime=2).
        r_raw = self.k.run_scale_bench(
            mode="v51_scale_packed", workers=2, n_ops=92_160, regime=1, seed=2101,
            config={"promote_thresh": 8, "skew_mult": 0, "pre_promote_rec": 1},
        )
        r_guarded = self.k.run_scale_bench(
            mode="v51_scale_packed", workers=2, n_ops=92_160, regime=1, seed=2101,
            config={"promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1},
        )
        r_hot = self.k.run_scale_bench(
            mode="v51_scale_packed", workers=2, n_ops=92_160, regime=2, seed=2101,
            config={"promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1},
        )
        self.assertGreater(r_raw["pages_promoted_exec"], 20)
        self.assertEqual(r_guarded["pages_promoted_exec"], 0)
        self.assertEqual(r_guarded["pages_promoted_rec"], 0)
        self.assertGreaterEqual(r_guarded["rec_pass0_skips"], 12)
        self.assertGreater(r_hot["pages_promoted_exec"], 50)
        self.assertGreater(r_hot["pages_promoted_rec"], 50)

    def test_v51_shell_commands(self) -> None:
        sh = GnoShellV51(self.k, boot_banner=False)
        out1 = sh.execute("scalestat", echo_prompt=False)
        out2 = sh.execute("scale_bench 9600 1 2101", echo_prompt=False)
        self.assertIn("GNO-SCALE", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-ExecP1=True", out2)
        self.assertIn("Zero-Alloc-Rec=True", out2)


if __name__ == "__main__":
    unittest.main()
