"""Unit and bit-exactness tests for GPU-Native OS v5.0 (GNO-ARENA)."""
import unittest
from experiments.v50.runtime import GnoV50NativeKernel, eval_arena_python_oracle
from experiments.v50.shell import GnoShellV50


class TestGnoV50Arena(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV50NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v50_bit_exact_and_zero_alloc_recovery(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_arena_python_oracle(n_ops=9_600, regime=regime, seed=2001)
            for mode in ("posix_pipe_criu", "v49_alloc_mp_rec", "v50_arena_mp_rec"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"rho_thresh_pct": 150, "promote_thresh": 16, "pre_promote_rec": 1},
                        {"rho_thresh_pct": 150, "promote_thresh": 32, "pre_promote_rec": 1},
                        {"rho_thresh_pct": 150, "promote_thresh": 999, "pre_promote_rec": 0},
                    ]
                    if mode == "v50_arena_mp_rec"
                    else [{"rho_thresh_pct": 150, "promote_thresh": 32, "pre_promote_rec": 0}]
                )
                for cfg in cfgs:
                    r = self.k.run_arena_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=2001, config=cfg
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
                    if mode == "v50_arena_mp_rec":
                        self.assertEqual(r["recovery_alloc_calls"], 0, f"{tag} zero-alloc violated")
                    elif mode == "v49_alloc_mp_rec":
                        self.assertGreater(r["recovery_alloc_calls"], 0)

    def test_v50_shell_commands(self) -> None:
        sh = GnoShellV50(self.k, boot_banner=False)
        out1 = sh.execute("arenastat", echo_prompt=False)
        out2 = sh.execute("arena_bench 9600 2 2001", echo_prompt=False)
        self.assertIn("GNO-ARENA", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-Rec=True", out2)


if __name__ == "__main__":
    unittest.main()
