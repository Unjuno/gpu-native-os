"""Unit and equivalence tests for GPU-Native OS v4.8 (GNO-IPC)."""
import unittest
from experiments.v48.runtime import GnoV48NativeKernel, eval_ipc_python_oracle
from experiments.v48.shell import GnoShellV48


class TestGnoV48Ipc(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV48NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v48_bit_exact_all_modes_and_regimes(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_ipc_python_oracle(n_ops=9_600, regime=regime, seed=1801)
            self.assertGreater(oracle["ipc_msgs_committed"], 0)
            self.assertGreater(oracle["ipc_msgs_aborted"], 0)
            self.assertGreater(oracle["cap_fault_cnt"], 0)
            for mode in ("posix_pipe_criu", "v47_copy_ipc_mp", "gno_v48_zerocopy_mp"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                r = self.k.run_ipc_bench(
                    mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=1801,
                    config={"rho_thresh_pct": 150, "ipc_ring_bits": 6},
                )
                self.assertEqual(r["read_xor_64"], oracle["read_xor_64"], f"{mode} r={regime} read_xor")
                self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{mode} r={regime} ipc_xor")
                self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{mode} r={regime} rec_xor")
                self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{mode} r={regime} fault_cnt")
                self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{mode} r={regime} cap_fault_cnt")
                self.assertEqual(r["committed_writes"], oracle["committed_writes"])
                self.assertEqual(r["aborted_writes"], oracle["aborted_writes"])
                self.assertEqual(r["ipc_msgs_committed"], oracle["ipc_msgs_committed"])
                self.assertEqual(r["ipc_msgs_aborted"], oracle["ipc_msgs_aborted"])
                if mode == "gno_v48_zerocopy_mp":
                    self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                    self.assertEqual(r["recovery_rehashes"], 0)
                elif mode == "v47_copy_ipc_mp":
                    self.assertEqual(r["ipc_payload_copied_bytes"], oracle["ipc_msgs_committed"] * 512)
                    self.assertEqual(r["recovery_rehashes"], 0)
                else:
                    self.assertEqual(r["ipc_payload_copied_bytes"], oracle["ipc_msgs_committed"] * 1024)

    def test_v48_shell_commands(self) -> None:
        sh = GnoShellV48(self.k, boot_banner=False)
        out1 = sh.execute("ipcstat", echo_prompt=False)
        out2 = sh.execute("ipc_bench 9600 2 1801", echo_prompt=False)
        self.assertIn("GNO-IPC", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)


if __name__ == "__main__":
    unittest.main()
