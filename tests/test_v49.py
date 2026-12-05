"""Unit and bit-exactness tests for GPU-Native OS v4.9 (GNO-HYBRID)."""
import unittest
from experiments.v49.runtime import GnoV49NativeKernel, eval_hybrid_python_oracle
from experiments.v49.shell import GnoShellV49


class TestGnoV49Hybrid(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV49NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v49_bit_exact_across_modes_regimes_and_promote_thresholds(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_hybrid_python_oracle(n_ops=9_600, regime=regime, seed=1901)
            for mode in ("posix_pipe_criu", "v48_sparse_1t_rec", "v49_hybrid_mp_rec"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                thresh_list = (16, 32, 999) if mode == "v49_hybrid_mp_rec" else (32,)
                for pth in thresh_list:
                    r = self.k.run_hybrid_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=1901,
                        config={"rho_thresh_pct": 150, "promote_thresh": pth},
                    )
                    tag = f"{mode} r={regime} pth={pth}"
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
            # On hot regime (regime=2) with promote_thresh=16, verify promotion actually triggers!
            if regime == 2:
                rh = self.k.run_hybrid_bench(
                    mode="v49_hybrid_mp_rec", workers=2, n_ops=9_600, regime=2, seed=1901,
                    config={"rho_thresh_pct": 150, "promote_thresh": 16},
                )
                self.assertGreater(rh["pages_promoted_exec"], 0)
                self.assertGreater(rh["pages_promoted_rec"], 0)

    def test_v49_shell_commands(self) -> None:
        sh = GnoShellV49(self.k, boot_banner=False)
        out = sh.execute("hybridstat\nhybrid_bench 9600 2 1901\n", echo_prompt=False)
        self.assertIn("GNO-HYBRID", out)
        self.assertIn("Bit-exact=True", out)
        self.assertIn("Zero-Copy=True", out)


if __name__ == "__main__":
    unittest.main()
