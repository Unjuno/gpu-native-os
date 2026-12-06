"""Unit & end-to-end microkernel equivalence tests for v6.7 (`GNO-MICROKERNEL-E2E`)."""
import unittest

from experiments.v67.runtime import GnoV67Microkernel, eval_microkernel_python_oracle


class TestGnoV67MicrokernelE2E(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV67Microkernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v67_bit_exact_across_all_workloads_and_modes(self) -> None:
        for wl in ("mixed_microkernel", "tx_heavy", "ai_display"):
            oracle = eval_microkernel_python_oracle(workload=wl, n_reqs=3072, seed=4701, num_epochs=8)
            posix_ckpt = None
            for mode in ("posix_ukernel", "gno_ukernel_base", "gno_ukernel_opt"):
                r = self.k.run_bench(mode=mode, workload=wl, n_reqs=3072, seed=4701)
                self.assertEqual(r["kv_xor_64"], oracle["kv_xor_64"], f"{wl}/{mode} kv_xor")
                self.assertEqual(r["fb_xor_64"], oracle["fb_xor_64"], f"{wl}/{mode} fb_xor")
                self.assertEqual(r["tensor_xor_64"], oracle["tensor_xor_64"], f"{wl}/{mode} tensor_xor")
                self.assertEqual(r["epoch_xor_64"], oracle["epoch_xor_64"], f"{wl}/{mode} epoch_xor")
                self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{wl}/{mode} rec_xor")
                self.assertEqual(r["committed_tx"], oracle["committed_tx"])
                self.assertEqual(r["aborted_tx"], oracle["aborted_tx"])
                self.assertEqual(r["cap_faults"], oracle["cap_faults"])
                self.assertEqual(r["epochs_synced"], oracle["epochs_synced"])
                if mode == "posix_ukernel":
                    posix_ckpt = r["ckpt_bytes_written"]
                    self.assertGreater(r["hot_alloc_calls"], 0)
                    self.assertGreater(r["ipc_copied_bytes"], 0)
                else:
                    self.assertEqual(r["hot_alloc_calls"], 0)
                    self.assertEqual(r["ipc_copied_bytes"], 0)
                    self.assertLess(r["ckpt_bytes_written"], posix_ckpt)


if __name__ == "__main__":
    unittest.main()
