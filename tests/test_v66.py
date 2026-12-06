"""Unit & equivalence tests for v6.6 (`GNO-XACTOR-MPMC-REG`)."""
import unittest

from experiments.v66.runtime import GnoV66MpmcKernel, eval_v66_python_oracle


class TestGnoV66MpmcReg(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV66MpmcKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v66_mpsc_mesh_bit_exact_across_mutex_cas_and_sharded(self) -> None:
        for slen in (8, 16, 32):
            oracle = eval_v66_python_oracle(
                workload="mpsc_mesh", n_msgs=2048, seed=4601 + slen,
                num_producers=4, slice_len=slen, num_epochs=8,
            )
            for mode in ("posix_mpsc_mutex", "gno_mpsc_cas", "gno_mpsc_sharded"):
                r = self.k.run_bench(
                    mode=mode, workload="mpsc_mesh", n_msgs=2048, seed=4601 + slen,
                    config={"num_producers": 4, "ring_size": 256, "batch_size": 16,
                            "slice_len": slen, "num_epochs": 8, "yield_after_spins": 64, "use_simd_payload": 1},
                )
                self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{mode}/slen={slen}")
                self.assertEqual(r["epoch_xor_64"], oracle["epoch_xor_64"], f"{mode}/slen={slen}")
                self.assertEqual(r["msgs_delivered"], oracle["msgs_delivered"])
                self.assertEqual(r["cap_faults"], oracle["cap_faults"])
                self.assertEqual(r["epochs_synced"], oracle["epochs_synced"])
                if mode == "gno_mpsc_sharded":
                    self.assertEqual(r["payload_copied_bytes"], 0)
                    self.assertEqual(r["hot_alloc_calls"], 0)
                    self.assertEqual(r["cas_retries"], 0)
                elif mode == "gno_mpsc_cas":
                    self.assertEqual(r["payload_copied_bytes"], 0)
                    self.assertEqual(r["hot_alloc_calls"], 0)
                elif mode == "posix_mpsc_mutex":
                    self.assertGreater(r["hot_alloc_calls"], 0)
                    self.assertGreater(r["payload_copied_bytes"], 0)

    def test_v66_hybrid_backoff_bit_exact_invariance(self) -> None:
        for wl in ("epoch_revoke", "bidir_rpc"):
            oracle = eval_v66_python_oracle(
                workload=wl, n_msgs=1024, seed=4688, num_producers=1, slice_len=16, num_epochs=8
            )
            for ya in (0, 64, 256):
                r = self.k.run_bench(
                    mode="gno_mpsc_sharded", workload=wl, n_msgs=1024, seed=4688,
                    config={"num_producers": 1, "ring_size": 256, "batch_size": 32,
                            "slice_len": 16, "num_epochs": 8, "yield_after_spins": ya, "use_simd_payload": 1},
                )
                self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(r["rpc_xor_64"], oracle["rpc_xor_64"])
                self.assertEqual(r["epoch_xor_64"], oracle["epoch_xor_64"])
                self.assertEqual(r["cap_faults"], oracle["cap_faults"])
                self.assertEqual(r["payload_copied_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
