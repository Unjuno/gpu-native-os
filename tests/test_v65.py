"""Unit & equivalence tests for v6.5 (`GNO-XACTOR-IPC`)."""
import os
import unittest

from experiments.v65.runtime import GnoV65XActorKernel, eval_xactor_python_oracle


class TestGnoV65XActorIpc(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV65XActorKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v65_bit_exact_across_all_modes_and_workloads(self) -> None:
        for wl in ("spsc_pipe", "epoch_revoke", "bidir_rpc"):
            for slen in (8, 16, 32):
                oracle = eval_xactor_python_oracle(
                    workload=wl, n_msgs=1024, seed=4501 + slen, slice_len=slen, num_epochs=8
                )
                for mode in ("posix_pipe", "posix_mutex", "gno_lf_ring"):
                    r = self.k.run_bench(
                        mode=mode, workload=wl, n_msgs=1024, seed=4501 + slen,
                        config={"ring_size": 256, "batch_size": 16, "slice_len": slen, "num_epochs": 8, "use_simd_payload": 1},
                    )
                    self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{wl}/{mode}/slen={slen}")
                    self.assertEqual(r["rpc_xor_64"], oracle["rpc_xor_64"], f"{wl}/{mode}/slen={slen}")
                    self.assertEqual(r["epoch_xor_64"], oracle["epoch_xor_64"], f"{wl}/{mode}/slen={slen}")
                    self.assertEqual(r["msgs_delivered"], oracle["msgs_delivered"])
                    self.assertEqual(r["cap_faults"], oracle["cap_faults"])
                    self.assertEqual(r["epochs_synced"], oracle["epochs_synced"])
                    if mode == "gno_lf_ring":
                        self.assertEqual(r["payload_copied_bytes"], 0)
                        self.assertEqual(r["syscalls_issued"], 0)
                        self.assertEqual(r["hot_alloc_calls"], 0)
                    elif mode == "posix_pipe":
                        self.assertGreater(r["syscalls_issued"], 0)
                        self.assertGreater(r["payload_copied_bytes"], 0)
                    elif mode == "posix_mutex":
                        self.assertGreater(r["hot_alloc_calls"], 0)
                        self.assertGreater(r["payload_copied_bytes"], 0)

    def test_v65_batch_and_ring_size_invariance(self) -> None:
        oracle = eval_xactor_python_oracle(
            workload="epoch_revoke", n_msgs=1024, seed=4599, slice_len=16, num_epochs=8
        )
        for rs in (64, 256, 1024):
            for bs in (1, 4, 16, 32):
                for sp in (0, 1):
                    r = self.k.run_bench(
                        mode="gno_lf_ring", workload="epoch_revoke", n_msgs=1024, seed=4599,
                        config={"ring_size": rs, "batch_size": bs, "slice_len": 16, "num_epochs": 8, "spin_pause": sp, "use_simd_payload": 1},
                    )
                    self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"])
                    self.assertEqual(r["epoch_xor_64"], oracle["epoch_xor_64"])
                    self.assertEqual(r["cap_faults"], oracle["cap_faults"])
                    self.assertEqual(r["payload_copied_bytes"], 0)

    def test_v65_cuda_reference_backend_present(self) -> None:
        cu_path = os.path.join(os.path.dirname(__file__), "..", "experiments", "v65", "gno_v65_xactor_ipc.cu")
        self.assertTrue(os.path.exists(cu_path))
        with open(cu_path, "r", encoding="utf-8") as f:
            txt = f.read()
        self.assertIn("gno_v65_xactor_ipc_megakernel", txt)
        self.assertIn("memory_order_release", txt)
        self.assertIn("memory_order_acquire", txt)


if __name__ == "__main__":
    unittest.main()
