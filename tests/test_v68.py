"""Unit, conservation, and bit-exact serializability tests for v6.8 (`GNO-DET-OCC`)."""
import unittest

from experiments.v68.runtime import GnoV68DetOccKernel, eval_det_occ_python_oracle


class TestGnoV68DetOcc(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV68DetOccKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v68_conservation_and_det_wave_bit_exact_serializability(self) -> None:
        for wl in ("uniform_low", "zipf_med", "hotspot_extreme"):
            oracle = eval_det_occ_python_oracle(workload=wl, n_tx=4096, seed=4801, work_iters=8)
            # Conservation check across all 4 engines (including non-deterministic 2PL & OCC-CAS)
            for mode in ("posix_2pl_2w", "gno_occ_cas_2w", "gno_det_wave_1w", "gno_det_wave_2w"):
                r = self.k.run_bench(mode=mode, workload=wl, n_tx=4096, seed=4801, config={"wave_size": 256, "work_iters": 8})
                self.assertEqual(r["total_sum_64"], oracle["expected_sum_64"], f"{wl}/{mode} conservation")
                self.assertEqual(r["tx_committed"] + r["tx_overdraft_rejected"], 4096)
                if mode in ("gno_det_wave_1w", "gno_det_wave_2w"):
                    self.assertEqual(r["state_xor_64"], oracle["state_xor_64"], f"{wl}/{mode} serializability")
                    self.assertEqual(r["tx_committed"], oracle["tx_committed"])
                    self.assertEqual(r["tx_overdraft_rejected"], oracle["tx_overdraft_rejected"])
                    self.assertEqual(r["occ_aborts"], 0)
                    self.assertEqual(r["mutex_acquires"], 0)

    def test_v68_wave_size_invariance(self) -> None:
        oracle = eval_det_occ_python_oracle(workload="hotspot_extreme", n_tx=2048, seed=4899, work_iters=4)
        for ws in (16, 64, 256, 1024):
            r = self.k.run_bench(
                mode="gno_det_wave_2w", workload="hotspot_extreme", n_tx=2048, seed=4899,
                config={"wave_size": ws, "work_iters": 4},
            )
            self.assertEqual(r["state_xor_64"], oracle["state_xor_64"], f"ws={ws}")
            self.assertEqual(r["total_sum_64"], oracle["expected_sum_64"])
            self.assertEqual(r["occ_aborts"], 0)


if __name__ == "__main__":
    unittest.main()
