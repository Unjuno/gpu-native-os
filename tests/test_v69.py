"""Unit, non-multiple-of-8 tail, and adaptive dispatcher tests for v6.9 (`GNO-ADAPT-WAVE`)."""
import unittest

from experiments.v69.runtime import GnoV69AdaptWaveKernel, eval_det_occ_python_oracle


class TestGnoV69AdaptWave(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV69AdaptWaveKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v69_avx512_simt_bit_exact_including_non_multiple_of_8_tail(self) -> None:
        # n_tx = 4099 tests non-multiple-of-8 scalar tail fallback alongside AVX-512DQ 8-wide lanes
        for wl in ("zipf_med", "hotspot_extreme"):
            for wi in (4, 16, 64):
                oracle = eval_det_occ_python_oracle(workload=wl, n_tx=4099, seed=4901, work_iters=wi)
                for mode in ("scalar_wave_1w", "vec_wave_1w", "vec_wave_2w", "adapt_wave"):
                    r = self.k.run_bench(
                        mode=mode, workload=wl, n_tx=4099, seed=4901,
                        config={"wave_size": 256, "work_iters": wi, "work_threshold": 100_000},
                    )
                    self.assertEqual(r["state_xor_64"], oracle["state_xor_64"], f"{wl}/{mode}/wi={wi}")
                    self.assertEqual(r["total_sum_64"], oracle["expected_sum_64"])
                    self.assertEqual(r["tx_committed"], oracle["tx_committed"])
                    self.assertEqual(r["tx_overdraft_rejected"], oracle["tx_overdraft_rejected"])
                    self.assertEqual(r["mutex_acquires"], 0)

    def test_v69_adaptive_dispatcher_switches_at_threshold(self) -> None:
        r_low = self.k.run_bench(
            mode="adapt_wave", workload="zipf_med", n_tx=4096, seed=4901,
            config={"wave_size": 256, "work_iters": 4, "work_threshold": 100_000},
        )
        r_high = self.k.run_bench(
            mode="adapt_wave", workload="zipf_med", n_tx=4096, seed=4901,
            config={"wave_size": 256, "work_iters": 64, "work_threshold": 100_000},
        )
        self.assertEqual(r_low["workers_used"], 1)
        self.assertEqual(r_high["workers_used"], 2)


if __name__ == "__main__":
    unittest.main()
