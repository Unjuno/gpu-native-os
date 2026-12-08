"""Unit & invariant test suite for GPU-Native OS v7.1 (`GNO-COMPACT16`)."""
import unittest

from experiments.v71.runtime import GnoV71NativeKernel, eval_compact16_python_oracle


class TestV71Compact16(unittest.TestCase):
    def test_oracle_bit_exact_all_h1_h2_h3_and_ways(self) -> None:
        k71 = GnoV71NativeKernel()
        try:
            for reg in (0, 1, 2):
                orc = eval_compact16_python_oracle(n_ops=4096, regime=reg, seed=4601)
                for bw in (8, 16):
                    for h1 in (0, 1):
                        for h2 in (0, 1):
                            for h3 in (0, 1):
                                r = k71.run_compact16_bench(
                                    "v71_compact16_avx512", 2, 4096, reg, 4601,
                                    {
                                        "bucket_way": bw,
                                        "simd_rwhaz_mode": h1,
                                        "epoch_only_bm_mode": h2,
                                        "rec_dense_ptr_mode": h3,
                                    },
                                )
                                self.assertEqual(r["read_xor_64"], orc["read_xor_64"])
                                self.assertEqual(r["ipc_xor_64"], orc["ipc_xor_64"])
                                self.assertEqual(r["recovered_xor_64"], orc["recovered_xor_64"])
                                self.assertEqual(r["fault_cnt"], orc["fault_cnt"])
                                self.assertEqual(r["cap_fault_cnt"], orc["cap_fault_cnt"])
                for fg in (0, 1, 2):
                    r = k71.run_compact16_bench(
                        "v71_compact16_avx512", 2, 4096, reg, 4601,
                        {"filter_gran": fg, "simd_rwhaz_mode": 1, "epoch_only_bm_mode": 1, "rec_dense_ptr_mode": 1},
                    )
                    self.assertEqual(r["read_xor_64"], orc["read_xor_64"])
                    self.assertEqual(r["recovered_xor_64"], orc["recovered_xor_64"])
        finally:
            k71.close()

    def test_h2_epoch_only_bm_exact_metadata_and_telemetry(self) -> None:
        k71 = GnoV71NativeKernel()
        try:
            for reg in (0, 1, 2):
                r_base = k71.run_compact16_bench(
                    "v71_compact16_avx512", 1, 46_080, reg, 4601,
                    {"simd_rwhaz_mode": 0, "epoch_only_bm_mode": 0, "rec_dense_ptr_mode": 0},
                )
                r_all = k71.run_compact16_bench(
                    "v71_compact16_avx512", 1, 46_080, reg, 4601,
                    {"simd_rwhaz_mode": 1, "epoch_only_bm_mode": 1, "rec_dense_ptr_mode": 1},
                )
                for fld in ("read_xor_64", "ipc_xor_64", "recovered_xor_64",
                            "pages_promoted_exec", "pages_promoted_rec",
                            "retained_bytes", "written_bytes", "compactions",
                            "rw_split_batches_fast", "rw_split_batches_hazard"):
                    self.assertEqual(r_all[fld], r_base[fld], f"reg={reg} {fld} mismatch")
                if reg in (0, 1):
                    self.assertGreater(r_all["simd_rwhaz_batches"], 0)
                if reg in (0, 2):
                    self.assertGreater(r_all["epoch_only_bm_folds"], 0)
                    self.assertGreater(r_all["rec_dense_ptr_hits"], 0)
        finally:
            k71.close()


if __name__ == "__main__":
    unittest.main()
