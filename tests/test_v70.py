"""Unit & invariant test suite for GPU-Native OS v7.0 (`GNO-STREAM16`)."""
import unittest

from experiments.v70.runtime import GnoV70NativeKernel, eval_stream16_python_oracle


class TestV70Stream16(unittest.TestCase):
    def test_oracle_bit_exact_h1_h2_h3_and_filter_gran(self) -> None:
        k70 = GnoV70NativeKernel()
        try:
            for reg in (0, 1, 2):
                orc = eval_stream16_python_oracle(n_ops=4096, regime=reg, seed=4501)
                for bw in (8, 16):
                    for cfg in (
                        {"stream_rw_mode": 0, "dense_lazy_meta_mode": 0, "rec_stream_mode": 0},
                        {"stream_rw_mode": 1, "dense_lazy_meta_mode": 0, "rec_stream_mode": 0},
                        {"stream_rw_mode": 2, "dense_lazy_meta_mode": 0, "rec_stream_mode": 0},
                        {"stream_rw_mode": 0, "dense_lazy_meta_mode": 1, "rec_stream_mode": 0},
                        {"stream_rw_mode": 0, "dense_lazy_meta_mode": 2, "rec_stream_mode": 0},
                        {"stream_rw_mode": 0, "dense_lazy_meta_mode": 0, "rec_stream_mode": 1},
                        {"stream_rw_mode": 0, "dense_lazy_meta_mode": 0, "rec_stream_mode": 2},
                        {"stream_rw_mode": 1, "dense_lazy_meta_mode": 1, "rec_stream_mode": 1},
                    ):
                        c = dict(cfg)
                        c["bucket_way"] = bw
                        r = k70.run_stream16_bench("v70_stream16_avx512", 2, 4096, reg, 4501, c)
                        self.assertEqual(r["read_xor_64"], orc["read_xor_64"])
                        self.assertEqual(r["ipc_xor_64"], orc["ipc_xor_64"])
                        self.assertEqual(r["recovered_xor_64"], orc["recovered_xor_64"])
                        self.assertEqual(r["fault_cnt"], orc["fault_cnt"])
                        self.assertEqual(r["cap_fault_cnt"], orc["cap_fault_cnt"])
                for fg in (0, 1, 2):
                    r = k70.run_stream16_bench(
                        "v70_stream16_avx512", 2, 4096, reg, 4501,
                        {"filter_gran": fg, "stream_rw_mode": 1, "dense_lazy_meta_mode": 1, "rec_stream_mode": 1},
                    )
                    self.assertEqual(r["read_xor_64"], orc["read_xor_64"])
                    self.assertEqual(r["recovered_xor_64"], orc["recovered_xor_64"])
        finally:
            k70.close()

    def test_h2_lazy_popcnt_exact_metadata_and_telemetry(self) -> None:
        k70 = GnoV70NativeKernel()
        try:
            for reg in (0, 1, 2):
                r_base = k70.run_stream16_bench(
                    "v70_stream16_avx512", 1, 46_080, reg, 4501,
                    {"stream_rw_mode": 0, "dense_lazy_meta_mode": 0, "rec_stream_mode": 0},
                )
                r_lazy = k70.run_stream16_bench(
                    "v70_stream16_avx512", 1, 46_080, reg, 4501,
                    {"stream_rw_mode": 0, "dense_lazy_meta_mode": 1, "rec_stream_mode": 0},
                )
                for fld in ("read_xor_64", "ipc_xor_64", "recovered_xor_64",
                            "pages_promoted_exec", "pages_promoted_rec",
                            "retained_bytes", "written_bytes", "compactions"):
                    self.assertEqual(r_lazy[fld], r_base[fld], f"reg={reg} {fld} mismatch")
                if reg in (0, 2):
                    self.assertGreater(r_lazy["dense_meta_syncs"], 0)

            r_sp = k70.run_stream16_bench(
                "v70_stream16_avx512", 1, 46_080, 1, 4501,
                {"stream_rw_mode": 1, "dense_lazy_meta_mode": 1, "rec_stream_mode": 1},
            )
            self.assertEqual(r_sp["p0_rw_split_asids"], 5)
            self.assertGreater(r_sp["stream_read_miss_keys"], 0)
            self.assertGreater(r_sp["rec_replay_hash_batches"], 0)
            self.assertGreater(r_sp["rec_ver_probe_flushes"], 0)
        finally:
            k70.close()


if __name__ == "__main__":
    unittest.main()
