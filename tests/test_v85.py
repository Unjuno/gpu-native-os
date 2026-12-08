import unittest
import numpy as np

from experiments.v85.spatial_sched_experiment import (
    COEFF_A,
    COEFF_B,
    SpatialWorkload,
    auto_spatial_router,
    build_workload_arrays,
    ensure_lib,
    eval_spatial_c,
    python_spatial_oracle,
)


class TestGnoV85SpatialPartitionSched(unittest.TestCase):
    def test_v85_bit_exact_oracle_across_all_3_modes_and_patterns(self):
        lib = ensure_lib()
        for pat in ("uniform", "prefix_heavy_80_20", "suffix_heavy_80_20", "ramp_linear", "tail_spike_90_10"):
            w = SpatialWorkload(f"t_{pat}", "test", 37, pat, 5, 29, 9001, 3)
            in_buf, steps = build_workload_arrays(w)
            py_digest = python_spatial_oracle(in_buf, steps, COEFF_A, COEFF_B)
            for mode in (0, 1, 2):
                res = eval_spatial_c(lib, in_buf, steps, mode, chunk_size=4, repeats=3, trials=2)
                self.assertEqual(
                    res["digest"],
                    py_digest,
                    f"Oracle mismatch on pattern={pat} mode={mode}",
                )

    def test_v85_adversarial_edge_values_and_odd_actor_counts(self):
        lib = ensure_lib()
        # Odd actor count N=13, edge 64-bit values (0, 1, 2^63, 2^64-1), and zero-step actors
        N = 13
        in_buf = np.zeros(N * 8, dtype=np.uint64)
        edges = [0, 1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1, 0xFFFFFFFF, 0x100000000, 0xDEADBEEFCAFEBABE]
        for i in range(N):
            for j in range(8):
                in_buf[i * 8 + j] = edges[(i + j) % len(edges)]
        steps = np.array([0, 1, 0, 17, 2, 0, 31, 4, 1, 0, 19, 3, 7], dtype=np.int32)
        py_digest = python_spatial_oracle(in_buf, steps, COEFF_A, COEFF_B)
        for mode in (0, 1, 2):
            res = eval_spatial_c(lib, in_buf, steps, mode, chunk_size=3, repeats=2, trials=2)
            self.assertEqual(res["digest"], py_digest)

    def test_v85_work_stealing_reduces_skew_imbalance_and_router_gates_micro_wave(self):
        lib = ensure_lib()
        w_skew = SpatialWorkload("t_skew", "test", 512, "prefix_heavy_80_20", 12, 180, 8888, 15)
        in_buf, steps = build_workload_arrays(w_skew)
        r_static = eval_spatial_c(lib, in_buf, steps, 1, chunk_size=16, repeats=15, trials=3)
        r_steal = eval_spatial_c(lib, in_buf, steps, 2, chunk_size=8, repeats=15, trials=3)
        self.assertEqual(r_static["digest"], r_steal["digest"])
        # Static 50/50 must suffer severe imbalance (>=1.40), while work-stealing must balance (<1.20)
        self.assertGreaterEqual(r_static["load_imbalance"], 1.40)
        self.assertLessEqual(r_steal["load_imbalance"], 1.20)

        # Router must route micro-wave to 1W and skewed large wave to 2W work-stealing
        micro_steps = np.full(16, 4, dtype=np.int32)
        m_micro, _ = auto_spatial_router(micro_steps, w_star=16384.0, imb_star=1.15)
        self.assertEqual(m_micro, 0)
        m_skew, _ = auto_spatial_router(steps, w_star=16384.0, imb_star=1.15)
        self.assertEqual(m_skew, 2)


if __name__ == "__main__":
    unittest.main()
