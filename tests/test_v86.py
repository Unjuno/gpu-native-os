"""Unit tests and independent Pure-Python exact mod-2^64 oracle verification for v8.6 GNO-SCC-HYBRID4-IR."""

from __future__ import annotations

import unittest

from experiments.v85.runtime import (
    build_fanout_dag,
    build_monolithic_scc,
    gen_trip_counts,
)
from experiments.v86.runtime import (
    GnoV86CostModel,
    GnoV86Runtime,
    MODE_AUTO3_V85,
    MODE_AUTO4,
    MODE_DIRECT_DIV,
    MODE_MONO_DYADIC,
    MODE_SCC_BUCKET,
    MODE_SCC_DYADIC,
    MODE_SIMT_PRED,
    build_mixed_os_program,
    pure_python_mixed_oracle_hash,
)


class TestV86SccHybrid4IR(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV86Runtime()

    def _assert_mixed_oracle(self, segs, batch_size: int, tx_abort_every: int = 10, seed: int = 42) -> dict:
        oracle_xor = pure_python_mixed_oracle_hash(
            segs, batch_size=batch_size, tx_abort_every=tx_abort_every, seed=seed
        )
        results = {}
        for mode in (
            MODE_DIRECT_DIV,
            MODE_SIMT_PRED,
            MODE_MONO_DYADIC,
            MODE_SCC_DYADIC,
            MODE_SCC_BUCKET,
            MODE_AUTO3_V85,
            MODE_AUTO4,
        ):
            r = self.rt.run_mixed_program(
                segs, batch_size=batch_size, mode=mode, tx_abort_every=tx_abort_every, seed=seed
            )
            self.assertEqual(
                r.state_xor_64,
                oracle_xor,
                f"Mixed oracle mismatch mode={mode}: got 0x{r.state_xor_64:016x}, expected 0x{oracle_xor:016x}",
            )
            results[mode] = r
        return results

    def test_01_auto4_selects_simt_on_tiny_t_across_topologies(self) -> None:
        trips = gen_trip_counts("tiny_t0_3", batch_size=1024, seed=77)
        for body in (
            build_fanout_dag(7, 8, seed=101, scramble_seed=5),
            build_monolithic_scc(63, seed=106, scramble_seed=6),
        ):
            r = self.rt.run_divergent_bench(body, trips, mode=MODE_AUTO4, tx_abort_every=10, seed=42)
            self.assertEqual(r.mode_selected, MODE_SIMT_PRED)

    def test_02_mixed_fanout_program_oracle_and_3_distinct_tiers(self) -> None:
        B = 48
        segs = build_mixed_os_program("fanout_mixed", batch_size=B, seed=7100)
        res = self._assert_mixed_oracle(segs, batch_size=B, tx_abort_every=10, seed=51)
        self.assertEqual(res[MODE_AUTO4].n_segments, 5)
        self.assertEqual(res[MODE_AUTO4].n_linear_segments, 3)

    def test_03_mixed_fanout_b1024_uses_simt_bucket_dyadic(self) -> None:
        """At B=1024, the 5-segment mixed OS kernel should dispatch 3 distinct tiers:
        seg 0 (tiny_t0_3) -> simt_pred, seg 2 (prio4_highpop) -> scc_bucket, seg 4 (uniform_1_1023) -> scc_dyadic.
        """
        B = 1024
        segs = build_mixed_os_program("fanout_mixed", batch_size=B, seed=7200)
        r_ref = self.rt.run_mixed_program(segs, batch_size=B, mode=MODE_DIRECT_DIV, tx_abort_every=10, seed=52)
        r_a4 = self.rt.run_mixed_program(segs, batch_size=B, mode=MODE_AUTO4, tx_abort_every=10, seed=52)
        self.assertEqual(r_a4.state_xor_64, r_ref.state_xor_64)
        self.assertEqual(r_a4.n_tier_simt, 1)
        self.assertEqual(r_a4.n_tier_bucket, 1)
        self.assertEqual(r_a4.n_tier_dyadic, 1)

    def test_04_mixed_pipelines_wcc_chain_mono_oracle(self) -> None:
        B = 32
        for name in ("pipelines_mixed", "wcc_mixed", "chain_mixed", "mono_mixed", "mono_short_barrier_heavy"):
            segs = build_mixed_os_program(name, batch_size=B, seed=7300)
            self._assert_mixed_oracle(segs, batch_size=B, tx_abort_every=7, seed=53)

    def test_05_mixed_non_power_of_two_batch_and_zero_abort(self) -> None:
        B = 19
        segs = build_mixed_os_program("wcc_mixed", batch_size=B, seed=7400)
        self._assert_mixed_oracle(segs, batch_size=B, tx_abort_every=0, seed=54)
        self._assert_mixed_oracle(segs, batch_size=B, tx_abort_every=1, seed=54)

    def test_06_custom_cost_model_steers_simt_vs_direct(self) -> None:
        body = build_monolithic_scc(63, seed=106)
        trips = gen_trip_counts("tiny_t0_3", batch_size=256, seed=88)
        cm_high_simt = GnoV86CostModel(w_simt_milli=5000, w_sq_milli=600, w_apply_milli=200, w_gather_milli=250, max_bucket_u=32)
        r = self.rt.run_divergent_bench(body, trips, mode=MODE_AUTO4, cost_model=cm_high_simt)
        self.assertNotEqual(r.mode_selected, MODE_SIMT_PRED)


if __name__ == "__main__":
    unittest.main()
