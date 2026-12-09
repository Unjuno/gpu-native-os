"""Unit tests and bit-exact Pure-Python oracle verification for v8.5 GNO-SCC-DYADIC-IR."""

from __future__ import annotations

import unittest

from experiments.v85.runtime import (
    GnoV85CostModel,
    GnoV85Runtime,
    MODE_AUTO,
    MODE_DIRECT_DIV,
    MODE_MONO_DYADIC,
    MODE_SCC_BUCKET,
    MODE_SCC_DYADIC,
    MODE_SIMT_PRED,
    OP_ADDI,
    OP_LOADI,
    OP_MAC,
    OP_MOV,
    OP_MULI,
    OP_SUB,
    OP_SWAP,
    build_chain_dag,
    build_fanout_dag,
    build_monolithic_scc,
    build_pipelines_dag,
    build_tree_dag,
    build_wcc_blocks,
    gen_trip_counts,
    pure_python_divergent_oracle_hash,
)


class TestV85SccDyadicIR(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV85Runtime()

    def _assert_all_modes_match_oracle(
        self,
        body,
        trip_counts,
        tx_abort_every: int = 10,
        seed: int = 42,
    ) -> dict:
        oracle_xor = pure_python_divergent_oracle_hash(
            body, trip_counts, tx_abort_every=tx_abort_every, seed=seed
        )
        results = {}
        for mode in (
            MODE_DIRECT_DIV,
            MODE_SIMT_PRED,
            MODE_MONO_DYADIC,
            MODE_SCC_DYADIC,
            MODE_SCC_BUCKET,
            MODE_AUTO,
        ):
            r = self.rt.run_divergent_bench(
                body,
                trip_counts,
                mode=mode,
                tx_abort_every=tx_abort_every,
                seed=seed,
            )
            self.assertEqual(
                r.state_xor_64,
                oracle_xor,
                f"Oracle mismatch on mode={mode} (sel={r.mode_selected}): "
                f"got 0x{r.state_xor_64:016x}, expected 0x{oracle_xor:016x}",
            )
            results[mode] = r
        return results

    def test_01_fanout_scrambled_all_modes_oracle(self) -> None:
        body = build_fanout_dag(n_leaves=7, block_size=8, seed=101, scramble_seed=777)
        trips = gen_trip_counts("zipf_1_1024", batch_size=64, seed=11)
        res = self._assert_all_modes_match_oracle(body, trips, tx_abort_every=10, seed=42)
        self.assertEqual(res[MODE_SCC_DYADIC].n_sccs, 8)
        self.assertEqual(res[MODE_SCC_DYADIC].max_scc_dim, 8)
        self.assertEqual(res[MODE_SCC_DYADIC].n_reach_blocks, 15)  # 8 diag + 7 root->leaf

    def test_02_chain_scrambled_all_modes_oracle(self) -> None:
        body = build_chain_dag(n_stages=8, block_size=8, seed=102, scramble_seed=888)
        trips = gen_trip_counts("prio4_highpop", batch_size=64, seed=12)
        res = self._assert_all_modes_match_oracle(body, trips, tx_abort_every=7, seed=43)
        self.assertEqual(res[MODE_SCC_DYADIC].n_sccs, 8)
        self.assertEqual(res[MODE_SCC_DYADIC].n_reach_blocks, 36)  # 8*(8+1)/2
        self.assertEqual(res[MODE_SCC_BUCKET].n_unique_t, 4)

    def test_03_pipelines_scrambled_all_modes_oracle(self) -> None:
        body = build_pipelines_dag(n_pipes=4, block_size=8, seed=103, scramble_seed=999)
        trips = gen_trip_counts("heavy_tail_5pct", batch_size=64, seed=13)
        res = self._assert_all_modes_match_oracle(body, trips, tx_abort_every=10, seed=44)
        self.assertEqual(res[MODE_SCC_DYADIC].n_sccs, 8)
        self.assertEqual(res[MODE_SCC_DYADIC].n_reach_blocks, 12)  # 8 diag + 4 edges

    def test_04_tree_scrambled_all_modes_oracle(self) -> None:
        body = build_tree_dag(seed=104, scramble_seed=555)
        trips = gen_trip_counts("bimodal_2_1023", batch_size=64, seed=14)
        res = self._assert_all_modes_match_oracle(body, trips, tx_abort_every=5, seed=45)
        self.assertEqual(res[MODE_SCC_DYADIC].n_sccs, 8)
        self.assertEqual(res[MODE_SCC_DYADIC].n_reach_blocks, 18)  # 8 diag + 6 direct + 4 grand

    def test_05_wcc_blocks_all_modes_oracle(self) -> None:
        body = build_wcc_blocks(n_blocks=8, block_size=8, seed=105, scramble_seed=321)
        trips = gen_trip_counts("uniform_1_1023", batch_size=48, seed=15)
        res = self._assert_all_modes_match_oracle(body, trips, tx_abort_every=0, seed=46)
        self.assertEqual(res[MODE_SCC_DYADIC].n_sccs, 8)
        self.assertEqual(res[MODE_SCC_DYADIC].n_reach_blocks, 8)

    def test_06_monolithic_scc_all_modes_oracle(self) -> None:
        body = build_monolithic_scc(dim=63, seed=106, scramble_seed=123)
        trips = gen_trip_counts("prio4_highpop", batch_size=32, seed=16)
        res = self._assert_all_modes_match_oracle(body, trips, tx_abort_every=10, seed=47)
        self.assertEqual(res[MODE_SCC_DYADIC].n_sccs, 1)
        self.assertEqual(res[MODE_SCC_DYADIC].max_scc_dim, 63)

    def test_07_edge_zero_one_and_non_power_of_two_batch(self) -> None:
        body = [
            (OP_LOADI, 0, 0, 0x123456789ABCDEF1),
            (OP_MULI, 1, 0, 5),
            (OP_ADDI, 1, 0, 17),
            (OP_MAC, 2, 1, 3),
            (OP_MOV, 3, 2, 0),
            (OP_SUB, 4, 3, 0),
            (OP_SWAP, 4, 5, 0),
            (OP_MAC, 5, 0, 7),
        ]
        # Non-power-of-two batch B=17 with zeros, ones, powers of 2, and high-popcount
        trips = [0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 63, 127, 255, 511, 1023, 0, 42]
        self._assert_all_modes_match_oracle(body, trips, tx_abort_every=3, seed=99)

    def test_08_all_zero_trip_counts(self) -> None:
        body = build_fanout_dag(n_leaves=3, block_size=8, seed=201)
        trips = [0] * 32
        self._assert_all_modes_match_oracle(body, trips, tx_abort_every=10, seed=100)

    def test_09_max_16bit_trip_count_consistency(self) -> None:
        """Verify T_b = 65535 (full 16-bit popcount=16) matches across C modes."""
        body = build_pipelines_dag(n_pipes=2, block_size=6, seed=303, scramble_seed=44)
        trips = [0, 1, 255, 4095, 32768, 65535, 65535, 1024]
        ref = self.rt.run_divergent_bench(body, trips, mode=MODE_DIRECT_DIV, tx_abort_every=4, seed=7)
        for mode in (MODE_MONO_DYADIC, MODE_SCC_DYADIC, MODE_SCC_BUCKET, MODE_AUTO):
            r = self.rt.run_divergent_bench(body, trips, mode=mode, tx_abort_every=4, seed=7)
            self.assertEqual(r.state_xor_64, ref.state_xor_64, f"Mismatch at T=65535 mode={mode}")

    def test_10_batch_size_one_and_full_abort(self) -> None:
        body = build_chain_dag(n_stages=4, block_size=6, seed=404)
        self._assert_all_modes_match_oracle(body, [37], tx_abort_every=0, seed=8)
        self._assert_all_modes_match_oracle(body, [37], tx_abort_every=1, seed=8)

    def test_11_auto_selects_direct_on_tiny_t(self) -> None:
        body = build_monolithic_scc(dim=63, seed=106)
        trips = gen_trip_counts("tiny_t0_3", batch_size=1024, seed=55)
        r = self.rt.run_divergent_bench(body, trips, mode=MODE_AUTO, tx_abort_every=10, seed=42)
        self.assertEqual(r.mode_selected, MODE_DIRECT_DIV)

    def test_12_auto_selects_bucket_on_prio4_and_dyadic_on_uniform(self) -> None:
        body = build_fanout_dag(n_leaves=7, block_size=8, seed=101)
        r_prio = self.rt.run_divergent_bench(
            body,
            gen_trip_counts("prio4_highpop", batch_size=1024, seed=55),
            mode=MODE_AUTO,
            tx_abort_every=10,
            seed=42,
        )
        r_unif = self.rt.run_divergent_bench(
            body,
            gen_trip_counts("uniform_1_1023", batch_size=1024, seed=55),
            mode=MODE_AUTO,
            tx_abort_every=10,
            seed=42,
        )
        self.assertEqual(r_prio.mode_selected, MODE_SCC_BUCKET)
        self.assertEqual(r_unif.mode_selected, MODE_SCC_DYADIC)

    def test_13_custom_cost_params_override(self) -> None:
        body = build_fanout_dag(n_leaves=7, block_size=8, seed=101)
        trips = gen_trip_counts("prio4_highpop", batch_size=256, seed=55)
        # Disallow bucket by setting max_bucket_u=1
        cm = GnoV85CostModel(w_sq_milli=1800, w_apply_milli=650, w_gather_milli=500, max_bucket_u=1)
        r = self.rt.run_divergent_bench(body, trips, mode=MODE_AUTO, cost_model=cm)
        self.assertEqual(r.mode_selected, MODE_SCC_DYADIC)


if __name__ == "__main__":
    unittest.main()
