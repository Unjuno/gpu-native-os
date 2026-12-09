"""Bit-exact mod 2^64 oracle verification tests for v8.4 GNO-SCC-TRIANGULAR-IR."""

import unittest

from experiments.v84.runtime import (
    CONST_LANE,
    GnoV84CostModel,
    GnoV84Runtime,
    MODE_AUTO,
    MODE_DIRECT,
    MODE_SCC_TRI,
    MODE_V83_WCC,
    OP_ADD,
    OP_ADDI,
    OP_LOADI,
    OP_MAC,
    OP_MOV,
    OP_MULI,
    OP_SUB,
    OP_SWAP,
    make_directed_dag_loop,
    make_mixed_dag_program,
    pure_python_oracle_hash,
)


class TestV84SccTriangularIR(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV84Runtime()

    def _assert_loop_exact(self, prog, iters_list, batch_size=37, tx_abort_every=10, seed=77):
        for T in iters_list:
            oracle = pure_python_oracle_hash(prog, T, batch_size, tx_abort_every, seed)
            for mode in (MODE_DIRECT, MODE_V83_WCC, MODE_SCC_TRI, MODE_AUTO):
                res = self.rt.run_loop(prog, T, batch_size, mode, tx_abort_every=tx_abort_every, seed=seed)
                self.assertEqual(
                    res.state_xor_64,
                    oracle,
                    f"Mismatch at T={T}, mode={mode}: got {res.state_xor_64:#x} vs oracle {oracle:#x}",
                )

    def test_fanout_dag_exact_and_scc_decomposition(self) -> None:
        """1 hub of 8 -> 7 workers of 8 (d=63): WCC collapses to 1, SCC decomposes to 8 (15 reach blocks)."""
        sizes = [8, 8, 8, 8, 8, 8, 8, 7]
        edges = [(0, i) for i in range(1, 8)]
        prog = make_directed_dag_loop(sizes, edges, n_instr=128, seed=101)
        self._assert_loop_exact(prog, [1, 2, 3, 4, 7, 16, 63, 64])

        r_wcc = self.rt.run_loop(prog, 16, 37, MODE_V83_WCC)
        r_scc = self.rt.run_loop(prog, 16, 37, MODE_SCC_TRI)
        self.assertEqual(r_wcc.n_sccs, 1)
        self.assertEqual(r_scc.n_sccs, 8)
        self.assertEqual(r_scc.n_reach_blocks, 15)

    def test_chain_and_diamond_and_pipelines_exact(self) -> None:
        """Scrambled 8-stage chain, diamond DAG, and 4 parallel 2-stage pipelines."""
        chain = make_directed_dag_loop([8, 8, 8, 8, 8, 8, 8, 7], [(i, i + 1) for i in range(7)], 128, seed=102)
        self._assert_loop_exact(chain, [1, 2, 5, 16, 33])
        r_chain = self.rt.run_loop(chain, 16, 37, MODE_SCC_TRI)
        self.assertEqual(r_chain.n_sccs, 8)
        self.assertEqual(r_chain.n_reach_blocks, 36)  # 8 * 9 / 2

        diamond = make_directed_dag_loop(
            [7, 8, 8, 8, 8, 8, 8, 8],
            [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6), (6, 7)],
            128,
            seed=103,
        )
        self._assert_loop_exact(diamond, [1, 3, 12, 31])

        pipes = make_directed_dag_loop([8, 8, 8, 8, 8, 8, 8, 7], [(0, 1), (2, 3), (4, 5), (6, 7)], 128, seed=104)
        self._assert_loop_exact(pipes, [1, 4, 17])
        r_pipes_wcc = self.rt.run_loop(pipes, 16, 37, MODE_V83_WCC)
        r_pipes_scc = self.rt.run_loop(pipes, 16, 37, MODE_SCC_TRI)
        self.assertEqual(r_pipes_wcc.n_sccs, 4)
        self.assertEqual(r_pipes_scc.n_sccs, 8)
        self.assertEqual(r_pipes_scc.n_reach_blocks, 12)

    def test_edge_opcodes_swap_loadi_const_lane(self) -> None:
        """Verify SWAP (bidirectional), LOADI (kill), and MOV/ADD/SUB/MAC from CONST_LANE=63."""
        prog = [
            (OP_ADDI, 0, 0, 13),
            (OP_MULI, 1, 0, 7),
            (OP_SWAP, 0, 1, 0),
            (OP_MOV, 2, CONST_LANE, 0),
            (OP_ADD, 2, 0, 0),
            (OP_SUB, 3, 2, 0),
            (OP_MAC, 3, CONST_LANE, 99),
            (OP_LOADI, 4, 0, 0xDEADBEEF12345678),
            (OP_ADD, 5, 4, 0),
            (OP_ADD, 5, 3, 0),
            (OP_MOV, 6, 5, 0),
            (OP_SUB, 6, CONST_LANE, 0),
        ]
        self._assert_loop_exact(prog, [1, 2, 5, 19], batch_size=25, tx_abort_every=7, seed=99)

    def test_mixed_ir_directed_dag_exact(self) -> None:
        """Verify mixed linear/non-linear IR with directed fan-out and chain spans."""
        prog = make_mixed_dag_program([8, 8, 8, 8, 8, 8, 8, 7], [(0, i) for i in range(1, 8)], 128, 3, seed=205)
        oracle = pure_python_oracle_hash(prog, 1, 37, 10, 55)
        for mode in (MODE_DIRECT, MODE_V83_WCC, MODE_SCC_TRI, MODE_AUTO):
            res = self.rt.run_mixed_ir(prog, 37, mode, tx_abort_every=10, seed=55)
            self.assertEqual(res.state_xor_64, oracle, f"Mixed IR mismatch for mode={mode}")

    def test_cost_model_override_controls_auto_gate(self) -> None:
        """Verify custom GnoV84CostModel parameters steer MODE_AUTO cleanly."""
        prog = make_directed_dag_loop([63], [], n_instr=128, seed=105)
        strict_cm = GnoV84CostModel(w_sq_milli=50000, w_apply_milli=50000, w_compile_milli=50000)
        permissive_cm = GnoV84CostModel(w_sq_milli=1, w_apply_milli=1, w_compile_milli=1)
        r_strict = self.rt.run_loop(prog, 16, 64, MODE_AUTO, cost_model=strict_cm)
        r_perm = self.rt.run_loop(prog, 16, 64, MODE_AUTO, cost_model=permissive_cm)
        self.assertEqual(r_strict.mode_selected, MODE_DIRECT)
        self.assertEqual(r_perm.mode_selected, MODE_SCC_TRI)
        self.assertEqual(r_strict.state_xor_64, r_perm.state_xor_64)


if __name__ == "__main__":
    unittest.main()
