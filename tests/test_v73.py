"""Unit & Flat-Bytecode VM Equivalence Tests for GPU-Native OS v7.3 (`GNO-DAG-FUSION-73`)."""
from __future__ import annotations

import unittest

from experiments.v73.dag_compiler import (
    GnoV73DAGCompiler,
    eval_v73_flat_vm_oracle,
    generate_v73_mixed_bytecode,
)


class TestGnoV73DAGFusion(unittest.TestCase):
    def test_v73_automatic_dag_loop_fusion_matches_flat_python_vm(self) -> None:
        """Compiled DAG (automatic loop detection + v6.8 OS + v7.1 Matrix-ISA) matches raw flat-bytecode Pure-Python VM 0/N across 1w and 2w."""
        insts, reg_dim, est_u = generate_v73_mixed_bytecode(
            n_os_per_phase=512,
            sched_dim=16,
            loop_body_len=16,
            loop_repeats=64,
            n_mixed_phases=2,
            seed=7399,
        )
        oracle = eval_v73_flat_vm_oracle(insts, reg_dim)
        comp = GnoV73DAGCompiler()
        dag = comp.compile_flat_stream(insts, reg_dim)

        self.assertEqual(dag["detected_loops"], 2)
        for opt, nw in ((False, 1), (True, 1), (True, 2)):
            res = comp.execute_dag(dag, est_u, use_optimized=opt, n_shards=nw)
            tag = f"opt={opt} nw={nw}"
            self.assertEqual(res["kv_hash"], oracle["kv_hash"], tag)
            self.assertEqual(res["reg_hash"], oracle["reg_hash"], tag)
            self.assertEqual(res["vm_digest"], oracle["vm_digest"], tag)


if __name__ == "__main__":
    unittest.main()
