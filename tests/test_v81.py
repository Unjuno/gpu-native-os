"""Unit tests for GPU-Native OS v8.1 (`GNO-DAG-SCHED-OPT`)."""
import os
import unittest

import numpy as np

from experiments.v81.dag_sched_experiment import (
    DIR,
    MASK64,
    build_workloads,
    ensure_lib,
    eval_dag_c,
    make_c_nodes,
    python_dag_oracle,
)


class TestGnoV81DagSchedOpt(unittest.TestCase):
    def test_v81_bit_exact_across_all_dag_modes_and_unbounded_recompute_detection(self) -> None:
        lib = ensure_lib()
        dags = build_workloads(vec_len=256)
        rng = np.random.default_rng(8199)
        root_in = rng.integers(0, MASK64, size=256, dtype=np.uint64)

        for dag in dags:
            c_nodes = make_c_nodes(dag)
            oracle_h = python_dag_oracle(dag, root_in)

            r_naive = eval_dag_c(lib, c_nodes, len(dag.nodes), root_in, 0, repeats=2, trials=2)
            r_level = eval_dag_c(lib, c_nodes, len(dag.nodes), root_in, 1, repeats=2, trials=2)
            r_unbnd = eval_dag_c(lib, c_nodes, len(dag.nodes), root_in, 2, repeats=2, trials=2)
            r_bound = eval_dag_c(lib, c_nodes, len(dag.nodes), root_in, 3, tile_len=64, max_fuse_depth=8, max_dup_fanout=1, repeats=2, trials=2)

            self.assertEqual(r_naive["sink_digest"], oracle_h, f"naive mismatch on {dag.name}")
            self.assertEqual(r_level["sink_digest"], oracle_h, f"level mismatch on {dag.name}")
            self.assertEqual(r_unbnd["sink_digest"], oracle_h, f"unbounded mismatch on {dag.name}")
            self.assertEqual(r_bound["sink_digest"], oracle_h, f"bounded mismatch on {dag.name}")

            self.assertLess(r_level["barriers"], r_naive["barriers"])
            self.assertLess(r_bound["global_mem_bytes"], r_naive["global_mem_bytes"])

            if dag.name == "train_diamond_fanout":
                self.assertGreater(r_unbnd["recompute_ratio"], 1.5)
                self.assertAlmostEqual(r_bound["recompute_ratio"], 1.0, places=6)

    def test_v81_cuda_reference_backend_present(self) -> None:
        cu_path = os.path.join(DIR, "gno_v81_dag_wave_sched.cu")
        self.assertTrue(os.path.exists(cu_path))
        with open(cu_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("gno_v81_fused_chain_kernel", src)


if __name__ == "__main__":
    unittest.main()
