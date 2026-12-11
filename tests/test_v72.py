"""End-to-End 3-Stage Causal Hybrid OS Equivalence Tests (POSIX+Scalar == GNO-v72 1w == GNO-v72 2w == Pure-Python Oracle)."""
from __future__ import annotations

import unittest

from experiments.v67.runtime import calibrate_asid_lpt_map, compile_v67_epochs
from experiments.v72.hybrid_os import (
    GnoV72HybridOS,
    eval_v72_hybrid_oracle,
    generate_v72_hybrid_workload,
)


class TestGnoV72HybridOS(unittest.TestCase):
    def test_v72_causal_three_stage_bit_exactness(self) -> None:
        """All 3 causal stages (OS IPC/Crash-Rec -> Affine Matrix Scheduler -> KV Commit) match Pure-Python oracle 0/N across POSIX+Scalar, Hybrid 1w, and Hybrid 2w."""
        wl = generate_v72_hybrid_workload(
            n_os_ops=4_096,
            sched_dim=16,
            sched_ops_per_tick=64,
            sched_ticks=64,
            seed=7299,
        )
        oracle = eval_v72_hybrid_oracle(wl, verify_full_sched_python=True)
        eng = GnoV72HybridOS()

        r_base = eng.run_baseline_posix_scalar(wl)
        self.assertEqual(r_base["hybrid_digest"], oracle["hybrid_digest"])

        asid_map = calibrate_asid_lpt_map(wl["train_os"], n_shards=2)
        c1 = compile_v67_epochs(wl["stage1_ops"], n_shards=1, routing_mode="asid_lpt")
        c2 = compile_v67_epochs(wl["stage1_ops"], n_shards=2, routing_mode="asid_lpt", asid_map=asid_map)

        r_h1 = eng.run_hybrid_gno(wl, c1, n_shards=1)
        r_h2 = eng.run_hybrid_gno(wl, c2, n_shards=2)
        self.assertEqual(r_h1["hybrid_digest"], oracle["hybrid_digest"])
        self.assertEqual(r_h2["hybrid_digest"], oracle["hybrid_digest"])
        self.assertEqual(r_h1["sched_hash"], oracle["sched_hash"])
        self.assertEqual(r_h2["sched_hash"], oracle["sched_hash"])


if __name__ == "__main__":
    unittest.main()
