"""Unit and differential oracle tests for GPU-Native OS v6.5 (`GNO-DAG-COMP`)."""
import os
import tempfile
import unittest

from experiments.v65_dag_comp.experiment import gen_dag_workload
from experiments.v65_dag_comp.runtime import (
    DEFAULT_V65_CFG,
    SCHED_DAG_WAVE,
    SCHED_OPT_SPEC,
    SCHED_SEQ_REF,
    GnoV65NativeKernel,
    emit_v65_cuda_megakernel,
    eval_dag_python_oracle,
)


class TestV65DagComp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernel = GnoV65NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kernel.close()

    def test_all_schedulers_match_python_oracle_and_lossless_roundtrip(self) -> None:
        for style in ("wide_parallel_os", "deep_chain_contention", "sparse_ckpt_burst"):
            dag = gen_dag_workload(seed=3100, style=style, num_tasks=256)
            ref = eval_dag_python_oracle(dag, seed=2901)
            for sm in (SCHED_SEQ_REF, SCHED_OPT_SPEC, SCHED_DAG_WAVE):
                got = self.kernel.run_dag(dag, seed=2901, config=dict(DEFAULT_V65_CFG, sched_mode=sm, workers=2, enable_compress=1))
                self.assertEqual(got["state_xor_64"], ref["state_xor_64"], f"{style} sched={sm} state_xor")
                self.assertEqual(got["task_out_xor_64"], ref["task_out_xor_64"], f"{style} sched={sm} task_xor")
                self.assertEqual(got["roundtrip_ok"], 1)
                self.assertGreater(got["compression_ratio"], 1.5)
                if sm == SCHED_DAG_WAVE:
                    self.assertEqual(got["recomputations"], 0)
                    self.assertEqual(got["atomic_retries"], 0)

    def test_cuda_wavefront_emission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "v65.cu")
            self.assertEqual(len(emit_v65_cuda_megakernel(p)), 12)
            with open(p, "r", encoding="utf-8") as f:
                self.assertIn("gno_v65_dag_wavefront_kernel", f.read())


if __name__ == "__main__":
    unittest.main()
