"""Unit and formal verification tests for GPU-Native OS v7.1 (`GNO-SPLIT`).
Respects single-active-pool discipline (close v71 pool before opening v70 pool) for 2-vCPU CI stability.
"""
import unittest

from experiments.v70.runtime import GnoV70NativeKernel
from experiments.v71.formal_verify import run_differential_v71_fuzzer, verify_inv7_rw_split_soundness
from experiments.v71.runtime import GnoV71NativeKernel, emit_v71_cuda_megakernel, eval_split_python_oracle


class TestV71Split(unittest.TestCase):
    def test_inv7_rw_split_soundness_proof(self) -> None:
        rep = verify_inv7_rw_split_soundness(batches=1000, seed=7101)
        self.assertTrue(rep["passed"], f"Inv-7 counterexamples: {rep['counterexamples']}")
        self.assertGreater(rep["raw_hazards_caught"], 10000)

    def test_bit_exact_all_ablations_vs_oracle_and_v70(self) -> None:
        v71_results = {}
        k71 = GnoV71NativeKernel()
        try:
            for reg in (0, 1, 2):
                for pf_mode, split in ((0, 0), (1, 0), (2, 0), (0, 1)):
                    v71_results[(reg, pf_mode, split)] = k71.run_split_bench(
                        mode="v71_split", workers=2, n_ops=18_432, regime=reg, seed=3001,
                        config={"ro_sparse_pf": pf_mode, "rw_batch_split": split},
                    )
        finally:
            k71.close()

        v70_results = {}
        k70 = GnoV70NativeKernel()
        try:
            for reg in (0, 1, 2):
                v70_results[reg] = k70.run_prove_bench(
                    mode="v70_prove", workers=2, n_ops=18_432, regime=reg, seed=3001
                )
        finally:
            k70.close()

        for reg in (0, 1, 2):
            oracle = eval_split_python_oracle(n_ops=18_432, regime=reg, seed=3001)
            r70 = v70_results[reg]
            for pf_mode, split in ((0, 0), (1, 0), (2, 0), (0, 1)):
                r71 = v71_results[(reg, pf_mode, split)]
                for fld in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "fault_cnt", "committed_writes", "aborted_writes"):
                    self.assertEqual(r71[fld], oracle[fld], f"Oracle mismatch reg={reg} pf={pf_mode} split={split} {fld}")
                    self.assertEqual(r71[fld], r70[fld], f"v70 mismatch reg={reg} pf={pf_mode} split={split} {fld}")

    def test_differential_fuzzer_zero_counterexamples(self) -> None:
        rep = run_differential_v71_fuzzer(trials=6, seed=7171)
        self.assertTrue(rep["passed"], f"Fuzzer counterexamples: {rep['counterexamples']}")
        self.assertEqual(rep["configs_checked"], 24)

    def test_cuda_warp_rw_split_spec(self) -> None:
        meta = emit_v71_cuda_megakernel()
        self.assertFalse(meta["physical_gpu_ready"])
        self.assertGreater(meta["lines"], 50)


if __name__ == "__main__":
    unittest.main()
