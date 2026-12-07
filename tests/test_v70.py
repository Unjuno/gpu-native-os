"""Unit and formal verification tests for GPU-Native OS v7.0 (`GNO-PROVE`).
Respects single-active-pool discipline (close v70 pool before opening v69 pool) to prevent 2-vCPU CI spin-wait contention.
"""
import unittest

from experiments.v69.runtime import GnoV69NativeKernel
from experiments.v70.formal_verify import prove_monotonic_gen_unsigned_cmp, run_differential_property_fuzzer
from experiments.v70.runtime import GnoV70NativeKernel, emit_v70_cuda_megakernel, eval_prove_python_oracle


class TestV70Prove(unittest.TestCase):
    def test_inv1_exhaustive_monotonic_gen_proof(self) -> None:
        res = prove_monotonic_gen_unsigned_cmp(seed=7001)
        self.assertTrue(res["passed"], f"Inv-1 counterexamples: {res['counterexamples']}")
        self.assertEqual(res["generations_proved"], 8190)
        self.assertGreaterEqual(res["cases_checked"], 100_000)

    def test_bit_exact_all_ablations_vs_oracle_and_v69(self) -> None:
        v70_results = {}
        k70 = GnoV70NativeKernel()
        try:
            for reg in (0, 1, 2):
                for cmpge in (0, 1):
                    for pf in (0, 1):
                        v70_results[(reg, cmpge, pf)] = k70.run_prove_bench(
                            mode="v70_prove",
                            workers=2,
                            n_ops=18_432,
                            regime=reg,
                            seed=3001,
                            config={"avx512_cmpge_probe": cmpge, "tx_lookahead_pf": pf},
                        )
            posix_res = k70.run_prove_bench(mode="posix_pipe_criu", workers=2, n_ops=18_432, regime=1, seed=3001)
        finally:
            k70.close()

        v69_results = {}
        k69 = GnoV69NativeKernel()
        try:
            for reg in (0, 1, 2):
                v69_results[reg] = k69.run_compact_bench(
                    mode="v69_compact", workers=2, n_ops=18_432, regime=reg, seed=3001
                )
        finally:
            k69.close()

        for reg in (0, 1, 2):
            oracle = eval_prove_python_oracle(n_ops=18_432, regime=reg, seed=3001)
            r69 = v69_results[reg]
            for cmpge in (0, 1):
                for pf in (0, 1):
                    r70 = v70_results[(reg, cmpge, pf)]
                    for fld in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "fault_cnt", "committed_writes", "aborted_writes"):
                        self.assertEqual(r70[fld], oracle[fld], f"Oracle mismatch reg={reg} cmpge={cmpge} pf={pf} {fld}")
                        self.assertEqual(r70[fld], r69[fld], f"v69 mismatch reg={reg} cmpge={cmpge} pf={pf} {fld}")
        self.assertEqual(posix_res["read_xor_64"], v69_results[1]["read_xor_64"])
        self.assertEqual(posix_res["recovered_xor_64"], v69_results[1]["recovered_xor_64"])

    def test_differential_property_fuzzer_zero_counterexamples(self) -> None:
        rep = run_differential_property_fuzzer(trials=6, seed=7070)
        self.assertTrue(rep["passed"], f"Fuzzer found counterexamples: {rep['counterexamples']}")
        self.assertEqual(rep["configs_checked"], 24)

    def test_unified_cuda_megakernel_spec(self) -> None:
        meta = emit_v70_cuda_megakernel()
        self.assertFalse(meta["physical_gpu_ready"])
        self.assertGreater(meta["lines"], 80)


if __name__ == "__main__":
    unittest.main()
