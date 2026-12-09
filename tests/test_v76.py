"""Unit & randomized property-based differential tests for GPU-Native OS v7.6 (`GNO-KV16-S18`)."""
import os
import random
import unittest

from experiments.v76.experiment import (
    BASE_CFG,
    PHI_COMPACT_DIM,
    PHI_INTER_DIM,
    PHI_ONEHOT_DIM,
    SEARCH_SPACE,
    encode_phi_compact,
    encode_phi_inter,
    encode_phi_onehot,
    run_policy_search_comparison,
)
from experiments.v76.runtime import (
    GnoV76NativeKernel,
    emit_v76_cuda_megakernel,
    eval_kv16s18_python_oracle,
)


class TestV76Kv16S17(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k = GnoV76NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k.close()

    def test_bit_exact_equivalence_all_modes_and_oracle(self) -> None:
        for regime in (0, 1, 2):
            seed = 7801 + regime
            oracle = eval_kv16s18_python_oracle(n_ops=9600, regime=regime, seed=seed)
            posix = self.k.run_kv16s18_bench("posix_pipe_criu", 1, 9600, regime, seed, BASE_CFG)
            for edf in (0, 1):
                for rfc in (0, 1):
                    for ekh in (0, 1):
                        for ways in (8, 16):
                            cfg = {
                                **BASE_CFG,
                                "rec_sparse_skip_pass0": edf,
                                "ipc_compact_pf": rfc,
                                "exec_knuth_hoist": ekh,
                                "bucket_ways": ways,
                            }
                            rep = self.k.run_kv16s18_bench("v76_kv16s18", 2, 9600, regime, seed, cfg)
                            self.assertEqual(rep["ckpt_alloc_calls"], 0)
                            for fld in (
                                "read_xor_64", "ipc_xor_64", "recovered_xor_64",
                                "committed_writes", "aborted_writes", "fault_cnt",
                                "cap_fault_cnt", "ipc_msgs_committed", "ipc_msgs_aborted",
                            ):
                                self.assertEqual(
                                    int(rep[fld]), int(oracle[fld]),
                                    f"oracle mismatch {fld} edf={edf} rfc={rfc} ekh={ekh} ways={ways}",
                                )
                                self.assertEqual(
                                    int(rep[fld]), int(posix[fld]),
                                    f"posix mismatch {fld} edf={edf} rfc={rfc} ekh={ekh} ways={ways}",
                                )

    def test_randomized_property_differential_12_cases(self) -> None:
        rng = random.Random(20260730)
        for case in range(12):
            regime = case % 3
            n_ops = rng.choice([2880, 4800, 9600])
            seed = rng.randint(1000, 99999)
            cfg = {p: rng.choice(vals) for p, vals in SEARCH_SPACE.items()}
            cfg["use_avx512_mix"] = rng.choice([0, 1])
            cfg["headroom_pct"] = 120
            cfg["ipc_ring_bits"] = 8
            oracle = eval_kv16s18_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            rep = self.k.run_kv16s18_bench("v76_kv16s18", 2, n_ops, regime, seed, cfg)
            self.assertEqual(rep["ckpt_alloc_calls"], 0)
            for fld in (
                "read_xor_64", "ipc_xor_64", "recovered_xor_64",
                "committed_writes", "aborted_writes", "fault_cnt",
                "cap_fault_cnt", "ipc_msgs_committed", "ipc_msgs_aborted",
            ):
                self.assertEqual(int(rep[fld]), int(oracle[fld]), f"prop case={case} fld={fld} cfg={cfg}")

    def test_policy_search_equal_budget_and_feature_dims(self) -> None:
        self.assertEqual(len(encode_phi_onehot(BASE_CFG)), PHI_ONEHOT_DIM)
        self.assertEqual(len(encode_phi_compact(BASE_CFG)), PHI_COMPACT_DIM)
        self.assertEqual(len(encode_phi_inter(BASE_CFG)), PHI_INTER_DIM)
        self.assertEqual(PHI_COMPACT_DIM, 44)
        self.assertEqual(PHI_INTER_DIM, 61)
        best_cfgs, rows, _ = run_policy_search_comparison(self.k, seeds=[3001], budget_runs=12, mini_n=9600)
        self.assertEqual(len(best_cfgs), 5)
        self.assertEqual(len(rows), 60)

    def test_cuda_megakernel_present_and_honest_gpu_flag(self) -> None:
        cu_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "experiments", "v76", "gno_v76_l1icompact_recsparse_megakernel.cu",
        )
        if not os.path.exists(cu_path):
            self.skipTest("CUDA megakernel subagent still running")
        sha = emit_v76_cuda_megakernel(cu_path)
        self.assertEqual(len(sha), 12)
        with open(cu_path) as f:
            txt = f.read()
        self.assertIn("kPhysicalGpuReady = false", txt)
        self.assertIn("rec_sparse_skip_pass0", txt)
        self.assertIn("ipc_compact_pf", txt)
        self.assertIn("launch_gno_kv16_s16", txt)


if __name__ == "__main__":
    unittest.main()
