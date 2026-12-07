"""Unit & randomized property-based differential tests for GPU-Native OS v6.6 (`GNO-KV16-S8`)."""
import os
import random
import unittest

from experiments.v66.experiment import (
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
from experiments.v66.runtime import (
    GnoV66NativeKernel,
    emit_v66_cuda_megakernel,
    eval_kv16s8_python_oracle,
)


class TestV66Kv16S8(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k = GnoV66NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k.close()

    def test_bit_exact_equivalence_all_modes_and_oracle(self) -> None:
        for regime in (0, 1, 2):
            seed = 7601 + regime
            oracle = eval_kv16s8_python_oracle(n_ops=9600, regime=regime, seed=seed)
            posix = self.k.run_kv16s8_bench("posix_pipe_criu", 1, 9600, regime, seed, BASE_CFG)
            for rw8 in (0, 1, 2, 3):
                for spf in (0, 1):
                    cfg = {**BASE_CFG, "rec_wide8": rw8, "exec_split_pf": spf}
                    rep = self.k.run_kv16s8_bench("v66_kv16s8", 2, 9600, regime, seed, cfg)
                    self.assertEqual(rep["ckpt_alloc_calls"], 0)
                    for fld in (
                        "read_xor_64", "ipc_xor_64", "recovered_xor_64",
                        "committed_writes", "aborted_writes", "fault_cnt",
                        "cap_fault_cnt", "ipc_msgs_committed", "ipc_msgs_aborted",
                    ):
                        self.assertEqual(int(rep[fld]), int(oracle[fld]), f"oracle mismatch {fld} rw8={rw8} spf={spf}")
                        self.assertEqual(int(rep[fld]), int(posix[fld]), f"posix mismatch {fld} rw8={rw8} spf={spf}")

    def test_randomized_property_differential_12_cases(self) -> None:
        rng = random.Random(20260606)
        for case in range(12):
            regime = case % 3
            n_ops = rng.choice([2880, 4800, 9600])
            seed = rng.randint(1000, 99999)
            cfg = {p: rng.choice(vals) for p, vals in SEARCH_SPACE.items()}
            cfg["use_avx512_mix"] = rng.choice([0, 1])
            cfg["headroom_pct"] = 120
            cfg["ipc_ring_bits"] = 8
            oracle = eval_kv16s8_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            rep = self.k.run_kv16s8_bench("v66_kv16s8", 2, n_ops, regime, seed, cfg)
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
        self.assertEqual(PHI_COMPACT_DIM, 24)
        self.assertEqual(PHI_INTER_DIM, 26)
        best_cfgs, rows, _ = run_policy_search_comparison(self.k, seeds=[3001], budget_runs=12, mini_n=9600)
        self.assertEqual(len(best_cfgs), 5)
        self.assertEqual(len(rows), 60)

    def test_cuda_megakernel_present_and_honest_gpu_flag(self) -> None:
        cu_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "experiments", "v66", "gno_v66_regzmm_megakernel.cu",
        )
        self.assertTrue(os.path.exists(cu_path), "Missing v6.6 CUDA megakernel")
        sha = emit_v66_cuda_megakernel(cu_path)
        self.assertEqual(len(sha), 12)
        with open(cu_path) as f:
            txt = f.read()
        self.assertIn("kPhysicalGpuReady = false", txt)
        self.assertIn("rec_anyblock_reg_wide8_reduce", txt)
        self.assertIn("launch_gno_kv16_s8", txt)


if __name__ == "__main__":
    unittest.main()
