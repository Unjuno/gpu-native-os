"""Unit tests for GPU-Native OS v6.2 (`GNO-VEC16`)."""
import os
import tempfile
import unittest

import numpy as np

from experiments.v62.experiment import (
    encode_onehot_v62,
    encode_ord13,
    enumerate_space_v62,
    run_policy_search_v62,
)
from experiments.v62.runtime import GnoV62NativeKernel, eval_vec16_python_oracle
from experiments.v62.shell import GnoShellV62


class TestV62Vec16(unittest.TestCase):
    def tearDown(self) -> None:
        GnoV62NativeKernel().close()

    def test_oracle_bit_exact_and_zero_malloc_slab(self) -> None:
        k = GnoV62NativeKernel()
        for reg in (1, 2, 0):
            oracle = eval_vec16_python_oracle(n_ops=3840, regime=reg, seed=909)
            # Warmup run ensures slabs are sized; second run must have 0 steady-state mallocs
            for run_idx in range(2):
                for bw in (8, 16):
                    for ppf in (0, 1):
                        r = k.run_vec16_bench(
                            mode="v62_vec16_avx512", workers=2, n_ops=3840, regime=reg, seed=909,
                            config={"bucket_way": bw, "prefetch_dist": 4, "parent_pf_mode": ppf, "load_factor_pct": 80},
                        )
                        self.assertEqual(r["read_xor_64"], oracle["read_xor_64"])
                        self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"])
                        self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"])
                        self.assertGreater(r["ckpt_slab_allocs"], 0)
                        if run_idx == 1:
                            self.assertEqual(r["ckpt_malloc_calls"], 0)

    def test_shell_and_cuda_emit(self) -> None:
        sh = GnoShellV62()
        res = sh.cmd_vec16_bench(n_ops=1920, regime=0, seed=42)
        self.assertEqual(res["bucket_way_used"], 16)
        self.assertEqual(res["parent_pf_used"], 1)
        with tempfile.TemporaryDirectory() as td:
            cu = sh.cmd_vec16_cuda_emit(os.path.join(td, "v62.cu"))
            self.assertTrue(os.path.exists(cu))
            with open(cu, "r", encoding="utf-8") as fh:
                txt = fh.read()
            self.assertIn("warp_xor_slice64", txt)
            self.assertIn("DevCkptSlab62", txt)
            self.assertIn("cp.async.cg.shared.global", txt)

    def test_bandit_orthogonality_and_early_pruning(self) -> None:
        space = enumerate_space_v62()
        self.assertEqual(len(space), 3888)
        X_ord = np.stack([encode_ord13(c) for c in space])
        X_oh = np.stack([encode_onehot_v62(c) for c in space])
        self.assertEqual(X_ord.shape, (3888, 13))
        orth_err = float(np.max(np.abs(X_ord[:, :12].T @ X_ord[:, 12])))
        self.assertLess(orth_err, 1e-12)
        k = GnoV62NativeKernel()
        cfg, tr, wall_ms, distinct, pruned = run_policy_search_v62(
            k, "mm_nig_ts_v62", 3001, space, X_ord, X_oh, budget=18, n_train_r0=9600, n_train_r2=14400
        )
        self.assertEqual(len(tr), 18)
        self.assertIn(cfg["parent_pf_mode"], (0, 1))
        self.assertGreaterEqual(distinct, 9)


if __name__ == "__main__":
    unittest.main()
