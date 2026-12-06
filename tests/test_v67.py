"""Functional & bit-exactness regression tests for GPU-Native OS v6.7 (`GNO-INDEX`)."""
import os
import tempfile
import unittest

from experiments.v67.runtime import (
    GnoV67NativeKernel,
    emit_v67_cuda_megakernel,
    eval_index_python_oracle,
)


class TestV67Index(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k = GnoV67NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k.close()

    def test_bit_exactness_all_regimes_and_ablations(self) -> None:
        """All 4 (pg_slot_idx x pre_promote_rec) ablations + POSIX must match pure-Python oracle bit-for-bit."""
        for regime in (0, 1, 2):
            seed = 3001 + regime * 7
            n_ops = 9_600
            oracle = eval_index_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            posix = self.k.run_index_bench(mode="posix_pipe_criu", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                self.assertEqual(posix[key], oracle[key], f"POSIX mismatch regime={regime} key={key}")

            scanned_by_idx = {}
            for psi in (0, 1):
                for ppr in (0, 1):
                    res = self.k.run_index_bench(
                        mode="v67_index",
                        workers=2,
                        n_ops=n_ops,
                        regime=regime,
                        seed=seed,
                        config={"pg_slot_idx": psi, "pre_promote_rec": ppr},
                    )
                    for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                        self.assertEqual(
                            res[key],
                            oracle[key],
                            f"v67 mismatch regime={regime} psi={psi} ppr={ppr} key={key}",
                        )
                    self.assertEqual(res["ckpt_alloc_calls"], 0)
                    self.assertEqual(res["ipc_alloc_calls"], 0)
                    if ppr == 1:
                        scanned_by_idx[psi] = res["promo_slots_scanned"]
            if regime in (0, 2):
                self.assertLess(
                    scanned_by_idx[1],
                    scanned_by_idx[0],
                    f"pg_slot_idx=1 should scan fewer slots than O(count) scan on regime={regime}",
                )

    def test_v67_matches_v66_cross_version(self) -> None:
        """v6.7 must match unmodified v6.6 bit-for-bit at larger scale (N=36,864) across all 3 regimes."""
        from experiments.v66.runtime import GnoV66NativeKernel
        v67_results = {}
        for regime in (0, 1, 2):
            v67_results[regime] = self.k.run_index_bench(
                mode="v67_index",
                workers=2,
                n_ops=36_864,
                regime=regime,
                seed=4001,
                config={"pg_slot_idx": 1, "pre_promote_rec": 1},
            )
        self.k.close()
        k66 = GnoV66NativeKernel()
        try:
            for regime in (0, 1, 2):
                r66 = k66.run_fuse_bench(mode="v66_fuse", workers=2, n_ops=36_864, regime=regime, seed=4001)
                r67 = v67_results[regime]
                for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                    self.assertEqual(r67[key], r66[key], f"v67 vs v66 mismatch regime={regime} key={key}")
                self.assertEqual(r67["written_bytes"], r66["written_bytes"])
                self.assertEqual(r67["ipc_alloc_calls"], 0)
        finally:
            k66.close()
            self.__class__.k = GnoV67NativeKernel()

    def test_cuda_megakernel_v67_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "gno_v67_index_megakernel.cu")
            h = emit_v67_cuda_megakernel(out)
            self.assertEqual(len(h), 12)
            with open(out, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("gno_v67_push_pg_slot", src)
            self.assertIn("gno_v67_index_promote_page_kernel", src)


if __name__ == "__main__":
    unittest.main()
