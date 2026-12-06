"""Functional & bit-exactness regression tests for GPU-Native OS v6.6 (`GNO-FUSE`)."""
import os
import tempfile
import unittest

from experiments.v66.runtime import (
    GnoV66NativeKernel,
    emit_v66_cuda_megakernel,
    eval_fuse_python_oracle,
)


class TestV66Fuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k = GnoV66NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k.close()

    def test_bit_exactness_all_regimes_and_ablations(self) -> None:
        """All 8 (flat_ring x rec_fused_unique x rec_pf) ablations + POSIX must match pure-Python oracle bit-for-bit."""
        for regime in (0, 1, 2):
            seed = 3001 + regime * 7
            n_ops = 9_600
            oracle = eval_fuse_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            posix = self.k.run_fuse_bench(mode="posix_pipe_criu", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                self.assertEqual(posix[key], oracle[key], f"POSIX mismatch regime={regime} key={key}")

            for fr in (0, 1):
                for rf in (0, 1):
                    for pf in (0, 1):
                        res = self.k.run_fuse_bench(
                            mode="v66_fuse",
                            workers=2,
                            n_ops=n_ops,
                            regime=regime,
                            seed=seed,
                            config={"flat_ring": fr, "rec_fused_unique": rf, "rec_pf": pf},
                        )
                        for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                            self.assertEqual(
                                res[key],
                                oracle[key],
                                f"v66 mismatch regime={regime} fr={fr} rf={rf} pf={pf} key={key}",
                            )
                        self.assertEqual(res["ckpt_alloc_calls"], 0)
                        if fr == 1:
                            self.assertEqual(res["ipc_alloc_calls"], 0)
                        else:
                            self.assertGreater(res["ipc_alloc_calls"], 0)
                        if rf == 1 and regime in (0, 1):
                            self.assertGreater(res["rec_unique_inserts"], 0)
                        else:
                            self.assertEqual(res["rec_unique_inserts"], 0)

    def test_v66_matches_v65_cross_version(self) -> None:
        """v6.6 must match unmodified v6.5 bit-for-bit at larger scale (N=36,864) across all 3 regimes."""
        from experiments.v65.runtime import GnoV65NativeKernel
        # Run v6.6 first, close pool, then run v6.5 cleanly to avoid concurrent thread-pool contention.
        v66_results = {}
        for regime in (0, 1, 2):
            v66_results[regime] = self.k.run_fuse_bench(
                mode="v66_fuse",
                workers=2,
                n_ops=36_864,
                regime=regime,
                seed=4001,
                config={"flat_ring": 1, "rec_fused_unique": 1, "rec_pf": 1},
            )
        self.k.close()
        k65 = GnoV65NativeKernel()
        try:
            for regime in (0, 1, 2):
                r65 = k65.run_adapt_bench(mode="v65_adapt", workers=2, n_ops=36_864, regime=regime, seed=4001)
                r66 = v66_results[regime]
                for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                    self.assertEqual(r66[key], r65[key], f"v66 vs v65 mismatch regime={regime} key={key}")
                self.assertEqual(r66["written_bytes"], r65["written_bytes"])
                self.assertEqual(r66["ipc_alloc_calls"], 0)
                if regime in (0, 1):
                    self.assertGreater(r66["rec_unique_inserts"], 0)
        finally:
            k65.close()
            # Re-open for any subsequent test in the class
            self.__class__.k = GnoV66NativeKernel()

    def test_cuda_megakernel_v66_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "gno_v66_fuse_megakernel.cu")
            h = emit_v66_cuda_megakernel(out)
            self.assertEqual(len(h), 12)
            with open(out, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("gno_v66_fuse_flat_ipc_ring_kernel", src)
            self.assertIn("gno_v66_fuse_unique_rec_sweep_kernel", src)


if __name__ == "__main__":
    unittest.main()
