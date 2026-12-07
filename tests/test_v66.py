"""Fast unit, bit-exactness, Pipelined Pre-Hash, Unique-Key Recovery & Invariant (i) tests for v6.6 (GNO-PIPE16)."""
import os
import tempfile
import unittest

from experiments.v66.formal_verify import verify_pipe16_and_unique_rec_v66
from experiments.v66.runtime import (
    GnoV66NativeKernel,
    MODE_MAP,
    emit_v66_cuda_megakernel,
    eval_pipe16_python_oracle,
)
from experiments.v66.shell import V66Shell


class TestGnoV66Pipe16(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV66NativeKernel()
        self.posix_mode = "v66_posix" if "v66_posix" in MODE_MAP else "posix_pipe_criu"

    def tearDown(self) -> None:
        self.k.close()

    def test_v66_bit_exact_pipe_and_unique_rec_modes(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_pipe16_python_oracle(n_ops=1_920, regime=regime, seed=3101)
            rp = self.k.run_gt_bench(mode=self.posix_mode, workers=1, n_ops=1_920, regime=regime, seed=3101)
            self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
            self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
            self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])

            for mode, bpol in (
                ("v66_gt_b4", 0),
                ("v66_gt_b8", 1),
                ("v66_gt_b16", 2),
                ("v66_gt_adapt", 3),
            ):
                for pipe_mode in (0, 1, 2):
                    for uniq_rec in (0, 1):
                        r = self.k.run_gt_bench(
                            mode=mode,
                            workers=2,
                            n_ops=1_920,
                            regime=regime,
                            seed=3101,
                            config={
                                "hash_fn": 3,
                                "filter_gran": 2,
                                "prefetch_mode": 0,
                                "bucket_policy": bpol,
                                "pipe_mode": pipe_mode,
                                "unique_rec_fastpath": uniq_rec,
                            },
                        )
                        tag = f"{mode} r={regime} pm={pipe_mode} ur={uniq_rec}"
                        self.assertEqual(r["read_xor_64"], oracle["read_xor_64"], f"{tag} read_xor")
                        self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{tag} ipc_xor")
                        self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{tag} rec_xor")
                        self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                        self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                        self.assertEqual(r["ckpt_alloc_calls"], 0)
                        self.assertLessEqual(r["slab_hwm_max_bytes"], 131_072)

    def test_v66_formal_invariant_i_pass(self) -> None:
        rep = verify_pipe16_and_unique_rec_v66()
        self.assertEqual(rep["prehash16_batches"], 640)
        self.assertEqual(rep["prehash16_checked_keys"], 10_240)
        self.assertEqual(rep["ckpt_uniqueness_trials"], 6)
        self.assertTrue(rep["neg_control_caught"])
        self.assertEqual(rep["live_v66_diff_checks"], 57)
        self.assertLessEqual(rep["max_kg_hwm_bytes"], 131_072)
        self.assertGreater(rep["total_pipe_prehash_batches_on"], 0)
        self.assertGreater(rep["total_rec_unique_inserts_on"], 0)
        self.assertGreater(rep["total_rec_pf_pages_on"], 0)

    def test_v66_emit_cuda_megakernel(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cu_path = os.path.join(tmpdir, "gno_v66_pipe16_megakernel.cu")
            sha = emit_v66_cuda_megakernel(cu_path)
            self.assertEqual(len(sha), 12)
            self.assertTrue(os.path.exists(cu_path))
            with open(cu_path, encoding="utf-8") as f:
                content = f.read()
            self.assertGreater(len(content), 200)
            self.assertIn("__global__", content)

    def test_v66_shell_commands(self) -> None:
        sh = V66Shell(self.k, boot_banner=False)
        out1 = sh.execute("pipe16stat", echo_prompt=False)
        out2 = sh.execute("pipe16_bench 1920 1 3101", echo_prompt=False)
        self.assertIn("GNO-PIPE16", out1)
        self.assertIn("Hash=fib_high", out2)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("SlabKiB=512", out2)


if __name__ == "__main__":
    unittest.main()
