"""Fast unit, bit-exactness, Compact-Undo/Batch16-Replay, telemetry & Invariant (k) tests for v6.8 (GNO-PACK16)."""
import os
import tempfile
import unittest

from experiments.v68 import cli as v68_cli
from experiments.v68.formal_verify import verify_v68_compact_undo_and_recb16
from experiments.v68.runtime import (
    DEFAULT_GT_CONFIG,
    GnoV68NativeKernel,
    MODE_MAP,
    emit_v68_cuda_megakernel,
    eval_pack16_python_oracle,
)
from experiments.v68.shell import V68Shell


class TestGnoV68Pack16(unittest.TestCase):
    def setUp(self) -> None:
        self.posix_mode = "v68_posix" if "v68_posix" in MODE_MAP else "posix_pipe_criu"

    def test_v68_bit_exact_parent_df_and_rec_batch16_modes(self) -> None:
        self.assertEqual(len(DEFAULT_GT_CONFIG), 21)
        self.assertEqual(DEFAULT_GT_CONFIG["parent_df_spec_mode"], 1)
        self.assertEqual(DEFAULT_GT_CONFIG["rec_batch16_mode"], 1)
        k = GnoV68NativeKernel()
        try:
            for regime in (0, 1, 2):
                oracle = eval_pack16_python_oracle(n_ops=1_920, regime=regime, seed=3101)
                rp = k.run_gt_bench(mode=self.posix_mode, workers=1, n_ops=1_920, regime=regime, seed=3101)
                self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
                self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])

                for mode, bpol in (
                    ("v68_gt_b4", 0),
                    ("v68_gt_b8", 1),
                    ("v68_gt_b16", 2),
                    ("v68_gt_adapt", 3),
                ):
                    for pdf_mode in (0, 1):
                        for rb16_mode in (0, 1):
                            r = k.run_gt_bench(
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
                                    "pipe_mode": 0,
                                    "unique_rec_fastpath": 1,
                                    "cmpge_live_mode": 1,
                                    "flat_root_mode": 1,
                                    "parent_df_spec_mode": pdf_mode,
                                    "rec_batch16_mode": rb16_mode,
                                },
                            )
                            tag = f"{mode} r={regime} pdf={pdf_mode} rb16={rb16_mode}"
                            self.assertEqual(r["read_xor_64"], oracle["read_xor_64"], f"{tag} read_xor")
                            self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{tag} ipc_xor")
                            self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{tag} rec_xor")
                            self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                            self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
                            self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                            self.assertEqual(r["ckpt_alloc_calls"], 0)
                            self.assertLessEqual(r["slab_hwm_max_bytes"], 131_072)
        finally:
            k.close()

    def test_v68_telemetry_gating(self) -> None:
        k = GnoV68NativeKernel()
        try:
            for pdf_mode in (0, 1):
                for rb16_mode in (0, 1):
                    r = k.run_gt_bench(
                        mode="v68_gt_b16",
                        workers=2,
                        n_ops=3_840,
                        regime=1,
                        seed=3101,
                        config={
                            **DEFAULT_GT_CONFIG,
                            "parent_df_spec_mode": pdf_mode,
                            "rec_batch16_mode": rb16_mode,
                        },
                    )
                    if pdf_mode == 1:
                        self.assertGreater(r["parent_df_spec_asids"], 0)
                    else:
                        self.assertEqual(r["parent_df_spec_asids"], 0)
                    if rb16_mode == 1:
                        self.assertGreater(r["rec_batch16_multiseg_batches"], 0)
                    else:
                        self.assertEqual(r["rec_batch16_multiseg_batches"], 0)
                    self.assertIn("rec_rev_hit_skips", r)
                    self.assertIn("rec_ver_m4_fast_skips", r)
        finally:
            k.close()

    def test_v68_formal_invariant_k_pass(self) -> None:
        rep = verify_v68_compact_undo_and_recb16()
        self.assertEqual(rep["undo_packed_states_checked"], 65_536)
        self.assertEqual(rep["tx_rollback_batches_checked"], 1_000)
        self.assertTrue(rep["undo_forward_neg_control_caught"])
        self.assertEqual(rep["recb16_seg_counts_tested"], [1, 2, 4, 8])
        self.assertTrue(rep["recb16_neg_control_caught"])
        self.assertEqual(rep["live_v68_diff_checks"], 36)
        self.assertLessEqual(rep["max_kg_hwm_bytes"], 131_072)
        self.assertGreater(rep["total_parent_df_spec_asids_on"], 0)
        self.assertGreater(rep["total_rec_batch16_multiseg_batches_on"], 0)

    def test_v68_emit_cuda_and_shell_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cu_path = os.path.join(tmpdir, "gno_v68_pack16_megakernel.cu")
            sha = emit_v68_cuda_megakernel(cu_path)
            self.assertEqual(len(sha), 12)
            self.assertTrue(os.path.exists(cu_path))
            with open(cu_path, encoding="utf-8") as f:
                content = f.read()
            self.assertGreater(len(content), 200)
            self.assertIn("__global__", content)

        self.assertTrue(callable(v68_cli.main))
        k = GnoV68NativeKernel()
        try:
            sh = V68Shell(k, boot_banner=False)
            out1 = sh.execute("pack16stat", echo_prompt=False)
            out2 = sh.execute("pack16_bench 1920 1 3101", echo_prompt=False)
            out3 = sh.execute("pack16_oracle 1920 1 3101", echo_prompt=False)
            self.assertIn("GNO-PACK16", out1)
            self.assertIn("Hash=fib_high", out2)
            self.assertIn("Bit-exact=True", out2)
            self.assertIn("Zero-Copy=True", out2)
            self.assertIn("SlabKiB=512", out2)
            self.assertIn("pack16_oracle", out3)
        finally:
            k.close()


if __name__ == "__main__":
    unittest.main()
