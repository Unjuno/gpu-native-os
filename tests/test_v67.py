"""Fast unit, bit-exactness, Monotonic-Compare, Flat-Slab & Invariant (j) tests for v6.7 (GNO-CMPGE16)."""
import os
import tempfile
import unittest

from experiments.v67.formal_verify import verify_cmpge_monotonic_and_flatslab_v67
from experiments.v67.runtime import (
    GnoV67NativeKernel,
    MODE_MAP,
    emit_v67_cuda_megakernel,
    eval_cmpge16_python_oracle,
)
from experiments.v67.shell import V67Shell


class TestGnoV67Cmpge16(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV67NativeKernel()
        self.posix_mode = "v67_posix" if "v67_posix" in MODE_MAP else "posix_pipe_criu"

    def tearDown(self) -> None:
        self.k.close()

    def test_v67_bit_exact_cmpge_and_flat_root_modes(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_cmpge16_python_oracle(n_ops=1_920, regime=regime, seed=3101)
            rp = self.k.run_gt_bench(mode=self.posix_mode, workers=1, n_ops=1_920, regime=regime, seed=3101)
            self.assertEqual(rp["read_xor_64"], oracle["read_xor_64"])
            self.assertEqual(rp["ipc_xor_64"], oracle["ipc_xor_64"])
            self.assertEqual(rp["recovered_xor_64"], oracle["recovered_xor_64"])

            for mode, bpol in (
                ("v67_gt_b4", 0),
                ("v67_gt_b8", 1),
                ("v67_gt_b16", 2),
                ("v67_gt_adapt", 3),
            ):
                for cmpge_mode in (0, 1):
                    for flat_mode in (0, 1):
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
                                "pipe_mode": 0,
                                "unique_rec_fastpath": 1,
                                "cmpge_live_mode": cmpge_mode,
                                "flat_root_mode": flat_mode,
                            },
                        )
                        tag = f"{mode} r={regime} cg={cmpge_mode} fr={flat_mode}"
                        self.assertEqual(r["read_xor_64"], oracle["read_xor_64"], f"{tag} read_xor")
                        self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{tag} ipc_xor")
                        self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{tag} rec_xor")
                        self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                        self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                        self.assertEqual(r["ckpt_alloc_calls"], 0)
                        self.assertLessEqual(r["slab_hwm_max_bytes"], 131_072)
                        if cmpge_mode == 1:
                            self.assertGreater(r["cmpge_fastpath_asids"], 0, f"{tag} cmpge_fastpath_asids")
                        else:
                            self.assertEqual(r["cmpge_fastpath_asids"], 0, f"{tag} cmpge_fastpath_asids")
                        if flat_mode == 1:
                            self.assertGreater(r["flat_root_reads"], 0, f"{tag} flat_root_reads")
                        else:
                            self.assertEqual(r["flat_root_reads"], 0, f"{tag} flat_root_reads")

    def test_v67_formal_invariant_j_pass(self) -> None:
        rep = verify_cmpge_monotonic_and_flatslab_v67()
        self.assertEqual(rep["monotonic_gen_max"], 8191)
        self.assertGreaterEqual(rep["monotonic_slot_states_checked"], 50_000)
        self.assertGreaterEqual(rep["monotonic_wraparounds_checked"], 1)
        self.assertGreaterEqual(rep["monotonic_mode_flips_checked"], 6)
        self.assertTrue(rep["neg_control_caught"])
        self.assertEqual(rep["flat_slab_indices_checked"], 524_288)
        self.assertEqual(rep["live_v67_diff_checks"], 36)
        self.assertLessEqual(rep["max_kg_hwm_bytes"], 131_072)
        self.assertGreater(rep["total_cmpge_fastpath_asids_on"], 0)
        self.assertGreater(rep["total_flat_root_reads_on"], 0)

    def test_v67_emit_cuda_megakernel(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cu_path = os.path.join(tmpdir, "gno_v67_cmpge16_megakernel.cu")
            sha = emit_v67_cuda_megakernel(cu_path)
            self.assertEqual(len(sha), 12)
            self.assertTrue(os.path.exists(cu_path))
            with open(cu_path, encoding="utf-8") as f:
                content = f.read()
            self.assertGreater(len(content), 200)
            self.assertIn("__global__", content)

    def test_v67_shell_commands(self) -> None:
        sh = V67Shell(self.k, boot_banner=False)
        out1 = sh.execute("cmpge16stat", echo_prompt=False)
        out2 = sh.execute("cmpge16_bench 1920 1 3101", echo_prompt=False)
        self.assertIn("GNO-CMPGE16", out1)
        self.assertIn("Hash=fib_high", out2)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("SlabKiB=512", out2)


if __name__ == "__main__":
    unittest.main()
