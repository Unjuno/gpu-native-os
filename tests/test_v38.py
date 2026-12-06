"""Unit and integration tests for GPU-Native OS v3.8 (GNO-MM Warp-Coalesced Slab Allocator)."""
import unittest

from experiments.v38.experiment import _verify_capability_oracle
from experiments.v38.runtime import GnoV38NativeKernel, emit_v38_mm_cuda_source
from experiments.v38.shell import GnoShellV38


class TestV38GnoMemoryManager(unittest.TestCase):
    def test_capability_safety_against_python_oracle(self):
        k = GnoV38NativeKernel(mode="opt")
        try:
            chk = _verify_capability_oracle(k)
            self.assertTrue(chk["oracle_exact"])
            self.assertGreaterEqual(chk["uaf_caught"], 257)
            self.assertEqual(chk["dfree_caught"], 128)
        finally:
            k.close()

    def test_concurrent_conservation_and_atomic_coalescing(self):
        k = GnoV38NativeKernel(mode="opt")
        try:
            r_sca = k.run_mm_bench("atomic_scalar", total_ops=32_768)
            r_wrp = k.run_mm_bench("warp_coalesced", total_ops=32_768)
            for r in (r_sca, r_wrp):
                self.assertEqual(r["duplicate_grants"], 0)
                self.assertEqual(r["leaked_blocks"], 0)
                self.assertEqual(r["free_after"], 4096)
            self.assertGreaterEqual(r_sca["atomic_ops"] / max(r_wrp["atomic_ops"], 1), 16.0)
        finally:
            k.close()

    def test_shell_commands_and_cuda_emission(self):
        k = GnoV38NativeKernel(mode="opt")
        try:
            sh = GnoShellV38(k, boot_banner=True, use_native_exec=True)
            out_free = sh.execute("free", echo_prompt=False)
            self.assertIn("4096 x 256B", out_free)
            out_demo = sh.execute("sh /home/mm_demo.sh", echo_prompt=True)
            self.assertIn("PASS=True", out_demo)
            self.assertIn("warp_coalesced", out_demo)
            self.assertIn("dup=0 leaked=0 free=4096/4096", out_demo)
        finally:
            k.close()

        cu = emit_v38_mm_cuda_source()
        self.assertIn("gno_v38_mm_megakernel", cu)
        self.assertIn("__activemask()", cu)
        self.assertIn("atomicCAS", cu)
        self.assertIn("physical_gpu_ready = false", cu)


if __name__ == "__main__":
    unittest.main()
