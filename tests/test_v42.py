"""Unit and integration tests for GPU-Native OS v4.2 (GNO-VM Shootdown-Free Virtual Memory)."""
import unittest

from experiments.v42.runtime import (
    GnoV42NativeKernel,
    emit_v42_vm_cuda_source,
    eval_vm_python_oracle,
)
from experiments.v42.shell import GnoShellV42


class TestV42ShootdownFreeVirtualMemory(unittest.TestCase):
    def test_bit_exact_translation_and_epoch_invalidation(self):
        oracle = eval_vm_python_oracle(n_lookups=8_192)
        k = GnoV42NativeKernel(mode="opt")
        try:
            for mode in ("radix_4lvl_pointer_walk", "flat_2lvl_scalar", "warp_tlb_epoch_mp"):
                r = k.run_vm_bench(mode=mode, n_lookups=8_192)
                self.assertEqual(r["ok_cnt"], oracle["ok_cnt"])
                self.assertEqual(r["fault_cnt"], oracle["fault_cnt"])
                self.assertEqual(r["phys_xor"], oracle["phys_xor"])
                self.assertEqual(r["ok_cnt"] + r["fault_cnt"], 8_192)

            ep0 = k.vm_get_epoch()
            ok_rw, _ = k.vm_translate_live(10, 8 | 2)
            self.assertTrue(ok_rw)
            k.vm_mprotect(10, 8 | 1)
            self.assertEqual(k.vm_get_epoch(), ep0 + 1)
            w_ok, _ = k.vm_translate_live(10, 8 | 2)
            r_ok, _ = k.vm_translate_live(10, 8 | 1)
            self.assertFalse(w_ok)
            self.assertTrue(r_ok)
            k.vm_munmap(10)
            self.assertEqual(k.vm_get_epoch(), ep0 + 2)
            r2_ok, _ = k.vm_translate_live(10, 8 | 1)
            self.assertFalse(r2_ok)
        finally:
            k.close()

    def test_shell_commands_and_cuda_emission(self):
        k = GnoV42NativeKernel(mode="opt")
        try:
            sh = GnoShellV42(k, boot_banner=True, use_native_exec=True)
            out_demo = sh.execute("sh /home/v42_demo.sh", echo_prompt=True)
            self.assertIn("PASS=True", out_demo)
            self.assertIn("warp_tlb_epoch_mp", out_demo)
            self.assertIn("Bit-exact=True", out_demo)
        finally:
            k.close()

        cu = emit_v42_vm_cuda_source()
        self.assertIn("gno_v42_vm_megakernel", cu)
        self.assertIn("__shared__", cu)
        self.assertIn("__shfl_down_sync", cu)
        self.assertIn("physical_gpu_ready = false", cu)


if __name__ == "__main__":
    unittest.main()
