"""Unit and integration tests for GPU-Native OS v4.1 (GNO-SELF In-Kernel Self-Hosting Shell Ring)."""
import unittest

from experiments.v41.runtime import (
    GnoV41NativeKernel,
    PySelfHostOracle,
    build_selfhost_workload,
    emit_v41_selfhost_cuda_source,
)
from experiments.v41.shell import GnoShellV41


class TestV41InKernelSelfHosting(unittest.TestCase):
    def test_bit_exact_selfhost_vs_python_oracle(self):
        cmds = build_selfhost_workload(500)
        oracle = PySelfHostOracle().exec_batch(cmds)
        k = GnoV41NativeKernel(mode="opt")
        try:
            r_py = k.run_selfhost_host_python(cmds)
            r_kn = k.run_selfhost_inkernel(cmds)
            for r in (r_py, r_kn):
                self.assertEqual(r["cmds_executed"], oracle["cmds_executed"])
                self.assertEqual(r["file_count"], oracle["file_count"])
                self.assertEqual(r["sync_count"], oracle["sync_count"])
                self.assertEqual(r["out_hash"], oracle["out_hash"])
            self.assertGreater(r_py["elapsed_us"], r_kn["elapsed_us"] * 5.0)
        finally:
            k.close()

    def test_shell_commands_and_cuda_emission(self):
        k = GnoV41NativeKernel(mode="opt")
        try:
            sh = GnoShellV41(k, boot_banner=True, use_native_exec=True)
            out_demo = sh.execute("sh /home/v41_demo.sh", echo_prompt=True)
            self.assertIn("inkernel_c11_selfhost", out_demo)
            self.assertIn("Bit-exact=True", out_demo)
            self.assertIn("GNO-SELF sh_native", out_demo)
        finally:
            k.close()

        cu = emit_v41_selfhost_cuda_source()
        self.assertIn("gno_v41_selfhost_megakernel", cu)
        self.assertIn("physical_gpu_ready = false", cu)


if __name__ == "__main__":
    unittest.main()
