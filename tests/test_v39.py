"""Unit and integration tests for GPU-Native OS v3.9 (GNO-NET Zero-Copy Flat-SoA Dataplane)."""
import unittest

from experiments.v39.runtime import (
    GnoV39NativeKernel,
    emit_v39_net_cuda_source,
    eval_net_python_oracle,
)
from experiments.v39.shell import GnoShellV39


class TestV39GnoNetDataplane(unittest.TestCase):
    def test_bit_exact_acl_and_rss_against_python_oracle(self):
        oracle = eval_net_python_oracle(n_packets=8_192)
        k = GnoV39NativeKernel(mode="opt")
        try:
            for mode in ("aos_scalar_branch", "soa_predicated_1t", "soa_predicated_mp"):
                r = k.run_net_bench(mode=mode, n_packets=8_192)
                self.assertEqual(r["allow_cnt"], oracle["allow_cnt"])
                self.assertEqual(r["drop_cnt"], oracle["drop_cnt"])
                self.assertEqual(r["redir_cnt"], oracle["redir_cnt"])
                self.assertEqual(r["allow_bytes"], oracle["allow_bytes"])
                self.assertEqual(r["flow_xor"], oracle["flow_xor"])
                self.assertEqual(r["allow_cnt"] + r["drop_cnt"] + r["redir_cnt"], 8_192)
        finally:
            k.close()

    def test_shell_commands_ping_and_cuda_emission(self):
        k = GnoV39NativeKernel(mode="opt")
        try:
            sh = GnoShellV39(k, boot_banner=True, use_native_exec=True)
            out_if = sh.execute("ifconfig", echo_prompt=False)
            self.assertIn("GPUDIRECT_RDMA", out_if)
            out_ping = sh.execute("ping 10.0.0.1 3", echo_prompt=False)
            self.assertIn("PING 10.0.0.1", out_ping)
            out_demo = sh.execute("sh /home/net_demo.sh", echo_prompt=True)
            self.assertIn("soa_predicated_mp", out_demo)
            self.assertIn("Bit-exact=True", out_demo)
        finally:
            k.close()

        cu = emit_v39_net_cuda_source()
        self.assertIn("gno_v39_net_megakernel", cu)
        self.assertIn("__shfl_down_sync", cu)
        self.assertIn("physical_gpu_ready = false", cu)


if __name__ == "__main__":
    unittest.main()
