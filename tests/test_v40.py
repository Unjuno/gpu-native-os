"""Unit and integration tests for GPU-Native OS v4.0 (Unified Developer Platform & CUDA Audit)."""
from pathlib import Path
import unittest

from experiments.v40.runtime import GnoV40NativeKernel, audit_cuda_megakernels, probe_hardware
from experiments.v40.shell import GnoShellV40


class TestV40UnifiedDeveloperPlatform(unittest.TestCase):
    def test_hardware_probe_and_cuda_audit(self):
        hw = probe_hardware()
        self.assertGreaterEqual(hw["online_cores"], 1)
        self.assertIn("physical_gpu_ready", hw)

        repo_root = Path(__file__).resolve().parents[1]
        aud = audit_cuda_megakernels(repo_root)
        self.assertEqual(len(aud), 10)
        for item in aud:
            self.assertTrue(item["exists"], f"Missing CUDA file: {item['path']}")
            self.assertGreater(item["lines"], 20)

    def test_unified_5pillar_sysbench_and_shell(self):
        k = GnoV40NativeKernel(mode="opt")
        try:
            sh = GnoShellV40(k, boot_banner=True, use_native_exec=True)
            out = sh.execute("sh /home/v40_demo.sh", echo_prompt=True)
            self.assertIn("GNO-OS v4.0.0", out)
            self.assertIn("SM70+ CUDA Megakernel Audit: 10/10 files", out)
            self.assertIn("oracles_exact=True", out)
            self.assertIsNotNone(k._last_scorecard)
            self.assertTrue(k._last_scorecard["all_oracles_exact"])
        finally:
            k.close()


if __name__ == "__main__":
    unittest.main()
