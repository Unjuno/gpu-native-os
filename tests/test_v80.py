"""Unit tests for GPU-Native OS v8.0 (`GNO-V8-RELEASE-HARNESS`)."""
import unittest

from experiments.v80.gpu_harness import build_manifest, probe_hardware


class TestGnoV80ReleaseHarness(unittest.TestCase):
    def test_v80_hardware_honesty_and_full_v61_to_v79_manifest_integrity(self) -> None:
        hw = probe_hardware()
        self.assertIn("physical_gpu_ready", hw)
        # If nvcc or nvidia-smi is absent, physical_gpu_ready MUST be False (strict honesty)
        if not (hw["nvcc"] and hw["nvidia_smi"]):
            self.assertFalse(hw["physical_gpu_ready"])

        m = build_manifest()
        self.assertEqual(m["versions_covered"], 19)
        for v in m["versions"]:
            self.assertEqual(v["has_dir"], 1, f"Missing dir for {v['version']}")
            self.assertEqual(v["has_unit_test"], 1, f"Missing unit test for {v['version']}")

        for art in m["gpu_and_formal_artifacts"]:
            self.assertEqual(art["present"], 1, f"Missing artifact {art['path']}")
            self.assertEqual(len(art["sha256_12"]), 12)


if __name__ == "__main__":
    unittest.main()
