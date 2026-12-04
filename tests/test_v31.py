import importlib.util
from pathlib import Path
import unittest


def _load(rel):
    spec = importlib.util.spec_from_file_location('v31_exp', str(Path(__file__).resolve().parents[1] / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV31UnifiedGpuNativeOS(unittest.TestCase):
    def test_v31_native_simd_jit_pipes_scripts_and_megakernel(self):
        mod = _load('experiments/v31/experiment.py')
        res = mod.check_suite(seed=3101, save_artifacts=False)
        self.assertTrue(res['cuda_v31_checked'])
        self.assertGreaterEqual(res['proc_count'], 1)
        if res['gcc_available']:
            self.assertEqual(res['verified_pairs'], 6)


if __name__ == '__main__':
    unittest.main()
