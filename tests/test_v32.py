import importlib.util
from pathlib import Path
import unittest


def _load(rel):
    spec = importlib.util.spec_from_file_location('v32_exp', str(Path(__file__).resolve().parents[1] / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV32GnoCPredicatedOS(unittest.TestCase):
    def test_v32_gnoc_compiler_predicated_simd_jit_and_cuda(self):
        mod = _load('experiments/v32/experiment.py')
        res = mod.check_suite(seed=3201, save_artifacts=False)
        self.assertTrue(res['cuda_v32_checked'])
        if res['gcc_available']:
            self.assertEqual(res['verified_pairs'], 6)


if __name__ == '__main__':
    unittest.main()
