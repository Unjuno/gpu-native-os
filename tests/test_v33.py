import importlib.util
from pathlib import Path
import unittest


def _load(rel):
    spec = importlib.util.spec_from_file_location('v33_exp', str(Path(__file__).resolve().parents[1] / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV33GpuNativeIpcDag(unittest.TestCase):
    def test_v33_zero_copy_ipc_and_register_fused_dag(self):
        mod = _load('experiments/v33/experiment.py')
        res = mod.check_suite(seed=3301, save_artifacts=False)
        self.assertTrue(res['cuda_v33_checked'])
        if res['gcc_available']:
            self.assertEqual(res['verified_modes'], 3)


if __name__ == '__main__':
    unittest.main()
