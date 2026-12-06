import importlib.util
from pathlib import Path
import unittest


def _load(rel):
    spec = importlib.util.spec_from_file_location('v36_exp', str(Path(__file__).resolve().parents[1] / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV36MultiCoreAndC11Fsimg(unittest.TestCase):
    def test_v36_multicore_1m_collective_and_c11_fsimg(self):
        mod = _load('experiments/v36/experiment.py')
        res = mod.check_suite(seed=3601, save_artifacts=False)
        if res['gcc_available']:
            self.assertTrue(res['mp_1m_exact'])
            self.assertGreaterEqual(res['avail_cores'], 1)


if __name__ == '__main__':
    unittest.main()
