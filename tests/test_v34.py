import importlib.util
from pathlib import Path
import unittest


def _load(rel):
    spec = importlib.util.spec_from_file_location('v34_exp', str(Path(__file__).resolve().parents[1] / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV34NStageCollectiveDag(unittest.TestCase):
    def test_v34_nstage_zero_materialization_collective_reduce(self):
        mod = _load('experiments/v34/experiment.py')
        res = mod.check_suite(seed=3401, save_artifacts=False)
        self.assertTrue(res['cuda_v34_checked'])
        if res['gcc_available']:
            self.assertEqual(res['verified_modes'], 3)


if __name__ == '__main__':
    unittest.main()
