import importlib.util
from pathlib import Path
import unittest


def _load(rel):
    spec = importlib.util.spec_from_file_location('v35_exp', str(Path(__file__).resolve().parents[1] / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV35PersistentDiskImageOS(unittest.TestCase):
    def test_v35_cold_boot_persistence_and_integrity(self):
        mod = _load('experiments/v35/experiment.py')
        res = mod.check_suite(seed=3501, save_artifacts=False)
        self.assertTrue(res['cuda_v35_checked'])
        if res['gcc_available']:
            self.assertTrue(res['cold_boot_exact'])
            self.assertTrue(res['corrupt_rejected'])
            self.assertLess(res['sparse_bytes'], res['raw_bytes'] // 10)


if __name__ == '__main__':
    unittest.main()
