import importlib.util
from pathlib import Path
import unittest


def _load(rel):
    spec = importlib.util.spec_from_file_location('v30_exp', str(Path(__file__).resolve().parents[1] / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV30GpuNativeCliOS(unittest.TestCase):
    def test_v30_vfs_tty_gfx_shell_and_wal_recovery(self):
        mod = _load('experiments/v30/experiment.py')
        for seed in (3001, 3002):
            res = mod.check_suite(seed=seed, save_artifacts=False)
            self.assertEqual(res['cmd_checks'], 19)
            self.assertTrue(res['crash_rollback_ok'])
            self.assertTrue(res['cuda_v30_checked'])


if __name__ == '__main__':
    unittest.main()
