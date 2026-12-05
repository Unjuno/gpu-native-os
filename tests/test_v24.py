import importlib.util
from pathlib import Path
import unittest


def _load(rel):
    spec = importlib.util.spec_from_file_location('v24_exp', str(Path(__file__).resolve().parents[1] / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV24PrioPubSubOS(unittest.TestCase):
    def test_v24_priority_bucketed_pubsub_32_64_and_crash_recovery(self):
        mod = _load('experiments/v24/experiment.py')
        for bits in (32, 64):
            res = mod.check_suite(bits, seed=2610)
            self.assertTrue(res['cuda_v24_checked'])
            self.assertGreaterEqual(res['call_sites_inlined'], 1)
            self.assertGreaterEqual(res['kv_rmw_slots_cached'], 1)
            self.assertGreaterEqual(res['direct_pub_programs'], 1)
            self.assertGreaterEqual(res['affine_runs_proved'], 1)
            self.assertGreaterEqual(res['escape_elided_programs'], 1)
            if res['gcc_available']:
                self.assertEqual(res['arch_comparisons'], 12)
                self.assertEqual(res['crash_recovery_checks'], 6)
                self.assertGreaterEqual(res['gcc_vectorized_loops'], 4)


if __name__ == '__main__':
    unittest.main()
