import importlib.util
from pathlib import Path
import unittest


def _load(rel):
    spec = importlib.util.spec_from_file_location('v23_exp', str(Path(__file__).resolve().parents[1] / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV23RingKVFS(unittest.TestCase):
    def test_v23_sparse_and_ring_wal_32_64_and_compaction_crash_recovery(self):
        mod = _load('experiments/v23/experiment.py')
        for bits in (32, 64):
            res = mod.check_suite(bits, seed=2510)
            self.assertTrue(res['cuda_v23_checked'])
            self.assertGreaterEqual(res['call_sites_inlined'], 1)
            self.assertGreaterEqual(res['kv_reads_forwarded'], 1)
            self.assertGreaterEqual(res['kv_rmw_slots_cached'], 1)
            self.assertGreaterEqual(res['affine_runs_proved'], 1)
            self.assertGreaterEqual(res['escape_elided_programs'], 1)
            if res['gcc_available']:
                self.assertEqual(res['arch_comparisons'], 28)
                self.assertEqual(res['crash_recovery_checks'], 16)
                self.assertGreaterEqual(res['gcc_vectorized_loops'], 4)


if __name__ == '__main__':
    unittest.main()
