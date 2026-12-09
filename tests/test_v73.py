"""Fast unit tests for GPU-Native OS v7.3 (`GNO-EVO-BO`) search engines & oracle exactness.
Adds zero new C compilation (reuses v7.2 kernel) to stay well within GitHub Actions CI budget.
"""
import unittest

from experiments.v72.runtime import DEFAULT_CFG_V72, GnoV72NativeKernel, eval_asplit_python_oracle
from experiments.v73.search_engines import (
    SEARCH_SPACE,
    encode_cfg,
    run_bayesian_gp_search,
    run_evolutionary_search,
    run_random_search,
)


class TestV73EvoBo(unittest.TestCase):
    def test_search_engines_converge_on_synthetic_landscape(self) -> None:
        target = {k: vals[-1] for k, vals in SEARCH_SPACE.items()}
        t_vec = encode_cfg(target)

        def sphere(cfg):
            d = encode_cfg(cfg) - t_vec
            return float((d * d).sum())

        rs = run_random_search(sphere, budget=24, seed=101)
        ea = run_evolutionary_search(sphere, budget=24, seed=101)
        bo = run_bayesian_gp_search(sphere, budget=24, seed=101)
        self.assertEqual(len(rs["history"]), 24)
        self.assertEqual(len(ea["history"]), 24)
        self.assertEqual(len(bo["history"]), 24)
        self.assertLessEqual(bo["best_score"], rs["best_score"] + 0.5)

    def test_discovered_configs_are_bit_exact_vs_oracle(self) -> None:
        k = GnoV72NativeKernel()
        try:
            def eval_fast(cfg):
                c = dict(DEFAULT_CFG_V72); c.update(cfg)
                r = k.run_asplit_bench("v72_asplit", workers=1, n_ops=4_800, regime=1, seed=3001, config=c)
                return float(r["elapsed_us"])

            bo = run_bayesian_gp_search(eval_fast, budget=10, seed=7301, n_init=4, cand_pool=64)
            best_c = dict(DEFAULT_CFG_V72); best_c.update(bo["best_cfg"])
            for reg in (0, 1, 2):
                r = k.run_asplit_bench("v72_asplit", workers=2, n_ops=4_800, regime=reg, seed=5001, config=best_c)
                oracle = eval_asplit_python_oracle(n_ops=4_800, regime=reg, seed=5001)
                self.assertEqual(r["read_xor_64"], oracle["read_xor_64"])
                self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"])
        finally:
            k.close()


if __name__ == "__main__":
    unittest.main()
