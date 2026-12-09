import unittest

from experiments.v87.arch_coopt_experiment import (
    ALL_CONFIGS,
    ArchWorkload,
    build_workload,
    ensure_lib,
    eval_cfg_c,
    python_arch_oracle,
    run_optimizer,
)


class TestGnoV87ArchMetaSearch(unittest.TestCase):
    def test_v87_all_64_joint_configs_bit_exact_against_python_oracle(self):
        lib = ensure_lib()
        w = ArchWorkload("test_exact_64", "test", 24, 8, "block_diag", 6, 40, 0.45, 3, 4, 0.50, 9871)
        wb = build_workload(w)
        py_digest = python_arch_oracle(wb)

        for cfg in ALL_CONFIGS:
            res = eval_cfg_c(lib, wb, cfg, trials=1)
            self.assertEqual(res["digest"], py_digest, f"Oracle mismatch on cfg={cfg}")

    def test_v87_all_5_optimizers_respect_equal_budget_and_beat_naive(self):
        # Deterministic synthetic landscape over all 64 configs
        scores = {}
        for cfg in ALL_CONFIGS:
            d, t, c, u = cfg
            scores[cfg] = 100.0 / d + (12.0 if c == 0 else 2.0) + (15.0 if u == 0 else 3.0) + abs(t - 32) * 0.1
        opt_v = min(scores.values())
        for algo in ("random_search", "evolutionary_ea", "simulated_annealing", "surrogate_gp_ei", "hybrid_fs_lp_v87"):
            calls = []
            def counted_fn(c):
                calls.append(c)
                return scores[c]
            best_c, best_v = run_optimizer(algo, counted_fn, budget=16, seed=42)
            self.assertLessEqual(len(calls), 16, f"{algo} exceeded budget!")
            self.assertEqual(best_v, scores[best_c])
            self.assertLess(best_v, scores[(1, 8, 0, 0)], f"{algo} failed to beat naive!")
            self.assertGreaterEqual(best_v, opt_v)


if __name__ == "__main__":
    unittest.main()
