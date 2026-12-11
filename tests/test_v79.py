"""Regression & verification tests for GPU-Native OS v7.9 (`GNO-META-SEARCH-COMPILER-79`)."""
from __future__ import annotations

from experiments.v79.experiment import build_regime_suite, measure_all_backends_on_suite
from experiments.v79.meta_search import (
    BACKENDS,
    POLICY_DIM,
    run_bayesian_opt_gp_ei,
    run_evolutionary_search,
    run_random_search,
    select_backend_from_policy,
)


def test_v79_search_algorithms_converge_on_synthetic_bowl() -> None:
    target = [0.25, 0.70, 0.40, 0.60, 0.50, 0.30]

    def _obj(x):
        return sum((a - b) ** 2 for a, b in zip(x, target))

    for fn in (run_random_search, run_evolutionary_search, run_bayesian_opt_gp_ei):
        bx, by, trace = fn(_obj, budget=18, seed=42)
        assert len(bx) == POLICY_DIM
        assert len(trace) == 18
        assert trace[-1] <= trace[0]
        assert by < 0.8


def test_v79_policy_routing_and_bit_exact_backends() -> None:
    suite = build_regime_suite("train")[:2]
    meas, checks, mismatches = measure_all_backends_on_suite(suite, n_trials=2)
    assert checks == 2 * len(BACKENDS) * 2
    assert mismatches == 0
    for reg in suite:
        chosen = select_backend_from_policy(reg["features"], [0.5] * POLICY_DIM)
        assert chosen in BACKENDS
        assert meas[reg["name"]][chosen]["p50"] > 0.0
