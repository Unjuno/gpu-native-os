"""GNO-OS-V84-SCAN-RESISTANT-CACHE: Adaptive SLRU+MRU multi-program plan cache OS."""

from .experiment import (
    build_schedules,
    compare_policy_search_methods,
    run_full_experiment,
    run_mutant_kill_suite,
)
from .runtime import (
    GNO_V84_CACHE_SLOTS,
    GNO_V84_MODE_M0_REF_DENSE,
    GNO_V84_MODE_M1_V83_LRU_8,
    GNO_V84_MODE_M2_V84_MRU_8,
    GNO_V84_MODE_M3_V84_SLRU_8,
    GNO_V84_MODE_M4_V84_ADAPTIVE,
    CachePolicy,
    V84Runtime,
    python_oracle_trace,
    verify_sympy_policy_invariance,
)

__all__ = [
    "CachePolicy",
    "GNO_V84_CACHE_SLOTS",
    "GNO_V84_MODE_M0_REF_DENSE",
    "GNO_V84_MODE_M1_V83_LRU_8",
    "GNO_V84_MODE_M2_V84_MRU_8",
    "GNO_V84_MODE_M3_V84_SLRU_8",
    "GNO_V84_MODE_M4_V84_ADAPTIVE",
    "V84Runtime",
    "build_schedules",
    "compare_policy_search_methods",
    "python_oracle_trace",
    "run_full_experiment",
    "run_mutant_kill_suite",
    "verify_sympy_policy_invariance",
]
