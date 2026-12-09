"""GNO-OS-V83-MULTIPROG-LRU: 8-slot zero-allocation LRU multi-program plan cache OS."""

from .experiment import build_schedules, run_full_experiment, run_mutant_kill_suite
from .runtime import (
    GNO_V83_CACHE_SLOTS,
    GNO_V83_MODE_M0_REF_DENSE,
    GNO_V83_MODE_M1_V82_SINGLE_SLOT,
    GNO_V83_MODE_M2_DIRECT_MAPPED_8,
    GNO_V83_MODE_M3_LRU_8,
    V83Runtime,
    python_oracle_trace,
    verify_sympy_multiprog_isolation,
)

__all__ = [
    "GNO_V83_CACHE_SLOTS",
    "GNO_V83_MODE_M0_REF_DENSE",
    "GNO_V83_MODE_M1_V82_SINGLE_SLOT",
    "GNO_V83_MODE_M2_DIRECT_MAPPED_8",
    "GNO_V83_MODE_M3_LRU_8",
    "V83Runtime",
    "build_schedules",
    "python_oracle_trace",
    "run_full_experiment",
    "run_mutant_kill_suite",
    "verify_sympy_multiprog_isolation",
]
