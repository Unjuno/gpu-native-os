"""v8.0 GNO-OS-V8-CACHED-MAT: Zero-alloc content-addressed plan cache + O(log L) modular matrix powering."""

from .runtime import (
    GNO_V80_DIM,
    GNO_V80_BATCH,
    GNO_V80_MODE_REF_DENSE_16T,
    GNO_V80_MODE_V79_REPLAN_16T,
    GNO_V80_MODE_CACHED_PLAN_16T,
    GNO_V80_MODE_POWER_SKIP_16T,
    GNO_V80_MUTANT_NONE,
    GNO_V80_MUTANT_BAD_POW_EXP,
    GNO_V80_MUTANT_STALE_CACHE_KEY,
    GNO_V80_MUTANT_SKIP_FAULT_ROLLBACK,
    GNO_V80_MUTANT_BAD_SIMD_LANE,
    V80Runtime,
    python_oracle_epoch,
    verify_sympy_power_associativity,
)

__all__ = [
    "GNO_V80_DIM",
    "GNO_V80_BATCH",
    "GNO_V80_MODE_REF_DENSE_16T",
    "GNO_V80_MODE_V79_REPLAN_16T",
    "GNO_V80_MODE_CACHED_PLAN_16T",
    "GNO_V80_MODE_POWER_SKIP_16T",
    "GNO_V80_MUTANT_NONE",
    "GNO_V80_MUTANT_BAD_POW_EXP",
    "GNO_V80_MUTANT_STALE_CACHE_KEY",
    "GNO_V80_MUTANT_SKIP_FAULT_ROLLBACK",
    "GNO_V80_MUTANT_BAD_SIMD_LANE",
    "V80Runtime",
    "python_oracle_epoch",
    "verify_sympy_power_associativity",
]
