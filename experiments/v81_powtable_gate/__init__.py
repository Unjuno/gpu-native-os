"""v8.1 GNO-OS-V81-POWTABLE-GATE: Cached dyadic power table + exact NNZ cost-gated router."""

from .runtime import (
    GNO_V81_BATCH,
    GNO_V81_DIM,
    GNO_V81_MODE_REF_DENSE,
    GNO_V81_MODE_V80_CACHED_TICK,
    GNO_V81_MODE_V80_RECOMP_POW,
    GNO_V81_MODE_V81_COST_GATED,
    GNO_V81_MODE_V81_DYADIC_TABLE,
    GNO_V81_MUTANT_BAD_SIMD_LANE,
    GNO_V81_MUTANT_DROP_DYADIC_BIT,
    GNO_V81_MUTANT_NONE,
    GNO_V81_MUTANT_SKIP_FAULT_ROLLBACK,
    GNO_V81_MUTANT_STALE_CACHE_KEY,
    V81Runtime,
    python_oracle_epoch,
    verify_sympy_dyadic_decomposition,
)

__all__ = [
    "GNO_V81_DIM",
    "GNO_V81_BATCH",
    "GNO_V81_MODE_REF_DENSE",
    "GNO_V81_MODE_V80_CACHED_TICK",
    "GNO_V81_MODE_V80_RECOMP_POW",
    "GNO_V81_MODE_V81_DYADIC_TABLE",
    "GNO_V81_MODE_V81_COST_GATED",
    "GNO_V81_MUTANT_NONE",
    "GNO_V81_MUTANT_DROP_DYADIC_BIT",
    "GNO_V81_MUTANT_STALE_CACHE_KEY",
    "GNO_V81_MUTANT_SKIP_FAULT_ROLLBACK",
    "GNO_V81_MUTANT_BAD_SIMD_LANE",
    "V81Runtime",
    "python_oracle_epoch",
    "verify_sympy_dyadic_decomposition",
]
