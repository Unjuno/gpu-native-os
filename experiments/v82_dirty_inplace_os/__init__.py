"""v8.2 GNO-OS-V82-DIRTY-INPLACE: O(1) handle cache + dirty-row-only partial in-place dyadic kernel."""

from .runtime import (
    GNO_V82_BATCH,
    GNO_V82_DIM,
    GNO_V82_MODE_REF_DENSE,
    GNO_V82_MODE_V81_HASH_DYADIC,
    GNO_V82_MODE_V82_DIRTY_INPL,
    GNO_V82_MODE_V82_HANDLE_FULL,
    GNO_V82_MUTANT_BAD_SIMD_LANE,
    GNO_V82_MUTANT_INPLACE_WAR_HAZARD,
    GNO_V82_MUTANT_NONE,
    GNO_V82_MUTANT_SKIP_FAULT_ROLLBACK,
    GNO_V82_MUTANT_STALE_HANDLE_VERSION,
    V82Runtime,
    python_oracle_epoch,
    verify_sympy_dirty_row_invariance,
)

__all__ = [
    "GNO_V82_DIM",
    "GNO_V82_BATCH",
    "GNO_V82_MODE_REF_DENSE",
    "GNO_V82_MODE_V81_HASH_DYADIC",
    "GNO_V82_MODE_V82_HANDLE_FULL",
    "GNO_V82_MODE_V82_DIRTY_INPL",
    "GNO_V82_MUTANT_NONE",
    "GNO_V82_MUTANT_INPLACE_WAR_HAZARD",
    "GNO_V82_MUTANT_STALE_HANDLE_VERSION",
    "GNO_V82_MUTANT_SKIP_FAULT_ROLLBACK",
    "GNO_V82_MUTANT_BAD_SIMD_LANE",
    "V82Runtime",
    "python_oracle_epoch",
    "verify_sympy_dirty_row_invariance",
]
