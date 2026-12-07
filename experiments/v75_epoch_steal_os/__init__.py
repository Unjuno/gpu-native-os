"""v7.5 GNO-EPOCH-STEAL-OS: Zero-Copy Dual-Generation CoW Slab & Lock-Free Cross-ASID Work-Stealing."""

from .runtime import (
    MODE_EPOCH_ZEROCOPY_1T,
    MODE_STATIC_ASID_MT,
    MODE_STEAL_MT,
    MODE_V74_COMPACT_1T,
    MUTANT_BAD_AFFINE_COMPOSE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_GEN_CORRUPT,
    MUTANT_NONE,
    MUTANT_SKIP_FAULT_ROLLBACK,
    OP_AFFINE,
    OP_MIX64,
    GnoV75Runtime,
    build_epoch_profile,
    python_epoch_oracle,
    run_sympy_epoch_proofs,
)

__all__ = [
    "OP_AFFINE", "OP_MIX64",
    "MODE_V74_COMPACT_1T", "MODE_EPOCH_ZEROCOPY_1T", "MODE_STATIC_ASID_MT", "MODE_STEAL_MT",
    "MUTANT_NONE", "MUTANT_GEN_CORRUPT", "MUTANT_SKIP_FAULT_ROLLBACK",
    "MUTANT_BAD_AFFINE_COMPOSE", "MUTANT_BAD_SIMD_LANE",
    "GnoV75Runtime", "build_epoch_profile", "python_epoch_oracle", "run_sympy_epoch_proofs",
]
