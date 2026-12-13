"""v7.4 GNO-UNIFIED-OS: 5-Stage Full-Stack Ablation (Sparse CoW VM + Comm Collapse + Autoboot + AVX-512DQ)."""

from .runtime import (
    MUTANT_BAD_AFFINE_COMPOSE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_COW_LEAK,
    MUTANT_NONE,
    MUTANT_SKIP_TX_ROLLBACK,
    OP_AFFINE,
    OP_MIX64,
    STAGE_S0_REF_FLAT,
    STAGE_S1_SPARSE_COW,
    STAGE_S2_COMM_COLLAPSE,
    STAGE_S3_AUTOBOOT_LOOP,
    STAGE_S4_UNIFIED_AVX512,
    GnoV74Runtime,
    build_unified_profile,
    python_unified_oracle,
    run_sympy_unified_proofs,
)

__all__ = [
    "OP_AFFINE", "OP_MIX64",
    "STAGE_S0_REF_FLAT", "STAGE_S1_SPARSE_COW", "STAGE_S2_COMM_COLLAPSE",
    "STAGE_S3_AUTOBOOT_LOOP", "STAGE_S4_UNIFIED_AVX512",
    "MUTANT_NONE", "MUTANT_COW_LEAK", "MUTANT_SKIP_TX_ROLLBACK",
    "MUTANT_BAD_AFFINE_COMPOSE", "MUTANT_BAD_SIMD_LANE",
    "GnoV74Runtime", "build_unified_profile", "python_unified_oracle", "run_sympy_unified_proofs",
]
