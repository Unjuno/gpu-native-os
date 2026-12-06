"""v7.0 GNO-COMM-REORDER: Dependence-Aware Commutative Reordering, Per-Register Affine Collapse & AVX-512DQ."""

from .runtime import (
    BACK_NAIVE_COLLAPSE_1T,
    BACK_REORDER_COLLAPSE_1T,
    BACK_REORDER_SIMD_CTX,
    BACK_SCALAR_REF,
    MUTANT_BAD_SIMD_REG,
    MUTANT_DROP_MIX64,
    MUTANT_ILLEGAL_RAW_REORDER,
    MUTANT_NONE,
    OP_ADD_REG,
    OP_AFFINE,
    OP_MIX64,
    GnoV70Runtime,
    build_multireg_program,
    python_multireg_oracle,
    run_sympy_commutation_proofs,
)

__all__ = [
    "OP_AFFINE", "OP_MIX64", "OP_ADD_REG",
    "BACK_SCALAR_REF", "BACK_NAIVE_COLLAPSE_1T", "BACK_REORDER_COLLAPSE_1T", "BACK_REORDER_SIMD_CTX",
    "MUTANT_NONE", "MUTANT_ILLEGAL_RAW_REORDER", "MUTANT_DROP_MIX64", "MUTANT_BAD_SIMD_REG",
    "GnoV70Runtime", "build_multireg_program", "python_multireg_oracle", "run_sympy_commutation_proofs",
]
