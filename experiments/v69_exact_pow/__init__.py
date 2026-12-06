"""v6.9 GNO-EXACT-POW: Maximal Affine-Segment Collapse, AVX-512DQ 8-Wide SIMD & Nonlinear Phase Boundary."""

from .runtime import (
    BACK_COLLAPSE_1T,
    BACK_COLLAPSE_SIMD,
    BACK_SCALAR_REF,
    BACK_SIMD_ONLY,
    MUTANT_BAD_SEG_COMPOSE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_FUSE_ACROSS_NL,
    MUTANT_NONE,
    OP_AFFINE,
    OP_MIX64,
    GnoV69Runtime,
    build_mixed_program,
    python_mixed_oracle,
    run_sympy_segment_proofs,
)

__all__ = [
    "OP_AFFINE", "OP_MIX64",
    "BACK_SCALAR_REF", "BACK_SIMD_ONLY", "BACK_COLLAPSE_1T", "BACK_COLLAPSE_SIMD",
    "MUTANT_NONE", "MUTANT_FUSE_ACROSS_NL", "MUTANT_BAD_SIMD_LANE", "MUTANT_BAD_SEG_COMPOSE",
    "GnoV69Runtime", "build_mixed_program", "python_mixed_oracle", "run_sympy_segment_proofs",
]
