"""v7.9 GNO-SPARSE-MAT-CKPT: Exact 64-Bit Modular Matrix-ISA Sparsification, Fill-In Gate & Delta Checkpoint."""

from .runtime import (
    GATE_DENSE_COMPOSE,
    GATE_DENSE_STEP,
    GATE_SPARSE_COMPOSE,
    GATE_SPARSE_STEP,
    MODE_DENSE_COMPOSE,
    MODE_DENSE_STEP,
    MODE_SPARSE_GATE_DELTA,
    MODE_SPARSE_STEP,
    MUTANT_BAD_MAT_COMPOSE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_DROP_CSR_NNZ,
    MUTANT_NONE,
    MUTANT_SKIP_DELTA_ROLLBACK,
    GnoV79Runtime,
    build_mat_profile,
    python_mat_oracle,
    run_sympy_mat_proofs,
)

__all__ = [
    "MODE_DENSE_STEP", "MODE_DENSE_COMPOSE", "MODE_SPARSE_STEP", "MODE_SPARSE_GATE_DELTA",
    "GATE_DENSE_STEP", "GATE_DENSE_COMPOSE", "GATE_SPARSE_STEP", "GATE_SPARSE_COMPOSE",
    "MUTANT_NONE", "MUTANT_BAD_MAT_COMPOSE", "MUTANT_DROP_CSR_NNZ",
    "MUTANT_SKIP_DELTA_ROLLBACK", "MUTANT_BAD_SIMD_LANE",
    "GnoV79Runtime", "build_mat_profile", "python_mat_oracle", "run_sympy_mat_proofs",
]
