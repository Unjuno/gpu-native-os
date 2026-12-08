"""v7.7 GNO-SPEC-DAG-TX: Speculative OCC Selective Re-Execution & Wavefront Topological DAG Scheduler."""

from .runtime import (
    MODE_AUTO_SPEC_GATE,
    MODE_DAG_WAVEFRONT,
    MODE_SEQ_REF,
    MODE_SPEC_COARSE_ABORT,
    MODE_SPEC_SELECTIVE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_BAD_WAVE_LEVEL,
    MUTANT_NONE,
    MUTANT_SKIP_RAW_CHECK,
    MUTANT_SKIP_WAW_ORDER,
    GnoV77Runtime,
    build_dag_profile,
    build_diamond_holdout_profile,
    python_dag_tx_oracle,
    run_sympy_dag_proofs,
)

__all__ = [
    "MODE_SEQ_REF", "MODE_SPEC_COARSE_ABORT", "MODE_SPEC_SELECTIVE",
    "MODE_DAG_WAVEFRONT", "MODE_AUTO_SPEC_GATE",
    "MUTANT_NONE", "MUTANT_SKIP_RAW_CHECK", "MUTANT_SKIP_WAW_ORDER",
    "MUTANT_BAD_WAVE_LEVEL", "MUTANT_BAD_SIMD_LANE",
    "GnoV77Runtime", "build_dag_profile", "build_diamond_holdout_profile",
    "python_dag_tx_oracle", "run_sympy_dag_proofs",
]
