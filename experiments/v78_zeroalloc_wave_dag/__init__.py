"""v7.8 GNO-ZEROALLOC-WAVE-DAG: Zero-Alloc CSR Direct-Write Wavefront DAG & Gated Parallel Executor."""

from .runtime import (
    MODE_CSR_DIRECT_1T,
    MODE_CSR_DIRECT_MT,
    MODE_SEQ_REF,
    MODE_V77_STAGING_WAVE,
    MUTANT_BAD_CSR_OFFSET,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_NONE,
    MUTANT_SKIP_WAR_CHECK,
    MUTANT_UNSAFE_SELFLOOP,
    GnoV78Runtime,
    build_dag_profile,
    build_selfloop_diamond_profile,
    python_wave_oracle,
    run_sympy_direct_wave_proofs,
)

__all__ = [
    "MODE_SEQ_REF", "MODE_V77_STAGING_WAVE", "MODE_CSR_DIRECT_1T", "MODE_CSR_DIRECT_MT",
    "MUTANT_NONE", "MUTANT_SKIP_WAR_CHECK", "MUTANT_UNSAFE_SELFLOOP",
    "MUTANT_BAD_CSR_OFFSET", "MUTANT_BAD_SIMD_LANE",
    "GnoV78Runtime", "build_dag_profile", "build_selfloop_diamond_profile",
    "python_wave_oracle", "run_sympy_direct_wave_proofs",
]
