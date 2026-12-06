"""v6.6 GNO-AUTO-HYBRID: Per-Wavefront Hybrid Scheduler, Adaptive Checkpoint Compression & 3-Way Policy Search."""

from .runtime import (
    MODE_SEQ_REF,
    MODE_DAG_WAVE_2T,
    MODE_OPT_SPEC_2T,
    MODE_HYBRID_ADAPT,
    COMP_RAW,
    COMP_DELTA_VARINT,
    COMP_ADAPTIVE,
    MUTANT_NONE,
    MUTANT_SKIP_LAST_TASK,
    MUTANT_BAD_VARINT,
    MUTANT_BAD_PARENT_XOR,
    GnoV66Runtime,
    python_dag_oracle,
    build_workload,
    run_sympy_formal_proofs,
)

__all__ = [
    "MODE_SEQ_REF",
    "MODE_DAG_WAVE_2T",
    "MODE_OPT_SPEC_2T",
    "MODE_HYBRID_ADAPT",
    "COMP_RAW",
    "COMP_DELTA_VARINT",
    "COMP_ADAPTIVE",
    "MUTANT_NONE",
    "MUTANT_SKIP_LAST_TASK",
    "MUTANT_BAD_VARINT",
    "MUTANT_BAD_PARENT_XOR",
    "GnoV66Runtime",
    "python_dag_oracle",
    "build_workload",
    "run_sympy_formal_proofs",
]
