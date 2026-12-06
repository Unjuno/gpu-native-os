"""GPU-Native OS v6.5 (`GNO-DAG-COMP`): DAG Wavefront Scheduler & Lossless Delta Compression."""
from experiments.v65_dag_comp.runtime import (
    DEFAULT_V65_CFG,
    SCHED_DAG_WAVE,
    SCHED_OPT_SPEC,
    SCHED_SEQ_REF,
    GnoV65NativeKernel,
    emit_v65_cuda_megakernel,
    eval_dag_python_oracle,
)

__all__ = [
    "DEFAULT_V65_CFG", "SCHED_SEQ_REF", "SCHED_OPT_SPEC", "SCHED_DAG_WAVE",
    "GnoV65NativeKernel", "emit_v65_cuda_megakernel", "eval_dag_python_oracle",
]
