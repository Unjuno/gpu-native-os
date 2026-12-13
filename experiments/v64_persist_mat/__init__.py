"""GPU-Native OS v6.4 (`GNO-PERSIST-MAT`): Persistent Spin-Barrier Warp Pool & Hybrid Evo-Bayes Search."""
from experiments.v64_persist_mat.runtime import (
    DEFAULT_V64_CFG,
    EXEC_AUTO,
    EXEC_DENSE,
    EXEC_SCALAR,
    EXEC_SPARSE,
    FAULT_DROP_ABORT,
    FAULT_NONE,
    FAULT_SKIP_NNZ,
    FAULT_TRUNC32,
    GnoV64NativeKernel,
    emit_v64_cuda_megakernel,
    eval_persist_mat_python_oracle,
)

__all__ = [
    "DEFAULT_V64_CFG", "EXEC_SCALAR", "EXEC_DENSE", "EXEC_SPARSE", "EXEC_AUTO",
    "FAULT_NONE", "FAULT_SKIP_NNZ", "FAULT_TRUNC32", "FAULT_DROP_ABORT",
    "GnoV64NativeKernel", "emit_v64_cuda_megakernel", "eval_persist_mat_python_oracle",
]
