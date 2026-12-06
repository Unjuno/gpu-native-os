"""GPU-Native OS v6.3 (`GNO-MAT-EVO`): Hierarchical Matrix/Sparse-Delta ISA & Search Method Comparison."""
from experiments.v63_mat_evo.runtime import (
    DEFAULT_V63_CFG,
    EXEC_AUTO,
    EXEC_DENSE,
    EXEC_SCALAR,
    EXEC_SPARSE,
    GnoV63NativeKernel,
    emit_v63_cuda_megakernel,
    emit_v63_wgsl_kernel,
    eval_mat_evo_python_oracle,
    verify_formal_ring_equivalence_sympy,
)

__all__ = [
    "DEFAULT_V63_CFG",
    "EXEC_SCALAR",
    "EXEC_DENSE",
    "EXEC_SPARSE",
    "EXEC_AUTO",
    "GnoV63NativeKernel",
    "emit_v63_cuda_megakernel",
    "emit_v63_wgsl_kernel",
    "eval_mat_evo_python_oracle",
    "verify_formal_ring_equivalence_sympy",
]
