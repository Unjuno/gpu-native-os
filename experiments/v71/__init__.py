"""GPU-Native OS v7.1 (`GNO-MATRIX-ISA-71`): Exact Integer Matrix-Opcode Hierarchical Execution (Dense vs Fused-Composition vs Sparse-Delta) + Online Granularity Selector."""

from experiments.v71.runtime import (
    GnoV71MatrixKernel,
    eval_v71_matrix_oracle,
    generate_v71_matrix_trace,
)

__all__ = [
    "GnoV71MatrixKernel",
    "eval_v71_matrix_oracle",
    "generate_v71_matrix_trace",
]
