"""GPU-Native OS v6.7 (`GNO-UNI-SHARD-67`): Unified 11-Opcode Epoch-Segmented Zero-Scatter Multi-Shard OS Kernel."""

from experiments.v67.oracle_v67 import eval_v67_uni_xor_oracle
from experiments.v67.runtime import (
    GnoV67NativeKernel,
    compile_v67_epochs,
)

__all__ = [
    "GnoV67NativeKernel",
    "compile_v67_epochs",
    "eval_v67_uni_xor_oracle",
]
