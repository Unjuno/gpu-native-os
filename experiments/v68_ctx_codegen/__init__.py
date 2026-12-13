"""v6.8 GNO-CTX-CODEGEN: Contextual Multi-Depth Z/2^64Z Ring Fusion (k=4/8/16) & PTX 8.0 / WGSL Codegen."""

from .codegen import compile_ring_ir, emit_ptx80, emit_wgsl, validate_codegen_artifacts
from .runtime import (
    EXEC_CTX_ADAPT,
    EXEC_FUSED_1T,
    EXEC_FUSED_2T,
    EXEC_SCALAR_1T,
    MUTANT_BAD_CTX_SPLIT,
    MUTANT_BAD_POW_STEP,
    MUTANT_BAD_RLE_HDR,
    MUTANT_NONE,
    GnoV68Runtime,
    python_asid_oracle,
    run_sympy_power_proofs,
)

__all__ = [
    "EXEC_SCALAR_1T", "EXEC_FUSED_1T", "EXEC_FUSED_2T", "EXEC_CTX_ADAPT",
    "MUTANT_NONE", "MUTANT_BAD_POW_STEP", "MUTANT_BAD_CTX_SPLIT", "MUTANT_BAD_RLE_HDR",
    "GnoV68Runtime", "python_asid_oracle", "run_sympy_power_proofs",
    "compile_ring_ir", "emit_ptx80", "emit_wgsl", "validate_codegen_artifacts",
]
