"""v7.1 GNO-AUTOBOOT-E2E: Minimal-CPU Host Loop vs Persistent Autonomous GPU-Native OS Lifecycle."""

from .runtime import (
    ARCH_GPU_AUTOBOOT,
    ARCH_MIN_CPU_COLLAPSE,
    ARCH_MIN_CPU_HOST,
    MUTANT_BAD_CKPT_RESTORE,
    MUTANT_LEAK_TO_SIBLING,
    MUTANT_NONE,
    MUTANT_SKIP_ROLLBACK,
    OP_AFFINE,
    OP_MIX64,
    GnoV71Runtime,
    build_os_scenario,
    python_os_lifecycle_oracle,
    run_sympy_tx_proofs,
)

__all__ = [
    "OP_AFFINE", "OP_MIX64",
    "ARCH_MIN_CPU_HOST", "ARCH_MIN_CPU_COLLAPSE", "ARCH_GPU_AUTOBOOT",
    "MUTANT_NONE", "MUTANT_LEAK_TO_SIBLING", "MUTANT_SKIP_ROLLBACK", "MUTANT_BAD_CKPT_RESTORE",
    "GnoV71Runtime", "build_os_scenario", "python_os_lifecycle_oracle", "run_sympy_tx_proofs",
]
