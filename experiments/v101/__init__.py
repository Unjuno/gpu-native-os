"""GPU-Native OS v10.1: 3D-Diagonal Peeling Multi-Word ECC & AUTO-OMP on 8x8 Tiled-AoSoA."""
from experiments.v101.diag_peel_experiment import (
    PART_A_FAULT_MODES,
    TIERS,
    DiagPeelResult,
    load_v101_lib,
    make_init_state,
    python_v101_oracle,
    run_part_a_equivalence_matrix,
    run_part_b_auto_omp_crossover_benchmark,
    run_tier,
)

__all__ = [
    "PART_A_FAULT_MODES",
    "TIERS",
    "DiagPeelResult",
    "load_v101_lib",
    "make_init_state",
    "python_v101_oracle",
    "run_part_a_equivalence_matrix",
    "run_part_b_auto_omp_crossover_benchmark",
    "run_tier",
]
