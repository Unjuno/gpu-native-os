"""GPU-Native OS v10.2: 4D Anti-Diagonal Peeling + Bounded GF(2) ECC & AUTO-OMP-v2 on 8x8 Tiled-AoSoA."""
from experiments.v102.antidiag_gf2_experiment import (
    PART_A_FAULT_MODES,
    TIERS,
    AntiDiagGF2Result,
    load_v102_lib,
    make_init_state,
    python_v102_oracle,
    run_part_a_equivalence_matrix,
    run_part_b_contention_omp_crossover_benchmark,
    run_tier,
)

__all__ = [
    "PART_A_FAULT_MODES",
    "TIERS",
    "AntiDiagGF2Result",
    "load_v102_lib",
    "make_init_state",
    "python_v102_oracle",
    "run_part_a_equivalence_matrix",
    "run_part_b_contention_omp_crossover_benchmark",
    "run_tier",
]
