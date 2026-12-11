"""GPU-Native OS v10.0: Zero-Extra-Storage Peeling + Line-Burst Multi-Word ECC & OpenMP AoSoA."""
from experiments.v100.peel_burst_experiment import (
    PART_A_FAULT_MODES,
    TIERS,
    PeelBurstResult,
    load_v100_lib,
    make_init_state,
    python_v100_oracle,
    run_part_a_equivalence_matrix,
    run_part_b_out_of_l2_omp_benchmark,
    run_tier,
)

__all__ = [
    "PART_A_FAULT_MODES",
    "TIERS",
    "PeelBurstResult",
    "load_v100_lib",
    "make_init_state",
    "python_v100_oracle",
    "run_part_a_equivalence_matrix",
    "run_part_b_out_of_l2_omp_benchmark",
    "run_tier",
]
