"""GPU-Native OS v10.3: 5D GFNI Reed-Solomon GF(2^8) + Lazy-Axis Clean-Fast-Path Scrub on 8x8 Tiled-AoSoA."""
from .gfni_rs_lazy_experiment import (
    GFNIRSLazyResult,
    PART_A_FAULT_MODES,
    TIERS,
    load_v103_lib,
    make_init_state,
    python_v103_oracle,
    run_part_a_equivalence_matrix,
    run_part_b_lazy_scrub_crossover,
    run_tier,
)

__all__ = [
    "GFNIRSLazyResult",
    "PART_A_FAULT_MODES",
    "TIERS",
    "load_v103_lib",
    "make_init_state",
    "python_v103_oracle",
    "run_part_a_equivalence_matrix",
    "run_part_b_lazy_scrub_crossover",
    "run_tier",
]
