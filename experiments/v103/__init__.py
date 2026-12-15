"""GPU-Native OS v10.3: 5D GF(2^8) Weighted-Row ECC + Hardware AVX-512 GFNI + STLF-Free valignq."""

from .gf256_gfni_experiment import (
    GF256GFNIResult,
    PART_A_FAULT_MODES,
    TIERS,
    load_v103_lib,
    make_initial_state,
    python_clean_oracle_digest,
    run_part_a_equivalence,
    run_part_b_crossover,
    run_single,
)

__all__ = [
    "GF256GFNIResult",
    "PART_A_FAULT_MODES",
    "TIERS",
    "load_v103_lib",
    "make_initial_state",
    "python_clean_oracle_digest",
    "run_part_a_equivalence",
    "run_part_b_crossover",
    "run_single",
]
