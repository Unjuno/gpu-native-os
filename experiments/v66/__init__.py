"""GPU-Native OS v6.6 (`GNO-HEAVY-LPT-66`): Disjoint Heavy-Hitter LPT Shard Placement + O(K_dirty) KV-Hash + Hybrid Spin-Barrier."""

from experiments.v66.runtime import (
    GnoV66NativeKernel,
    HeavyHitterLPTRouter,
    calibrate_heavy_hitter_router,
    preshard_ops_lpt,
)

__all__ = [
    "GnoV66NativeKernel",
    "HeavyHitterLPTRouter",
    "calibrate_heavy_hitter_router",
    "preshard_ops_lpt",
]
