"""GPU-Native OS v6.3 (`GNO-PARETO-63`): TX-Hoisted Hot-Scalar K=1 + Branchless Cold-SIMD4 K=8 + 3-Regime Paired MM-NIG-TS-v3."""

from experiments.v63.runtime import GnoV63NativeKernel

__all__ = ["GnoV63NativeKernel"]
