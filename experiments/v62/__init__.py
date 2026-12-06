"""GPU-Native OS v6.2 (`GNO-DUAL-PATH` + `MM-NIG-TS-v3`): Split Hot-Scalar/Cold-SIMD4 Execution Paths & Paired-Pruning Minimax Bayesian Optimizer."""

from experiments.v62.runtime import GnoV62NativeKernel

__all__ = ["GnoV62NativeKernel"]
