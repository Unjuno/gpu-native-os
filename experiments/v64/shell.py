"""GPU-Native OS v6.4 Shell (`GNO-ADAPT16`)."""
from experiments.v64.runtime import GnoV64NativeKernel


class GnoV64Shell:
    """Thin interactive wrapper for v6.4 (`GNO-ADAPT16`) benchmarks."""

    def __init__(self, workers: int = 2):
        self.workers = workers
        self.kernel = GnoV64NativeKernel()

    def run_bench(self, regime: int = 1, n_ops: int = 46_080, seed: int = 4001, config=None):
        return self.kernel.run_adapt16_bench(
            mode="v64_adapt16_avx512",
            workers=self.workers,
            n_ops=n_ops,
            regime=regime,
            seed=seed,
            config=config,
        )
