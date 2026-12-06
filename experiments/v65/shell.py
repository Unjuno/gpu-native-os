"""Interactive shell wrapper for GPU-Native OS v6.5 (`GNO-UNION16`)."""
from experiments.v65.runtime import GnoV65NativeKernel


class GnoV65Shell:
    def __init__(self) -> None:
        self.kernel = GnoV65NativeKernel()

    def bench(self, regime: int = 1, n_ops: int = 46_080, seed: int = 4001, **cfg):
        return self.kernel.run_union16_bench(
            mode="v65_union16_avx512", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg or None
        )
