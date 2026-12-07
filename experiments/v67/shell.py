"""Interactive shell wrapper for GPU-Native OS v6.7 (`GNO-BATCH16`)."""
from experiments.v67.runtime import GnoV67NativeKernel


class GnoV67Shell:
    def __init__(self) -> None:
        self.kernel = GnoV67NativeKernel()

    def bench(self, regime: int = 1, n_ops: int = 46_080, seed: int = 4201, **cfg):
        return self.kernel.run_batch16_bench(
            mode="v67_batch16_avx512", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg or None
        )
