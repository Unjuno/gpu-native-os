"""Interactive shell wrapper for GPU-Native OS v6.6 (`GNO-SPEC16`)."""
from experiments.v66.runtime import GnoV66NativeKernel


class GnoV66Shell:
    def __init__(self) -> None:
        self.kernel = GnoV66NativeKernel()

    def bench(self, regime: int = 1, n_ops: int = 46_080, seed: int = 4101, **cfg):
        return self.kernel.run_spec16_bench(
            mode="v66_spec16_avx512", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg or None
        )
