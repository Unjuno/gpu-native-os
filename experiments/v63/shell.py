"""GPU-Native OS v6.3 Shell (`GNO-FUSE16`)."""
from typing import Any, Dict, Optional

from experiments.v63.runtime import GnoV63NativeKernel


class GnoV63Shell:
    def __init__(self) -> None:
        self.kernel = GnoV63NativeKernel()

    def run_bench(
        self,
        mode: str = "v63_fuse16_avx512",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 4001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        return self.kernel.run_fuse16_bench(
            mode=mode, workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=config
        )

    def close(self) -> None:
        self.kernel.close()
