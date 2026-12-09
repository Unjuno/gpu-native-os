"""Shell facade for GPU-Native OS v6.5 (`GNO-ADAPT`)."""
from typing import Any, Dict, Optional
from .runtime import GnoV65NativeKernel


class GnoV65Shell:
    def __init__(self) -> None:
        self.kernel = GnoV65NativeKernel()

    def close(self) -> None:
        self.kernel.close()

    def run_adapt_bench(
        self,
        mode: str = "v65_adapt",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        return self.kernel.run_adapt_bench(
            mode=mode, workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=config
        )
