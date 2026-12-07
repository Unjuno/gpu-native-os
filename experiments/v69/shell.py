"""Shell facade for GPU-Native OS v6.9 (`GNO-COMPACT`)."""
from typing import Any, Dict, Optional
from .runtime import GnoV69NativeKernel


class GnoV69Shell:
    def __init__(self) -> None:
        self.kernel = GnoV69NativeKernel()

    def close(self) -> None:
        self.kernel.close()

    def run_compact_bench(
        self,
        mode: str = "v69_compact",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        return self.kernel.run_compact_bench(
            mode=mode, workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=config
        )
