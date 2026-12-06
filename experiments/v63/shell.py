"""Interactive shell interface for GPU-Native OS v6.3 (`GNO-KV16-S5`)."""
from typing import Any, Dict, Optional

from experiments.v63.runtime import GnoV63NativeKernel


class GnoV63Shell:
    def __init__(self) -> None:
        self._kernel = GnoV63NativeKernel()

    def run_bench(
        self,
        mode: str = "v63_kv16s5",
        workers: int = 2,
        n_ops: int = 184_320,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self._kernel.run_kv16s5_bench(
            mode=mode, workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=config
        )

    def close(self) -> None:
        self._kernel.close()
