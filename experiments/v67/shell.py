"""Shell facade for GPU-Native OS v6.7 (`GNO-INDEX`)."""
from typing import Any, Dict, Optional
from .runtime import GnoV67NativeKernel


class GnoV67Shell:
    def __init__(self) -> None:
        self.kernel = GnoV67NativeKernel()

    def close(self) -> None:
        self.kernel.close()

    def run_index_bench(
        self,
        mode: str = "v67_index",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        return self.kernel.run_index_bench(
            mode=mode, workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=config
        )
