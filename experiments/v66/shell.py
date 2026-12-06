"""Shell facade for GPU-Native OS v6.6 (`GNO-FUSE`)."""
from typing import Any, Dict, Optional
from .runtime import GnoV66NativeKernel


class GnoV66Shell:
    def __init__(self) -> None:
        self.kernel = GnoV66NativeKernel()

    def close(self) -> None:
        self.kernel.close()

    def run_fuse_bench(
        self,
        mode: str = "v66_fuse",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        return self.kernel.run_fuse_bench(
            mode=mode, workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=config
        )
