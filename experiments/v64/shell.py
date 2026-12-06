"""Shell facade for GPU-Native OS v6.4 (`GNO-PIPE`)."""
from typing import Any, Dict, Optional
from .runtime import GnoV64NativeKernel


class GnoV64Shell:
    def __init__(self) -> None:
        self.kernel = GnoV64NativeKernel()

    def close(self) -> None:
        self.kernel.close()

    def run_pipe_bench(
        self,
        mode: str = "v64_pipe",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        return self.kernel.run_pipe_bench(
            mode=mode, workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=config
        )
