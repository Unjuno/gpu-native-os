"""GPU-Native OS v6.2 Interactive Shell (`GNO-VEC16`)."""
from typing import Any, Dict, Optional

from experiments.v61.shell import GnoShellV61
from experiments.v62.runtime import GnoV62NativeKernel, emit_v62_cuda_megakernel


class GnoShellV62(GnoShellV61):
    """Extends GnoShellV61 with `vec16_bench` and `vec16_cuda_emit` commands."""

    def __init__(self, kernel: Optional[GnoV62NativeKernel] = None):
        super().__init__(kernel=kernel or GnoV62NativeKernel())

    def cmd_vec16_bench(
        self,
        mode: str = "v62_vec16_avx512",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        return self.k.run_vec16_bench(
            mode=mode, workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=config
        )

    def cmd_vec16_cuda_emit(self, out_path: str) -> str:
        return emit_v62_cuda_megakernel(out_path)
