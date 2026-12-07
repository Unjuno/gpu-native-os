"""Interactive shell helper for GPU-Native OS v6.8 (`GNO-OPT16`)."""
from experiments.v68.runtime import GnoV68NativeKernel

def quick_demo() -> dict:
    k = GnoV68NativeKernel()
    try:
        return k.run_opt16_bench("v68_opt16_avx512", 2, 46080, 0, 4301)
    finally:
        k.close()
