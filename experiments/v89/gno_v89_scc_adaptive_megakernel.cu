/*
 * v8.9 GNO-SCC-ADAPTIVE-DISPATCH-IR — Persistent CUDA Megakernel Design Specification
 *
 * HARDWARE DISCLOSURE:
 *   physical_gpu_ready = false
 *   This file is an architectural design specification for a GPU-native persistent
 *   megakernel combining:
 *     (1) Reachability gather-amplification (rho = sum_in / total_d) adaptive dispatch
 *         between register-resident indexed SCC apply (low rho) and shared-memory staged
 *         SCC apply (high rho, e.g. deep SCC chains), and
 *     (2) 2-hit frequency-gated LRU bucket-matrix admission to avoid cold-tick HBM
 *         allocation/copy overhead on single-epoch bursts.
 *   It has NOT been compiled with nvcc or executed on physical GPU hardware in this
 *   CPU-only sandbox.
 */

#include <stdint.h>

#ifdef __CUDACC__

#define GNO_V89_DIM 64u
#define GNO_V89_SEEN_FILTER_CAP 64u

struct DeviceAdaptiveDispatchSpec {
    uint32_t sum_in;
    uint32_t total_d;
    uint32_t max_gather_amp_milli;
};

__device__ __forceinline__ int gno_v89_should_use_fused_indexed(
    const DeviceAdaptiveDispatchSpec *spec
) {
    /* True iff gather amplification rho = sum_in / total_d <= max_gather_amp_milli / 1000 */
    return (spec->sum_in * 1000u <= spec->total_d * spec->max_gather_amp_milli) ? 1 : 0;
}

#endif
