/*
 * GPU-Native OS v8.1 (GNO-DAG-SCHED-OPT) — CUDA SM80+ Reference Backend
 * Register/Shared-Memory-Bounded Vertical Fusion for Exact mod-2^64 OS Task DAGs.
 *
 * NOTE: Reference CUDA kernel for physical GPU compilation (nvcc -ptx).
 * Not executed in CPU-only containers (physical_gpu_ready = false).
 */
#include <stdint.h>

struct GnoDagNodeGpu {
    int32_t op_type;
    int32_t in0;
    int32_t in1;
    int32_t level;
    int32_t fanout;
    int32_t is_sink;
    uint64_t a;
    uint64_t b;
    uint64_t c;
};

__device__ __forceinline__ uint64_t gno_apply_op_u64(
    const GnoDagNodeGpu &nd,
    uint64_t x0,
    uint64_t x1
) {
    if (nd.op_type == 0) return x0 * nd.a + nd.b;
    if (nd.op_type == 1) return (x0 ^ nd.a) * nd.b + nd.c;
    if (nd.op_type == 2) return x0 + x1 + nd.a;
    return (x0 & nd.c) * nd.a + nd.b;
}

extern "C" __global__ void gno_v81_fused_chain_kernel(
    const GnoDagNodeGpu *__restrict__ nodes,
    const int32_t *__restrict__ chain_nodes,
    int32_t chain_len,
    const uint64_t *__restrict__ src_buf,
    uint64_t *__restrict__ dst_buf,
    int32_t vec_len
) {
    int32_t idx = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= vec_len) return;

    uint64_t acc = src_buf[idx];
    #pragma unroll 4
    for (int32_t k = 0; k < chain_len; ++k) {
        GnoDagNodeGpu nd = nodes[chain_nodes[k]];
        acc = gno_apply_op_u64(nd, acc, 0ULL);
    }
    dst_buf[idx] = acc;
}
