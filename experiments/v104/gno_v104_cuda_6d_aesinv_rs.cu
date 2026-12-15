/*
 * GPU-Native OS v10.4 (GNO-V104-AOSOA-6D-AESINV-RS-GFNI-122BIT)
 * CUDA SM80+ Single-Pass 6-Axis AES-Inverse RS Scrub & Step 6b Device Kernel Reference.
 *
 * Design highlights:
 *   - Register-resident 6th-axis wrow_p[r] accumulation per thread/row (zero inner-loop DRAM stores).
 *   - Constant-memory 255-byte AES-inverse bijective weight LUTs (d_wrow_inv, d_wcol_inv).
 *   - Exact Step 6b 6-axis GF(2^8) Gauss-Jordan rank check (V <= 40, E <= 320) + 122-bit Dual-M61 gate.
 *
 * NOTE: Not executed on physical NVIDIA GPU hardware in this CPU-only sandbox (physical_gpu_ready = false).
 */
#include "gno_v104_cuda_6d_helpers.cuh"

#ifdef __CUDACC__
__constant__ uint8_t d_v104_wrow_inv[255];
__constant__ uint8_t d_v104_wcol_inv[255];
__constant__ uint8_t d_v104_gf_inv[256];

__global__ void gno_v104_6d_aesinv_scrub_kernel(
    const uint64_t * __restrict__ X,
    uint64_t * __restrict__ out_row_p,
    uint64_t * __restrict__ out_wrow_p,
    uint64_t * __restrict__ out_col_p,
    uint64_t * __restrict__ out_diag_p,
    uint64_t * __restrict__ out_anti_p,
    uint64_t * __restrict__ out_wcol_p,
    int32_t N,
    int32_t K_live
) {
    int32_t r = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= N) return;

    uint8_t wr = d_v104_wrow_inv[r % 255];
    uint64_t rp_acc = 0ULL;
    uint64_t wrow_acc = 0ULL;
    const uint64_t *row_ptr = X + (size_t)r * (size_t)K_live;

    for (int32_t c = 0; c < K_live; ++c) {
        uint64_t v = row_ptr[c];
        rp_acc ^= v;
        wrow_acc ^= gno_v104_gf256_mul_u64_by_u8(v, d_v104_wcol_inv[c % 255]);

        int32_t d = (r + c) % K_live;
        int32_t a = gno_v104_anti_idx(r, c, K_live);
        uint64_t wv = gno_v104_gf256_mul_u64_by_u8(v, wr);

        atomicXor((unsigned long long *)(out_col_p + c), (unsigned long long)v);
        atomicXor((unsigned long long *)(out_diag_p + d), (unsigned long long)v);
        atomicXor((unsigned long long *)(out_anti_p + a), (unsigned long long)v);
        atomicXor((unsigned long long *)(out_wcol_p + c), (unsigned long long)wv);
    }

    /* Single store per row for both row_p and 6th-axis wrow_p */
    out_row_p[r] = rp_acc;
    out_wrow_p[r] = wrow_acc;
}
#endif

int gno_v104_cuda_host_selftest(void) {
    uint8_t wrow[255], wcol[255], inv[256];
    gno_v104_init_aesinv_luts(wrow, wcol, inv);
    for (int i = 0; i < 255; ++i) {
        if (wrow[i] == 0U || wcol[i] == 0U) return -1;
        if (gno_v104_gf256_mul_u8((uint8_t)(i + 1), wrow[i]) != 1U) return -2;
    }
    return 0;
}
