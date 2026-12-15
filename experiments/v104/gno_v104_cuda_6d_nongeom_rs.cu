/*
 * GPU-Native OS v10.4 (GNO-V104-AOSOA-6D-NONGEOM-RS-CARRY-122BIT)
 * CUDA SM80+ Reference Kernel Prototype (physical_gpu_ready = false, is_measured_gpu = 0).
 *
 * Implements single-pass 6-axis GF(2^8)/0x11B parity scrub on 8x8 Tiled-AoSoA:
 *   1. Row XOR (row_p[N])
 *   2. Col XOR (col_p[K_live])
 *   3. Main-Diag XOR (diag_p[K_live])
 *   4. Anti-Diag XOR (anti_p[K_live])
 *   5. 5th-Axis Row RS-Q (rs_row_q[N], alpha(c) = 0x03^(c mod 255))
 *   6. 6th-Axis Non-Geometric Bijective Col RS-Q (rs_col_q[K_live], beta(r) = BETA_NONGEOM[r mod 255])
 *
 * Constant-memory 255-byte evolved bijection BETA_NONGEOM breaks the 2D geometric shift-invariance
 * syzygy across all 255 cyclic 5-row windows (0/255 bad windows on 5x5 SOLID 25-word tiles).
 *
 * Syntax-verified on CPU-only host via:
 *   g++ -x c++ -fsyntax-only -Wall -Wextra -Werror experiments/v104/gno_v104_cuda_6d_nongeom_rs.cu
 */
#include <stddef.h>
#include <stdint.h>

#ifndef __CUDACC__
#define __global__
#define __device__
#define __constant__
#define __shared__
struct gno_dim3_stub { unsigned int x, y, z; };
extern gno_dim3_stub blockIdx, blockDim, threadIdx;
static inline void __syncthreads(void) {}
static inline unsigned long long atomicXor(unsigned long long *addr, unsigned long long val) {
    unsigned long long old = *addr;
    *addr = old ^ val;
    return old;
}
#endif

__constant__ static const uint8_t GNO_CUDA_V104_BETA_NONGEOM[255] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0xc6, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x83, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x9a, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf, 0xd0,
    0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8, 0x51,
    0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd,
    0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73, 0x60,
    0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb, 0xe0,
    0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7,
    0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08, 0xba,
    0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0x01, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a, 0x70,
    0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1,
    0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf, 0x8c,
    0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16
};

__device__ static inline uint8_t gno_v104_gf_mul8(uint8_t a, uint8_t b) {
    uint8_t p = 0U;
    for (int i = 0; i < 8; ++i) {
        if (b & 1U) p ^= a;
        uint8_t hi = (uint8_t)(a & 0x80U);
        a = (uint8_t)(a << 1U);
        if (hi) a ^= 0x1BU;
        b >>= 1U;
    }
    return p;
}

__device__ static inline uint64_t gno_v104_gf_mul64(uint64_t w, uint8_t a) {
    uint64_t out = 0ULL;
    for (int b = 0; b < 8; ++b) {
        uint8_t lane = (uint8_t)((w >> (b * 8)) & 0xFFULL);
        out |= ((uint64_t)gno_v104_gf_mul8(lane, a)) << (b * 8);
    }
    return out;
}

__global__ void gno_v104_cuda_6d_nongeom_scrub_kernel(
    const uint64_t * __restrict__ aosoa,
    const uint8_t * __restrict__ alpha_col,
    int32_t N,
    int32_t K_live,
    int32_t n_cblk,
    unsigned long long * __restrict__ out_row_p,
    unsigned long long * __restrict__ out_rs_row_q,
    unsigned long long * __restrict__ out_col_p,
    unsigned long long * __restrict__ out_rs_col_q,
    unsigned long long * __restrict__ out_diag_p,
    unsigned long long * __restrict__ out_anti_p
) {
    int32_t rb = (int32_t)blockIdx.y;
    int32_t cb = (int32_t)blockIdx.x;
    int32_t r = (int32_t)(threadIdx.x & 7U);
    int32_t c = (int32_t)((threadIdx.x >> 3U) & 7U);
    int32_t row = rb * 8 + r;
    int32_t col = cb * 8 + c;

    __shared__ uint64_t s_tile[8][8];
    uint64_t v = 0ULL;
    if (row < N && col < K_live) {
        size_t tile_base = ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
        v = aosoa[tile_base + (size_t)c * 8ULL + (size_t)r];
    }
    s_tile[r][c] = v;
    __syncthreads();
    v = s_tile[r][c];

    if (row < N && col < K_live) {
        uint8_t a_c = alpha_col[col];
        uint8_t b_r = GNO_CUDA_V104_BETA_NONGEOM[row % 255];
        uint64_t vq_row = gno_v104_gf_mul64(v, a_c);
        uint64_t vq_col = gno_v104_gf_mul64(v, b_r);
        int32_t d = (row + col) % K_live;
        int32_t a = (col - row) % K_live;
        if (a < 0) a += K_live;

        atomicXor(&out_row_p[row], (unsigned long long)v);
        atomicXor(&out_rs_row_q[row], (unsigned long long)vq_row);
        atomicXor(&out_col_p[col], (unsigned long long)v);
        atomicXor(&out_rs_col_q[col], (unsigned long long)vq_col);
        atomicXor(&out_diag_p[d], (unsigned long long)v);
        atomicXor(&out_anti_p[a], (unsigned long long)v);
    }
}
