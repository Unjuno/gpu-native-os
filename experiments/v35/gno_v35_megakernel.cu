/* GPU-Native OS v3.0 — SM70+ CUDA Kernel (GNO-GFX + GNO-TTY + GNO-VFS Sparse WAL)
 *
 * Compile on a physical NVIDIA GPU (Volta/Turing/Ampere/Hopper/Blackwell):
 *   nvcc -O3 -arch=sm_70 -c experiments/v30/gno_v30_kernel.cu -o gno_v30_kernel.o
 *
 * Architecture:
 *  - d_font8x8[1024] & d_palette[16] reside in __constant__ memory (broadcast cache).
 *  - gno_gfx_rasterize_full_cuda:  Grid(80, 25) x Block(8, 8) = 128,000 threads (1 thread/pixel).
 *  - gno_gfx_rasterize_dirty_cuda: Warp-cooperative dirty-cell bitmask compaction using
 *    __ballot_sync + __ffsll so unchanged terminal cells consume zero framebuffer bandwidth.
 *  - gno_vfs_sparse_wal_commit_cuda: Parallel dirty-inode & dirty-block WAL commit.
 *  - gno_persistent_cli_megakernel: Persistent GPU command-ring dispatcher uniting CLI, VFS & GFX.
 */
#include "kernel_abi_v34.h"
#include <cuda_runtime.h>

__constant__ uint8_t  d_font8x8[128 * 8] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24, 24, 24, 24, 24, 0, 24, 0, 108, 108, 36, 0, 0, 0, 0, 0, 36, 126, 36, 36, 126, 36, 0, 0, 24, 62, 96, 60, 6, 124, 24, 0, 98, 100, 8, 16, 38, 70, 0, 0, 56, 68, 56, 74, 68, 58, 0, 0, 24, 24, 48, 0, 0, 0, 0, 0, 12, 24, 48, 48, 48, 24, 12, 0, 48, 24, 12, 12, 12, 24, 48, 0, 0, 102, 60, 255, 60, 102, 0, 0, 0, 24, 24, 126, 24, 24, 0, 0, 0, 0, 0, 0, 0, 24, 24, 48, 0, 0, 0, 126, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24, 24, 0, 2, 4, 8, 16, 32, 64, 0, 0, 60, 102, 110, 118, 102, 102, 60, 0, 24, 56, 24, 24, 24, 24, 126, 0, 60, 102, 6, 28, 48, 96, 126, 0, 60, 102, 6, 28, 6, 102, 60, 0, 12, 28, 60, 108, 126, 12, 12, 0, 126, 96, 124, 6, 6, 102, 60, 0, 60, 96, 124, 102, 102, 102, 60, 0, 126, 6, 12, 24, 48, 48, 48, 0, 60, 102, 102, 60, 102, 102, 60, 0, 60, 102, 102, 62, 6, 12, 56, 0, 0, 24, 24, 0, 24, 24, 0, 0, 0, 24, 24, 0, 24, 24, 48, 0, 12, 24, 48, 96, 48, 24, 12, 0, 0, 0, 126, 0, 126, 0, 0, 0, 48, 24, 12, 6, 12, 24, 48, 0, 60, 102, 6, 28, 24, 0, 24, 0, 60, 102, 110, 106, 110, 96, 60, 0, 24, 60, 102, 102, 126, 102, 102, 0, 124, 102, 102, 124, 102, 102, 124, 0, 60, 102, 96, 96, 96, 102, 60, 0, 120, 108, 102, 102, 102, 108, 120, 0, 126, 96, 96, 120, 96, 96, 126, 0, 126, 96, 96, 120, 96, 96, 96, 0, 60, 102, 96, 110, 102, 102, 62, 0, 102, 102, 102, 126, 102, 102, 102, 0, 60, 24, 24, 24, 24, 24, 60, 0, 30, 12, 12, 12, 108, 108, 56, 0, 102, 108, 120, 112, 120, 108, 102, 0, 96, 96, 96, 96, 96, 96, 126, 0, 99, 119, 127, 107, 99, 99, 99, 0, 102, 118, 126, 126, 110, 102, 102, 0, 60, 102, 102, 102, 102, 102, 60, 0, 124, 102, 102, 124, 96, 96, 96, 0, 60, 102, 102, 102, 106, 108, 54, 0, 124, 102, 102, 124, 108, 102, 102, 0, 60, 102, 96, 60, 6, 102, 60, 0, 126, 24, 24, 24, 24, 24, 24, 0, 102, 102, 102, 102, 102, 102, 60, 0, 102, 102, 102, 102, 102, 60, 24, 0, 99, 99, 99, 107, 127, 119, 99, 0, 102, 102, 60, 24, 60, 102, 102, 0, 102, 102, 102, 60, 24, 24, 24, 0, 126, 6, 12, 24, 48, 96, 126, 0, 60, 48, 48, 48, 48, 48, 60, 0, 64, 32, 16, 8, 4, 2, 0, 0, 60, 12, 12, 12, 12, 12, 60, 0, 24, 60, 102, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 126, 0, 48, 24, 12, 0, 0, 0, 0, 0, 0, 0, 60, 6, 62, 102, 62, 0, 96, 96, 124, 102, 102, 102, 124, 0, 0, 0, 60, 96, 96, 96, 60, 0, 6, 6, 62, 102, 102, 102, 62, 0, 0, 0, 60, 102, 126, 96, 60, 0, 28, 48, 124, 48, 48, 48, 48, 0, 0, 0, 62, 102, 102, 62, 6, 60, 96, 96, 124, 102, 102, 102, 102, 0, 24, 0, 56, 24, 24, 24, 60, 0, 12, 0, 28, 12, 12, 12, 108, 56, 96, 96, 102, 108, 120, 108, 102, 0, 56, 24, 24, 24, 24, 24, 60, 0, 0, 0, 102, 127, 107, 99, 99, 0, 0, 0, 124, 102, 102, 102, 102, 0, 0, 0, 60, 102, 102, 102, 60, 0, 0, 0, 124, 102, 102, 124, 96, 96, 0, 0, 62, 102, 102, 62, 6, 6, 0, 0, 124, 102, 96, 96, 96, 0, 0, 0, 62, 96, 60, 6, 124, 0, 48, 48, 124, 48, 48, 48, 28, 0, 0, 0, 102, 102, 102, 102, 62, 0, 0, 0, 102, 102, 102, 60, 24, 0, 0, 0, 99, 99, 107, 127, 54, 0, 0, 0, 102, 60, 24, 60, 102, 0, 0, 0, 102, 102, 102, 62, 6, 60, 0, 0, 126, 12, 24, 48, 126, 0, 14, 24, 24, 112, 24, 24, 14, 0, 24, 24, 24, 24, 24, 24, 24, 0, 112, 24, 24, 14, 24, 24, 112, 0, 0, 50, 76, 0, 0, 0, 0, 0, 126, 66, 66, 66, 66, 66, 126, 0 };
__constant__ uint32_t d_palette[16]      = { 0xFF17110Du, 0xFF4951F8u, 0xFF50B93Fu, 0xFF2299D2u, 0xFFFFA658u, 0xFFFF8CBCu, 0xFFCFC539u, 0xFFF3EDE6u, 0xFF584F48u, 0xFF727BFFu, 0xFF64D356u, 0xFF41B3E3u, 0xFFFFC079u, 0xFFFFA8D2u, 0xFFDDD456u, 0xFFFFFFFFu };

/* 1. Pixel-Parallel Full-Frame Glyph Rasterizer (1 thread per pixel, 128,000 threads) */
extern "C" __global__ void gno_gfx_rasterize_full_cuda(
    const GnoTtyState* __restrict__ tty,
    uint32_t*          __restrict__ fb)
{
    const uint32_t cx = blockIdx.x;   /* 0..79 */
    const uint32_t cy = blockIdx.y;   /* 0..24 */
    const uint32_t gx = threadIdx.x;  /* 0..7  */
    const uint32_t gy = threadIdx.y;  /* 0..7  */
    if (cx >= GNO_TTY_COLS || cy >= GNO_TTY_ROWS) return;

    const GnoTtyCell cell = tty->cells[cy * GNO_TTY_COLS + cx];
    const uint8_t bits    = d_font8x8[((cell.ch & 0x7Fu) << 3) + gy];
    const uint32_t fg     = d_palette[cell.fg & 0x0Fu];
    const uint32_t bg     = d_palette[cell.bg & 0x0Fu];
    const uint32_t px     = ((bits >> (7u - gx)) & 1u) ? fg : bg;

    fb[(cy * 8u + gy) * GNO_FB_W + (cx * 8u + gx)] = px;
}

/* 2. Warp-Cooperative Dirty-Cell Bitmask Rasterizer (32 blocks x 64 threads) */
extern "C" __global__ void gno_gfx_rasterize_dirty_cuda(
    GnoTtyState* __restrict__ tty,
    uint32_t*    __restrict__ fb)
{
    const uint32_t word_idx = blockIdx.x;  /* 0..31 (one 64-cell bitmask word per CTA) */
    const uint32_t tid      = threadIdx.x; /* 0..63 (one pixel of an 8x8 glyph) */
    if (word_idx >= GNO_TTY_MASK_W) return;

    uint64_t mask = tty->dirty_cells[word_idx];
    const uint32_t lane = tid & 31u;
    const uint32_t gx   = tid & 7u;
    const uint32_t gy   = tid >> 3;

    /* Warp-uniform check: exit immediately if this 64-cell chunk is clean */
    if (__ballot_sync(0xFFFFFFFFu, mask != 0ULL) == 0u) return;

    while (mask) {
        int bit = __ffsll((long long)mask) - 1;
        mask &= mask - 1ULL;
        uint32_t cell_idx = (word_idx << 6) + (uint32_t)bit;
        if (cell_idx >= GNO_TTY_CELLS) continue;

        uint32_t cy = cell_idx / GNO_TTY_COLS;
        uint32_t cx = cell_idx - cy * GNO_TTY_COLS;
        const GnoTtyCell cell = tty->cells[cell_idx];
        const uint8_t bits    = d_font8x8[((cell.ch & 0x7Fu) << 3) + gy];
        const uint32_t px     = ((bits >> (7u - gx)) & 1u)
                              ? d_palette[cell.fg & 0x0Fu]
                              : d_palette[cell.bg & 0x0Fu];
        fb[(cy * 8u + gy) * GNO_FB_W + (cx * 8u + gx)] = px;
    }
    if (tid == 0) tty->dirty_cells[word_idx] = 0ULL;
    (void)lane;
}

/* 3. Parallel Sparse Dirty-Block VFS WAL Commit (blockIdx.x = dirty block ID) */
extern "C" __global__ void gno_vfs_sparse_wal_commit_cuda(
    GnoVfsState*       __restrict__ vfs,
    GnoVfsWalSnapshot* __restrict__ wal)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < GNO_INODE_MASK_W) wal->inode_alloc_mask[tid] = vfs->inode_alloc_mask[tid];
    if (tid < GNO_BLOCK_MASK_W) wal->block_alloc_mask[tid] = vfs->block_alloc_mask[tid];
    if (tid < GNO_MAX_INODES) {
        if ((vfs->dirty_inodes[tid >> 6] >> (tid & 63u)) & 1ULL) {
            wal->inodes[tid] = vfs->inodes[tid];
        }
    }
    /* 1 thread copies 4 bytes (uint32_t) of each dirty 256-byte VFS block */
    const uint32_t blk = blockIdx.x;
    if (blk < GNO_MAX_BLOCKS && threadIdx.x < (GNO_BLOCK_SIZE / 4u)) {
        if ((vfs->dirty_blocks[blk >> 6] >> (blk & 63u)) & 1ULL) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(vfs->blocks[blk]);
            uint32_t*       dst = reinterpret_cast<uint32_t*>(wal->blocks[blk]);
            dst[threadIdx.x] = src[threadIdx.x];
        }
    }
}

/* 4. Persistent CLI Command Ring Megakernel Stub (Device-Resident Event Loop) */
typedef struct {
    volatile uint32_t head;
    volatile uint32_t tail;
    volatile uint32_t shutdown;
    uint32_t          cmd_opcode[64];
} GnoCliCommandRing;

extern "C" __global__ void gno_persistent_cli_megakernel(
    GnoCliCommandRing* ring,
    GnoVfsState*       vfs,
    GnoTtyState*       tty,
    uint32_t*          fb)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        while (!ring->shutdown) {
            uint32_t h = ring->head;
            if (h != ring->tail) {
                uint32_t op = ring->cmd_opcode[h & 63u];
                if (op == 1u) vfs->epoch++;
                __threadfence_system();
                ring->head = h + 1u;
            }
        }
    }
    (void)tty;
    (void)fb;
}

/* 5. Warp-Coalesced Parallel GNOB Bytecode Executor (1 GPU thread per task, zero host involvement) */
extern "C" __global__ void gno_exec_gnob_cuda(
    const GnoInst* __restrict__ insts,
    uint32_t       n_insts,
    uint32_t       n_tasks,
    uint32_t*      __restrict__ out_r0)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tasks) return;

    uint32_t regs[8] = {tid, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    #pragma unroll 4
    for (uint32_t pc = 0; pc < n_insts; pc++) {
        const GnoInst ins = insts[pc];
        if (ins.op == GNO_OP_HALT) break;
        switch (ins.op) {
            case GNO_OP_MOVI: regs[ins.rd] = ins.imm; break;
            case GNO_OP_TID:  regs[ins.rd] = tid; break;
            case GNO_OP_ADD:  regs[ins.rd] = regs[ins.ra] + regs[ins.rb]; break;
            case GNO_OP_SUB:  regs[ins.rd] = regs[ins.ra] - regs[ins.rb]; break;
            case GNO_OP_MUL:  regs[ins.rd] = regs[ins.ra] * regs[ins.rb]; break;
            case GNO_OP_XOR:  regs[ins.rd] = regs[ins.ra] ^ regs[ins.rb]; break;
            case GNO_OP_SHL:  regs[ins.rd] = regs[ins.ra] << (ins.imm & 31u); break;
            case GNO_OP_SHR:  regs[ins.rd] = regs[ins.ra] >> (ins.imm & 31u); break;
            default: break;
        }
    }
    out_r0[tid] = regs[0];
}

/* 6. Warp-Divergence-Free Predicated GNO-C (`GNB2`) Executor (16 regs, zero branch divergence) */
extern "C" __global__ void gno_exec_gnb2_predicated_cuda(
    const GnoInst* __restrict__ insts,
    uint32_t       n_insts,
    uint32_t       n_tasks,
    uint32_t*      __restrict__ out_r0)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tasks) return;

    uint32_t regs[GNO_V32_REGS] = {tid};
    for (uint32_t pc = 0; pc < n_insts; pc++) {
        const GnoInst ins = insts[pc];
        if (ins.op == GNO_OP_HALT) break;
        switch (ins.op) {
            case GNO_OP_MOVI:  regs[ins.rd] = ins.imm; break;
            case GNO_OP_TID:   regs[ins.rd] = tid; break;
            case GNO_OP_ADD:   regs[ins.rd] = regs[ins.ra] + regs[ins.rb]; break;
            case GNO_OP_SUB:   regs[ins.rd] = regs[ins.ra] - regs[ins.rb]; break;
            case GNO_OP_MUL:   regs[ins.rd] = regs[ins.ra] * regs[ins.rb]; break;
            case GNO_OP_XOR:   regs[ins.rd] = regs[ins.ra] ^ regs[ins.rb]; break;
            case GNO_OP_SHL:   regs[ins.rd] = regs[ins.ra] << (ins.imm & 31u); break;
            case GNO_OP_SHR:   regs[ins.rd] = regs[ins.ra] >> (ins.imm & 31u); break;
            case GNO_OP_AND:   regs[ins.rd] = regs[ins.ra] & regs[ins.rb]; break;
            case GNO_OP_OR:    regs[ins.rd] = regs[ins.ra] | regs[ins.rb]; break;
            case GNO_OP_CMPLT: regs[ins.rd] = (regs[ins.ra] < regs[ins.rb]) ? 1u : 0u; break;
            case GNO_OP_CMPEQ: regs[ins.rd] = (regs[ins.ra] == regs[ins.rb]) ? 1u : 0u; break;
            case GNO_OP_SEL:   regs[ins.rd] = regs[ins.imm & 15u] ? regs[ins.ra] : regs[ins.rb]; break;
            default: break;
        }
    }
    out_r0[tid] = regs[0];
}

/* 7. Device Helper: Execute GNB2 Stage in Registers (zero global pipe traffic) */
__device__ __forceinline__ uint32_t _gno_eval_stage_dev(
    const GnoInst* __restrict__ insts,
    uint32_t       n_insts,
    uint32_t       tid,
    uint32_t       in_val)
{
    uint32_t regs[GNO_V32_REGS] = {in_val};
    for (uint32_t pc = 0; pc < n_insts; pc++) {
        const GnoInst ins = insts[pc];
        if (ins.op == GNO_OP_HALT) break;
        switch (ins.op) {
            case GNO_OP_MOVI:  regs[ins.rd] = ins.imm; break;
            case GNO_OP_TID:   regs[ins.rd] = tid; break;
            case GNO_OP_IN0:   regs[ins.rd] = in_val; break;
            case GNO_OP_ADD:   regs[ins.rd] = regs[ins.ra] + regs[ins.rb]; break;
            case GNO_OP_SUB:   regs[ins.rd] = regs[ins.ra] - regs[ins.rb]; break;
            case GNO_OP_MUL:   regs[ins.rd] = regs[ins.ra] * regs[ins.rb]; break;
            case GNO_OP_XOR:   regs[ins.rd] = regs[ins.ra] ^ regs[ins.rb]; break;
            case GNO_OP_SHL:   regs[ins.rd] = regs[ins.ra] << (ins.imm & 31u); break;
            case GNO_OP_SHR:   regs[ins.rd] = regs[ins.ra] >> (ins.imm & 31u); break;
            case GNO_OP_AND:   regs[ins.rd] = regs[ins.ra] & regs[ins.rb]; break;
            case GNO_OP_OR:    regs[ins.rd] = regs[ins.ra] | regs[ins.rb]; break;
            case GNO_OP_CMPLT: regs[ins.rd] = (regs[ins.ra] < regs[ins.rb]) ? 1u : 0u; break;
            case GNO_OP_CMPEQ: regs[ins.rd] = (regs[ins.ra] == regs[ins.rb]) ? 1u : 0u; break;
            case GNO_OP_SEL:   regs[ins.rd] = regs[ins.imm & 15u] ? regs[ins.ra] : regs[ins.rb]; break;
            default: break;
        }
    }
    return regs[0];
}

/* 8. Register-Fused Multi-Process IPC Pipe Megakernel (Stage A | Stage B, 0B HBM pipe traffic) */
extern "C" __global__ void gno_ipc_fused_dag_cuda(
    const GnoInst* __restrict__ insts_a, uint32_t na,
    const GnoInst* __restrict__ insts_b, uint32_t nb,
    uint32_t       n_tasks,
    uint32_t*      __restrict__ out_r0)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tasks) return;
    const uint32_t pipe_word = _gno_eval_stage_dev(insts_a, na, tid, tid);
    out_r0[tid] = _gno_eval_stage_dev(insts_b, nb, tid, pipe_word);
}

/* 9. Zero-Materialization N-Stage Register-Fused DAG + Warp-Shuffle Collective Reduction
 *    - Executes arbitrary N stages in registers per thread (0 B intermediate HBM traffic).
 *    - Reduces SUM / XOR / MIN / MAX / COUNT_NZ across each 32-lane warp via __shfl_down_sync
 *      before 1 atomic per warp (0 B output array materialization!).
 */
extern "C" __global__ void gno_dag_nstage_reduce_cuda(
    const GnoStageDesc* __restrict__ stages,
    uint32_t            n_stages,
    uint32_t            n_tasks,
    uint32_t*           __restrict__ out_stats) /* [0]=sum, [1]=xor, [2]=min, [3]=max, [4]=count_nz */
{
    const uint32_t tid  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const unsigned mask = __activemask();

    uint32_t v = 0u;
    uint32_t active = (tid < n_tasks) ? 1u : 0u;
    if (active) {
        v = tid;
        for (uint32_t s = 0; s < n_stages; s++) {
            v = _gno_eval_stage_dev(stages[s].insts, stages[s].n_insts, tid, v);
        }
    }

    uint32_t w_sum = active ? v : 0u;
    uint32_t w_xor = active ? v : 0u;
    uint32_t w_min = active ? v : 0xFFFFFFFFu;
    uint32_t w_max = active ? v : 0u;
    uint32_t w_cnz = (active && v != 0u) ? 1u : 0u;

    for (int offset = 16; offset > 0; offset >>= 1) {
        w_sum += __shfl_down_sync(mask, w_sum, offset);
        w_xor ^= __shfl_down_sync(mask, w_xor, offset);
        uint32_t o_min = __shfl_down_sync(mask, w_min, offset);
        if (o_min < w_min) w_min = o_min;
        uint32_t o_max = __shfl_down_sync(mask, w_max, offset);
        if (o_max > w_max) w_max = o_max;
        w_cnz += __shfl_down_sync(mask, w_cnz, offset);
    }
    if (lane == 0u && active) {
        atomicAdd(&out_stats[0], w_sum);
        atomicXor(&out_stats[1], w_xor);
        atomicMin(&out_stats[2], w_min);
        atomicMax(&out_stats[3], w_max);
        atomicAdd(&out_stats[4], w_cnz);
    }
}

/* 10. Warp-Cooperative Active-Block Compaction for GPUDirect Storage (`GNO-FSIMG`) */
extern "C" __global__ void gno_vfs_compact_image_cuda(
    const GnoVfsState* __restrict__ vfs,
    uint16_t*          __restrict__ out_blk_ids,
    uint8_t*           __restrict__ out_blk_data,
    uint32_t*          __restrict__ out_count)
{
    const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= GNO_MAX_BLOCKS) return;
    const int active = (int)((vfs->block_alloc_mask[blk >> 6] >> (blk & 63u)) & 1ULL);
    const unsigned ballot = __ballot_sync(__activemask(), active);
    if (ballot == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_cnt = __popc(ballot);
    uint32_t warp_base = 0u;
    if (lane == 0u) warp_base = atomicAdd(out_count, warp_cnt);
    warp_base = __shfl_sync(__activemask(), warp_base, 0);

    if (active) {
        const uint32_t slot = warp_base + __popc(ballot & ((1u << lane) - 1u));
        out_blk_ids[slot] = (uint16_t)blk;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(vfs->blocks[blk]);
        uint32_t*       dst = reinterpret_cast<uint32_t*>(out_blk_data + (size_t)slot * GNO_BLOCK_SIZE);
        for (uint32_t i = 0; i < GNO_BLOCK_SIZE / 4u; i++) dst[i] = src[i];
    }
}
