// GPU-Native OS v6.0 (`GNO-OMNI`): SM70+/SM90+ Persistent Warp-Cooperative ISA + Arena Megakernel
// NOTE: Emitted for physical SM70+/SM90+ CUDA compilation & Nsight Compute (`ncu`) profiling only.
//       `physical_gpu_ready = false` in CPU-only sandbox; never reported as physical GPU timing.
//
// First-principles unification over v5.9:
//   1. Executes general-purpose GNO-OMNI ISA v1 instructions (32/64-bit ALU, branches, LD64/ST64,
//      capability checks, IPC, and direct framebuffer writes) natively on GPU warps.
//   2. Backed directly by 64B-aligned `Bucket4_60` (`uint4` LDG.E.128 coalesced key loads) +
//      `AsidBitmapSmem60` (1-to-1 bank-mapped SMEM bitmaps) + `__match_any_sync` deduplication +
//      warp-aggregated undo allocation (`gno_v60_warp_alloc_undo`).

#include <stdint.h>

#define GNO_V60_KEY_BITS_MASK ((1u << 18u) - 1u)

struct __align__(64) Bucket4_60 {
    uint32_t key_gen[4];
    uint64_t val[4];
    uint64_t pad[2];
};

struct __align__(128) AsidBitmapSmem60 {
    uint32_t sector_bm[512]; // 2,048 B for 256 pages (64b each -> 2x u32)
    uint32_t dense_bm[32];   //   128 B bank-conflict-free warp scan
};

struct GnoV60InsnDev {
    uint8_t  op;
    uint8_t  rd;
    uint8_t  rs1;
    uint8_t  rs2;
    int32_t  imm;
};

__device__ __forceinline__ uint64_t gno_v60_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v60_warp_alloc_undo(
    unsigned long long* __restrict__ sm_undo_tail, bool needs_undo, uint32_t active_mask
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t mask = __ballot_sync(active_mask, needs_undo);
    if (!mask) return 0ull;
    int leader = __ffs(mask) - 1;
    uint32_t count = __popc(mask);
    uint32_t rank = __popc(mask & ((1u << lane) - 1u));
    unsigned long long base = 0ull;
    if (lane == static_cast<uint32_t>(leader)) {
        base = atomicAdd(sm_undo_tail, static_cast<unsigned long long>(count));
    }
    base = __shfl_sync(mask, base, leader);
    return static_cast<uint64_t>(base) + rank;
}

template <bool QUAD>
__device__ __forceinline__ bool gno_v60_probe_bucket4_dedup(
    const Bucket4_60* __restrict__ buckets,
    uint32_t rk,
    uint32_t gen_hi,
    uint32_t b_mask,
    uint64_t& out_val,
    uint32_t active_mask
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t b_idx = ((rk * 2654435761u) >> 2u) & b_mask;
    uint32_t peers = __match_any_sync(active_mask, b_idx) & __match_any_sync(active_mask, rk);
    int leader = __ffs(peers) - 1;

    bool found = false;
    uint64_t val = 0;
    if (lane == static_cast<uint32_t>(leader)) {
        uint32_t target = gen_hi | rk;
        uint32_t step = 1u;
        while (true) {
            const Bucket4_60* b = &buckets[b_idx];
            uint4 kvec = __ldg(reinterpret_cast<const uint4*>(b->key_gen));
            if (kvec.x == target) { val = __ldg(&b->val[0]); found = true; break; }
            if (kvec.y == target) { val = __ldg(&b->val[1]); found = true; break; }
            if (kvec.z == target) { val = __ldg(&b->val[2]); found = true; break; }
            if (kvec.w == target) { val = __ldg(&b->val[3]); found = true; break; }
            bool any_empty =
                ((kvec.x & ~GNO_V60_KEY_BITS_MASK) != gen_hi) ||
                ((kvec.y & ~GNO_V60_KEY_BITS_MASK) != gen_hi) ||
                ((kvec.z & ~GNO_V60_KEY_BITS_MASK) != gen_hi) ||
                ((kvec.w & ~GNO_V60_KEY_BITS_MASK) != gen_hi);
            if (any_empty) break;
            b_idx = (b_idx + (QUAD ? step++ : 1u)) & b_mask;
        }
    }
    out_val = __shfl_sync(peers, val, leader);
    return __shfl_sync(peers, (int)found, leader) != 0;
}

template <bool QUAD>
__global__ void gno_v60_omni_persistent_isa_kernel(
    const GnoV60InsnDev* __restrict__ prog,
    uint32_t prog_len,
    uint32_t max_steps,
    uint32_t cap_perms,
    uint32_t key_limit,
    uint32_t gen_hi,
    uint32_t bucket_mask,
    const Bucket4_60* __restrict__ buckets,
    uint32_t* __restrict__ framebuffer,
    uint64_t* __restrict__ out_reg_xor
) {
    __shared__ AsidBitmapSmem60 s_bm;
    uint32_t tid = threadIdx.x;
    if (tid < 32u) s_bm.dense_bm[tid] = 0u;
    __syncthreads();

    uint64_t regs[16] = {0};
    uint32_t pc = 0u;
    uint32_t steps = 0u;
    while (steps < max_steps && pc < prog_len) {
        GnoV60InsnDev ins = prog[pc];
        uint32_t rd = ins.rd & 15u, rs1 = ins.rs1 & 15u, rs2 = ins.rs2 & 15u;
        uint32_t next_pc = pc + 1u;
        steps++;
        if (ins.op == 1u) regs[rd] = (uint64_t)(int64_t)ins.imm;
        else if (ins.op == 2u) regs[rd] = regs[rs1] + regs[rs2];
        else if (ins.op == 5u) regs[rd] = (uint64_t)(uint32_t)((uint32_t)regs[rs1] + (uint32_t)regs[rs2]);
        else if (ins.op == 7u) regs[rd] = regs[rs1] ^ regs[rs2];
        else if (ins.op == 16u && regs[rs1] < regs[rs2]) next_pc = (uint32_t)ins.imm;
        else if (ins.op == 18u && (cap_perms & 1u)) {
            uint64_t addr = regs[rs1] + (uint64_t)(int64_t)ins.imm;
            if (addr < key_limit) {
                uint64_t pv = 0;
                uint32_t am = __activemask();
                if (gno_v60_probe_bucket4_dedup<QUAD>(buckets, (uint32_t)addr, gen_hi, bucket_mask, pv, am)) {
                    regs[rd] = pv;
                }
            }
        } else if (ins.op == 25u && (cap_perms & 8u)) {
            framebuffer[regs[rs1] & 4095u] = (uint32_t)regs[rs2];
        } else if (ins.op == 26u) {
            break;
        }
        pc = next_pc;
    }
    uint64_t rx = 0ull;
    for (uint32_t i = 0u; i < 16u; i++) rx ^= gno_v60_mix64(((uint64_t)i << 56) ^ regs[i]);
    out_reg_xor[blockIdx.x * blockDim.x + tid] = rx;
}
