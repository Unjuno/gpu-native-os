// =============================================================================
// gno_v61_uni_megakernel.cu
// GPU-Native OS v6.1 (`GNO-UNI`): SM70+ / SM90+ Persistent Warp-Cooperative
// Universal Bytecode OS Megakernel (GNO-ISA v2 + Unified Capability Arena Fabric)
//
// NOTE: physical_gpu_ready = false
//       This file is an architectural & kernel target for physical SM70+/SM90+
//       CUDA silicon. It has NOT been compiled or profiled on physical GPU hardware.
//       Nsight Compute (`ncu`) profiling contract:
//         - sm__warps_active.avg.pct_of_peak_sustained_active >= 62.5% (SM90)
//         - l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests == 2.0 (64B KeyBlock16)
//         - lts__t_sectors_op_atom.sum reduced up to 32x via warp-aggregated cursor alloc
// =============================================================================

#include <cuda_runtime.h>
#include <cstdint>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#error "GNO-UNI v6.1 megakernel requires SM70+ (Volta or newer) for __match_any_sync."
#endif

namespace gno::v61 {

static constexpr bool physical_gpu_ready = false;

static constexpr uint32_t kBucketWays   = 16U;
static constexpr uint32_t kNumRegs      = 16U;
static constexpr uint32_t kFbPixels     = 4096U;
static constexpr uint32_t kTensorLen    = 4096U;
static constexpr uint32_t kMaxCaps      = 256U;
static constexpr uint32_t kInvalidSlot  = 0xFFFFFFFFU;

static constexpr uint8_t kOpNop         = 0x00U;
static constexpr uint8_t kOpMovi        = 0x01U;
static constexpr uint8_t kOpAdd         = 0x02U;
static constexpr uint8_t kOpSub         = 0x03U;
static constexpr uint8_t kOpMul         = 0x04U;
static constexpr uint8_t kOpXor         = 0x05U;
static constexpr uint8_t kOpShl         = 0x06U;
static constexpr uint8_t kOpShr         = 0x07U;
static constexpr uint8_t kOpMix64       = 0x08U;
static constexpr uint8_t kOpKvPut       = 0x20U;
static constexpr uint8_t kOpKvGet       = 0x21U;
static constexpr uint8_t kOpCapRevoke   = 0x32U;
static constexpr uint8_t kOpFbPlot      = 0x40U;
static constexpr uint8_t kOpTensorMac   = 0x50U;
static constexpr uint8_t kOpHalt        = 0xFFU;

struct __align__(64) KeyBlock16_61 {
    uint32_t keys[16];
};
static_assert(sizeof(KeyBlock16_61) == 64 && alignof(KeyBlock16_61) == 64,
              "KeyBlock16_61 must fit in one 64B L2 sector pair");

struct __align__(128) ValBlock16_61 {
    uint64_t vals[16];
};
static_assert(sizeof(ValBlock16_61) == 128 && alignof(ValBlock16_61) == 128,
              "ValBlock16_61 must be 128B aligned");

struct __align__(16) CapEntry61Dev {
    uint32_t cap_id;
    uint32_t perms;
    uint32_t gen_tag;
    uint32_t revoked;
};

__device__ __host__ __forceinline__ uint64_t gno_v61_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Warp-aggregated lock-free slot allocator (1 global atomicAdd per warp)
__device__ __forceinline__ uint32_t gno_v61_warp_alloc(
    uint32_t* __restrict__ cursor, bool need_alloc, uint32_t capacity
) noexcept {
    const uint32_t active = __activemask();
    const uint32_t req    = __ballot_sync(active, need_alloc);
    if (req == 0U) return kInvalidSlot;
    const uint32_t lane   = threadIdx.x & 31U;
    const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(req)) - 1);
    const uint32_t total  = static_cast<uint32_t>(__popc(req));
    const uint32_t prefix = static_cast<uint32_t>(__popc(req & ((1U << lane) - 1U)));
    uint32_t base = 0U;
    if (lane == leader) base = atomicAdd(cursor, total);
    base = __shfl_sync(active, base, static_cast<int>(leader));
    if (!need_alloc) return kInvalidSlot;
    const uint32_t idx = base + prefix;
    return (idx < capacity) ? idx : kInvalidSlot;
}

// Deduplicated 16-way KeyBlock16 lookup via __match_any_sync + 4x uint4 LDG.E.128
template <bool QUAD>
__device__ __forceinline__ bool gno_v61_probe_kv16_dedup(
    const KeyBlock16_61* __restrict__ kblocks,
    const ValBlock16_61* __restrict__ vblocks,
    uint32_t b_mask,
    uint32_t key,
    bool valid_q,
    uint64_t* __restrict__ out_val
) noexcept {
    const uint32_t entry_mask = __activemask();
    const uint32_t lane       = threadIdx.x & 31U;
    bool found = false;
    uint64_t hit_val = 0ULL;
    uint32_t b_idx = ((key * 2654435761U) >> 4U) & b_mask;

    for (uint32_t p = 0U; p < 16U; ++p) {
        const uint32_t pending = __ballot_sync(entry_mask, valid_q && !found);
        if (pending == 0U) break;
        if (valid_q && !found) {
            const uint32_t step  = QUAD ? ((p * (p + 1U)) >> 1U) : p;
            const uint32_t cur_b = (b_idx + step) & b_mask;
            const uint64_t tag   = (static_cast<uint64_t>(cur_b) << 32) | static_cast<uint64_t>(key);
            const uint32_t peers = __match_any_sync(pending, tag);
            const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(peers)) - 1);

            int matched = -1;
            if (lane == leader) {
                const uint4* kb_vec = reinterpret_cast<const uint4*>(&kblocks[cur_b]);
                const uint4 v0 = __ldg(&kb_vec[0]);
                const uint4 v1 = __ldg(&kb_vec[1]);
                const uint4 v2 = __ldg(&kb_vec[2]);
                const uint4 v3 = __ldg(&kb_vec[3]);
                uint32_t hm = 0U;
                hm |= (v0.x == key) ? (1U << 0)  : 0U; hm |= (v0.y == key) ? (1U << 1)  : 0U;
                hm |= (v0.z == key) ? (1U << 2)  : 0U; hm |= (v0.w == key) ? (1U << 3)  : 0U;
                hm |= (v1.x == key) ? (1U << 4)  : 0U; hm |= (v1.y == key) ? (1U << 5)  : 0U;
                hm |= (v1.z == key) ? (1U << 6)  : 0U; hm |= (v1.w == key) ? (1U << 7)  : 0U;
                hm |= (v2.x == key) ? (1U << 8)  : 0U; hm |= (v2.y == key) ? (1U << 9)  : 0U;
                hm |= (v2.z == key) ? (1U << 10) : 0U; hm |= (v2.w == key) ? (1U << 11) : 0U;
                hm |= (v3.x == key) ? (1U << 12) : 0U; hm |= (v3.y == key) ? (1U << 13) : 0U;
                hm |= (v3.z == key) ? (1U << 14) : 0U; hm |= (v3.w == key) ? (1U << 15) : 0U;
                if (hm != 0U) matched = __ffs(static_cast<int>(hm)) - 1;
            }
            matched = __shfl_sync(peers, matched, static_cast<int>(leader));
            if (matched >= 0) {
                uint64_t lv = (lane == leader) ? __ldg(&vblocks[cur_b].vals[matched]) : 0ULL;
                hit_val = __shfl_sync(peers, lv, static_cast<int>(leader));
                found = true;
            }
        }
    }
    if (found && out_val) *out_val = hit_val;
    return found;
}

// Persistent Universal Actor Megakernel: executes GNO-ISA v2 bytecode streams per warp/actor
template <bool QUAD>
__global__ void gno_v61_uni_actor_megakernel(
    const uint64_t* __restrict__ prog_insns,
    uint32_t n_insns,
    const KeyBlock16_61* __restrict__ kblocks,
    const ValBlock16_61* __restrict__ vblocks,
    CapEntry61Dev* __restrict__ caps,
    uint32_t* __restrict__ fb_pixels,
    const uint64_t* __restrict__ tensor_a,
    const uint64_t* __restrict__ tensor_b,
    uint32_t b_mask,
    uint64_t* __restrict__ out_actor_hashes
) {
    __shared__ CapEntry61Dev s_caps[kMaxCaps];
    for (uint32_t i = threadIdx.x; i < kMaxCaps; i += blockDim.x) {
        s_caps[i] = caps[i];
    }
    __syncthreads();

    uint64_t regs[kNumRegs];
    #pragma unroll
    for (uint32_t r = 0U; r < kNumRegs; ++r) regs[r] = 0ULL;

    uint64_t state_xor = 0ULL;
    for (uint32_t pc = 0U; pc < n_insns; ++pc) {
        const uint64_t insn = __ldg(&prog_insns[pc]);
        const uint8_t  op   = static_cast<uint8_t>(insn >> 56);
        const uint8_t  rd   = static_cast<uint8_t>((insn >> 52) & 0xFU);
        const uint8_t  rs1  = static_cast<uint8_t>((insn >> 48) & 0xFU);
        const uint8_t  rs2  = static_cast<uint8_t>((insn >> 44) & 0xFU);
        const uint16_t cid  = static_cast<uint16_t>((insn >> 32) & 0xFFFU);
        const uint32_t imm  = static_cast<uint32_t>(insn & 0xFFFFFFFFU);

        if (op == kOpHalt) break;
        if (op == kOpMovi) regs[rd] = static_cast<uint64_t>(imm);
        else if (op == kOpAdd) regs[rd] = regs[rs1] + regs[rs2];
        else if (op == kOpSub) regs[rd] = regs[rs1] - regs[rs2];
        else if (op == kOpMul) regs[rd] = regs[rs1] * regs[rs2];
        else if (op == kOpXor) regs[rd] = regs[rs1] ^ regs[rs2];
        else if (op == kOpShl) regs[rd] = regs[rs1] << (imm & 63U);
        else if (op == kOpShr) regs[rd] = regs[rs1] >> (imm & 63U);
        else if (op == kOpMix64) regs[rd] = gno_v61_splitmix64(regs[rs1] ^ static_cast<uint64_t>(imm));
        else if (op == kOpKvGet) {
            const bool ok = (cid < kMaxCaps) && (s_caps[cid].revoked == 0U) && ((s_caps[cid].perms & 1U) != 0U);
            const uint32_t k = static_cast<uint32_t>(regs[rs1] & 0x7FFFFFFFU) | 1U;
            uint64_t v = gno_v61_splitmix64(static_cast<uint64_t>(k));
            uint64_t pv = 0ULL;
            if (gno_v61_probe_kv16_dedup<QUAD>(kblocks, vblocks, b_mask, k, ok, &pv)) {
                v = pv;
            }
            regs[rd] = ok ? v : 0ULL;
            if (ok) state_xor ^= gno_v61_splitmix64((static_cast<uint64_t>(k) << 32) ^ v);
        } else if (op == kOpFbPlot) {
            if (cid < kMaxCaps && s_caps[cid].revoked == 0U && ((s_caps[cid].perms & 8U) != 0U)) {
                fb_pixels[static_cast<uint32_t>(regs[rs1]) & (kFbPixels - 1U)] = static_cast<uint32_t>(regs[rs2]);
            }
        } else if (op == kOpTensorMac) {
            if (cid < kMaxCaps && s_caps[cid].revoked == 0U && ((s_caps[cid].perms & 16U) != 0U)) {
                const uint32_t base_i = static_cast<uint32_t>(regs[rs1]) & (kTensorLen - 1U);
                const uint32_t len = (imm == 0U) ? 1U : imm;
                uint64_t acc = regs[rd];
                const uint64_t bias = regs[rs2];
                for (uint32_t j = 0U; j < len; ++j) {
                    const uint32_t idx = (base_i + j) & (kTensorLen - 1U);
                    acc += __ldg(&tensor_a[idx]) * __ldg(&tensor_b[idx]) + bias;
                }
                regs[rd] = acc;
                state_xor ^= gno_v61_splitmix64(acc ^ static_cast<uint64_t>(base_i));
            }
        } else if (op == kOpCapRevoke) {
            if (cid < kMaxCaps && threadIdx.x == 0U) {
                s_caps[cid].revoked = 1U;
                caps[cid].revoked = 1U;
            }
            __syncthreads();
        }
    }

    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    out_actor_hashes[gid] = state_xor;
}

template __global__ void gno_v61_uni_actor_megakernel<false>(
    const uint64_t* __restrict__, uint32_t, const KeyBlock16_61* __restrict__,
    const ValBlock16_61* __restrict__, CapEntry61Dev* __restrict__, uint32_t* __restrict__,
    const uint64_t* __restrict__, const uint64_t* __restrict__, uint32_t, uint64_t* __restrict__);
template __global__ void gno_v61_uni_actor_megakernel<true>(
    const uint64_t* __restrict__, uint32_t, const KeyBlock16_61* __restrict__,
    const ValBlock16_61* __restrict__, CapEntry61Dev* __restrict__, uint32_t* __restrict__,
    const uint64_t* __restrict__, const uint64_t* __restrict__, uint32_t, uint64_t* __restrict__);

} // namespace gno::v61
