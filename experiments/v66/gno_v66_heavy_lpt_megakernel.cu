// GPU-Native OS v6.6 (`GNO-HEAVY-LPT-66`): SM90 CUDA Megakernel Blueprint
//   Per-CTA Disjoint Shard Submission Rings + L1/Constant Heavy-Hitter LPT Routing (H=32)
//   + Warp/Block Associative XOR Output Digest + O(K_dirty) Incremental kv_hash Reduction
//
// HARDWARE HONESTY CONTRACT:
//   execution_domain   = cuda_source_blueprint_uncompiled_on_cpu_host
//   physical_gpu_ready = false  (until compiled & profiled with `nvcc`/`ncu` on physical SM90 silicon)
//
// SM90 Resource Budget (L1-Preserving Profile, aligned with v6.1):
//   - smem_ring[8][8][32] (8B)   = 16,384 B
//   - smem_warp_out_xor[8] (8B)  =     64 B
//   - smem_warp_kv_xor[8]  (8B)  =     64 B
//   - Total static SMEM / CTA    = 16,512 B (16.125 KiB)
//   - 4 CTAs/SM (1,024 threads, 32 warps = 50% occupancy) = 64.5 KiB SMEM,
//     leaving ~163.5 KiB L1/SM on H100 (228 KiB unified SMEM/L1).
//   - Constant memory footprint: 32 * 16 B + 4 B = 516 B (L1 constant cache resident).
//   - Hard register ceiling: <= 64 regs/thread (`__launch_bounds__(256, 4)`), 0 B local spills.
//
// Target `nvcc` / `ncu` Profiling Contract (SM90):
//   nvcc -arch=sm_90a -O3 -std=c++17 -maxrregcount=64 -Xptxas=-v,-warn-spills \
//     gno_v66_heavy_lpt_megakernel.cu -o gno_v66_bench
//   ncu --kernel-name gno_v66_heavy_lpt_megakernel \
//     --metrics launch__registers_per_thread,l1tex__t_sector_hit_rate.pct,\
//     lts__t_sector_hit_rate.pct,l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum,\
//     smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct ./gno_v66_bench

#include <stdint.h>

#define GNO_V66_KEY_EMPTY       0ULL
#define GNO_V66_KEY_TOMB        0xFFFFFFFFFFFFFFFFULL
#define GNO_V66_HEAVY_TABLE_CAP 32u

// Universal OS Micro-ISA KV opcodes (exact match to kernel_abi_v60.h / kernel_abi_v65.h)
#define GNO_V66_OP_PUT          0u
#define GNO_V66_OP_GET          1u
#define GNO_V66_OP_ADD          2u
#define GNO_V66_OP_CAS          3u
#define GNO_V66_OP_DEL          4u

// 32-byte packed Micro-ISA descriptor (binary-identical to GnoOp60 in kernel_abi_v60.h)
struct __align__(8) GnoOp66Dev {
    uint8_t  opcode;   // GNO_V66_OP_*
    uint8_t  asid;     // Source address space ID (0..63)
    uint16_t flags;    // Reserved / IPC dst_asid
    uint32_t tx_id;    // Monotonic TX identifier (0 if non-transactional)
    uint64_t key;      // Composite (asid << 48) | local_key_48
    uint64_t val;      // PUT val, ADD delta, or CAS new_val
    uint64_t aux;      // CAS expected_val
};
static_assert(sizeof(GnoOp66Dev) == 32, "GnoOp66Dev must be exactly 32 bytes");

// 64-byte L1-sector-aligned bucket (SoA layout matching GnoBucket64_65 in v65_kernel.c:
// all 4 keys occupy the first 32B L1 sector for single-sector probe checks).
struct __align__(64) Bucket64_66Dev {
    uint64_t keys[4];
    uint64_t vals[4];
};
static_assert(sizeof(Bucket64_66Dev) == 64, "Bucket64_66Dev must be exactly 64 bytes");

// 16-byte Heavy-Hitter LPT routing entry (H = 32 entries -> 512 B total)
struct __align__(16) HeavyLptEntry66Dev {
    uint64_t key;
    uint32_t target_shard;
    uint32_t pad;
};
static_assert(sizeof(HeavyLptEntry66Dev) == 16, "HeavyLptEntry66Dev must be exactly 16 bytes");

struct __align__(8) PrefetchSlot66 {
    uint32_t op_idx;
    uint32_t b_idx;
};

// Per-CTA / per-SM disjoint shard submission ring descriptor (zero runtime scatter)
struct ShardRing66Dev {
    Bucket64_66Dev*    buckets;        // Per-shard 64B-aligned hash table
    uint8_t*           dirty_mask_u8;  // 4-bit per-bucket dirty slot mask
    uint32_t*          dirty_list;     // Compacted list of dirty bucket indices
    uint32_t*          dirty_count;    // Atomic counter of unique dirty buckets (K_dirty)
    const GnoOp66Dev*  ops;            // Pre-routed disjoint submission ring
    const uint32_t*    orig_idx;       // Original trace indices for associative XOR digest
    uint32_t           op_cnt;         // Number of ops in this shard's ring
    uint32_t           n_buckets;      // Power-of-2 bucket count for this shard
    uint32_t           mask;           // n_buckets - 1
    uint32_t           use_quad;       // 0 = linear probing, 1 = quadratic probing
};

// Constant-memory Heavy-Hitter LPT routing table (H = 32 entries, L1 constant-cache resident)
__constant__ HeavyLptEntry66Dev c_gno66_heavy_lpt[GNO_V66_HEAVY_TABLE_CAP];
__constant__ uint32_t           c_gno66_heavy_count;

// -----------------------------------------------------------------------------
// Hash, Bitwise, and SM90 PTX Intrinsics (bit-exact with v65_kernel.c)
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint64_t gno66_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t gno66_rotl64(uint64_t x, uint32_t r) {
    return (x << r) | (x >> (64u - r));
}

__device__ __forceinline__ uint32_t gno66_lanemask_lt() {
    uint32_t m;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}

__device__ __forceinline__ void gno66_prefetch_bucket_l1(const Bucket64_66Dev* ptr) {
    asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
}

__device__ __forceinline__ uint8_t gno66_ld_relaxed_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ uint32_t gno66_probe_next(
    uint32_t b0,
    uint32_t step,
    uint32_t mask,
    uint32_t use_quad)
{
    if (!use_quad) {
        return (b0 + step) & mask;
    }
    return (b0 + ((step * (step + 1u)) >> 1)) & mask;
}

// -----------------------------------------------------------------------------
// Heavy-Hitter LPT Shard Routing (H = 32): Constant Memory & __ldg L1 Variants
// -----------------------------------------------------------------------------

// Producer-side / warp-level skew-free shard routing using __constant__ LPT table (H = 32).
// Fallback: (splitmix64(key) >> 56) & (n_shards - 1).
__device__ __forceinline__ uint32_t gno66_route_shard_const(
    uint64_t key,
    uint32_t n_shards)
{
    const uint32_t h_cnt = (c_gno66_heavy_count <= GNO_V66_HEAVY_TABLE_CAP)
                               ? c_gno66_heavy_count
                               : GNO_V66_HEAVY_TABLE_CAP;
    #pragma unroll 4
    for (uint32_t i = 0u; i < h_cnt; ++i) {
        if (c_gno66_heavy_lpt[i].key == key) {
            return c_gno66_heavy_lpt[i].target_shard & (n_shards - 1u);
        }
    }
    return static_cast<uint32_t>((gno66_splitmix64(key) >> 56) & static_cast<uint64_t>(n_shards - 1u));
}

// Dynamic read-only L1-resident (`__ldg`) Heavy-Hitter LPT routing (H = 32) for multi-stream
// graphs where constant memory cannot be overwritten concurrently.
// Fallback: (splitmix64(key) >> 56) & (n_shards - 1).
__device__ __forceinline__ uint32_t gno66_route_shard_ldg(
    uint64_t key,
    uint32_t n_shards,
    const HeavyLptEntry66Dev* __restrict__ heavy_table,
    uint32_t heavy_count)
{
    const uint32_t h_cnt = (heavy_count <= GNO_V66_HEAVY_TABLE_CAP)
                               ? heavy_count
                               : GNO_V66_HEAVY_TABLE_CAP;
    if (heavy_table != nullptr && h_cnt > 0u) {
        #pragma unroll 4
        for (uint32_t i = 0u; i < h_cnt; ++i) {
            uint64_t hk = __ldg(&heavy_table[i].key);
            if (hk == key) {
                return __ldg(&heavy_table[i].target_shard) & (n_shards - 1u);
            }
        }
    }
    return static_cast<uint32_t>((gno66_splitmix64(key) >> 56) & static_cast<uint64_t>(n_shards - 1u));
}

// -----------------------------------------------------------------------------
// Warp-Level Online Locality Estimator + Deferred 4-Bit Dirty Mask + Enqueue
// -----------------------------------------------------------------------------

__device__ __forceinline__ bool gno66_warp_estimate_cold(
    uint32_t active_mask,
    uint32_t b_idx,
    uint32_t table_bytes,
    uint8_t& cold_streak)
{
    uint32_t peers      = __match_any_sync(active_mask, b_idx);
    bool     is_leader  = (peers & gno66_lanemask_lt()) == 0u;
    uint32_t uniq_mask  = __ballot_sync(active_mask, is_leader);
    uint32_t uniq_cnt   = static_cast<uint32_t>(__popc(uniq_mask));
    uint32_t active_cnt = static_cast<uint32_t>(__popc(active_mask));

    uint32_t thresh_q5  = (table_bytes <= (4u << 20)) ? 28u : 24u;
    bool     tile_cold  = (uniq_cnt * 32u) >= (active_cnt * thresh_q5);

    if (tile_cold) {
        cold_streak = (cold_streak < 7u) ? static_cast<uint8_t>(cold_streak + 1u) : 7u;
    } else {
        cold_streak = (cold_streak > 0u) ? static_cast<uint8_t>(cold_streak - 1u) : 0u;
    }
    return (cold_streak >= 2u);
}

// Deferred 4-bit slot dirty-mask: 0 global atomics on repeated hot-slot overwrites.
// Returns true iff this bucket transitioned from 0 -> non-zero (needs dirty_list enqueue).
__device__ __forceinline__ bool gno66_mark_slot_dirty(
    uint32_t  b_idx,
    uint32_t  slot,
    uint8_t*  __restrict__ dirty_mask_u8,
    uint32_t* __restrict__ dirty_mask_u32)
{
    uint8_t bit = static_cast<uint8_t>(1u << (slot & 3u));
    if ((gno66_ld_relaxed_u8(&dirty_mask_u8[b_idx]) & bit) != 0u) {
        return false;
    }
    uint32_t word_idx = b_idx >> 2;
    uint32_t shift    = (b_idx & 3u) << 3;
    uint32_t old32    = atomicOr(&dirty_mask_u32[word_idx], static_cast<uint32_t>(bit) << shift);
    uint8_t  old_byte = static_cast<uint8_t>((old32 >> shift) & 0xFFu);
    return (old_byte == 0u);
}

// Warp-compacted O(K_dirty) dirty_list enqueue: 1 atomicAdd per warp.
__device__ __forceinline__ void gno66_warp_alloc_dirty(
    uint32_t  active_mask,
    bool      need_enqueue,
    uint32_t  b_idx,
    uint32_t* __restrict__ dirty_list,
    uint32_t* __restrict__ dirty_count)
{
    uint32_t ballot = __ballot_sync(active_mask, need_enqueue);
    if (ballot == 0u) return;

    uint32_t lane   = threadIdx.x & 31u;
    uint32_t leader = static_cast<uint32_t>(__ffs(ballot) - 1);
    uint32_t total  = static_cast<uint32_t>(__popc(ballot));

    uint32_t base = 0u;
    if (lane == leader) {
        base = atomicAdd(dirty_count, total);
    }
    base = __shfl_sync(active_mask, base, leader);

    if (need_enqueue) {
        uint32_t offset = static_cast<uint32_t>(__popc(ballot & gno66_lanemask_lt()));
        dirty_list[base + offset] = b_idx;
    }
}

// -----------------------------------------------------------------------------
// Associative/Commutative Warp & Block XOR Reduction -> Single atomicXor / CTA
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint64_t gno66_warp_reduce_xor(uint64_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint64_t gno66_block_reduce_xor_256(
    uint64_t val,
    uint64_t* __restrict__ smem_warp_xor)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;

    uint64_t w_xor = gno66_warp_reduce_xor(val);
    if (lane == 0u) {
        smem_warp_xor[warp_id] = w_xor;
    }
    __syncthreads();

    uint64_t cta_xor = 0ULL;
    if (warp_id == 0u) {
        cta_xor = (lane < 8u) ? smem_warp_xor[lane] : 0ULL;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            cta_xor ^= __shfl_xor_sync(0xFFFFFFFFu, cta_xor, offset);
        }
    }
    return cta_xor;
}

// -----------------------------------------------------------------------------
// 64B Bucket KV Operation Executor (exact status/rv semantics matching v65)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void gno66_exec_bucket_op(
    Bucket64_66Dev* __restrict__ buckets,
    uint32_t        n_buckets,
    uint32_t        mask,
    uint32_t        use_quad,
    uint32_t        b0,
    const GnoOp66Dev& op,
    bool            hot_slot0,
    uint32_t&       out_bucket,
    uint32_t&       out_slot,
    bool&           out_mutated,
    uint8_t&        out_st,
    uint64_t&       out_rv)
{
    const uint64_t key    = op.key;
    const uint8_t  opcode = op.opcode;

    out_bucket  = b0;
    out_slot    = 0u;
    out_mutated = false;
    out_st      = 0u;
    out_rv      = 0ULL;

    // Slot-0 speculative fast-path
    if (hot_slot0) {
        Bucket64_66Dev* bk0 = &buckets[b0];
        if (bk0->keys[0] == key) {
            out_bucket = b0;
            out_slot   = 0u;
            if (opcode == GNO_V66_OP_PUT) {
                bk0->vals[0] = op.val;
                out_mutated  = true;
                out_st       = 1u;
                out_rv       = 0ULL;
                return;
            }
            if (opcode == GNO_V66_OP_ADD) {
                uint64_t nv  = bk0->vals[0] + op.val;
                bk0->vals[0] = nv;
                out_mutated  = true;
                out_st       = 1u;
                out_rv       = nv;
                return;
            }
            if (opcode == GNO_V66_OP_GET) {
                out_st = 1u;
                out_rv = bk0->vals[0];
                return;
            }
            if (opcode == GNO_V66_OP_CAS) {
                uint64_t cur = bk0->vals[0];
                out_rv = cur;
                if (cur == op.aux) {
                    bk0->vals[0] = op.val;
                    out_mutated  = true;
                    out_st       = 1u;
                }
                return;
            }
            if (opcode == GNO_V66_OP_DEL) {
                bk0->keys[0] = GNO_V66_KEY_TOMB;
                bk0->vals[0] = 0ULL;
                out_mutated  = true;
                out_st       = 1u;
                out_rv       = 1ULL;
                return;
            }
        }
    }

    if (opcode == GNO_V66_OP_GET) {
        for (uint32_t step = 0u; step < n_buckets; ++step) {
            uint32_t b = (step == 0u) ? b0 : gno66_probe_next(b0, step, mask, use_quad);
            Bucket64_66Dev* bk = &buckets[b];
            bool saw_empty = false;
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint64_t k = bk->keys[s];
                if (k == key) {
                    out_bucket = b;
                    out_slot   = s;
                    out_st     = 1u;
                    out_rv     = bk->vals[s];
                    return;
                }
                if (k == GNO_V66_KEY_EMPTY) {
                    saw_empty = true;
                }
            }
            if (saw_empty) return;
        }
        return;
    }

    if (opcode == GNO_V66_OP_PUT || opcode == GNO_V66_OP_ADD) {
        bool     have_tomb = false;
        uint32_t tomb_b    = 0u;
        uint32_t tomb_s    = 0u;

        for (uint32_t step = 0u; step < n_buckets; ++step) {
            uint32_t b = (step == 0u) ? b0 : gno66_probe_next(b0, step, mask, use_quad);
            Bucket64_66Dev* bk = &buckets[b];
            uint32_t empty_s = 4u;

            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint64_t k = bk->keys[s];
                if (k == key) {
                    out_bucket  = b;
                    out_slot    = s;
                    out_mutated = true;
                    out_st      = 1u;
                    if (opcode == GNO_V66_OP_PUT) {
                        bk->vals[s] = op.val;
                        out_rv      = 0ULL;
                    } else {
                        uint64_t nv = bk->vals[s] + op.val;
                        bk->vals[s] = nv;
                        out_rv      = nv;
                    }
                    return;
                }
                if (!have_tomb && k == GNO_V66_KEY_TOMB) {
                    have_tomb = true;
                    tomb_b    = b;
                    tomb_s    = s;
                }
                if (empty_s == 4u && k == GNO_V66_KEY_EMPTY) {
                    empty_s = s;
                }
            }

            if (empty_s < 4u) {
                uint32_t ins_b = have_tomb ? tomb_b : b;
                uint32_t ins_s = have_tomb ? tomb_s : empty_s;
                buckets[ins_b].keys[ins_s] = key;
                buckets[ins_b].vals[ins_s] = op.val;
                out_bucket  = ins_b;
                out_slot    = ins_s;
                out_mutated = true;
                out_st      = 1u;
                out_rv      = (opcode == GNO_V66_OP_PUT) ? 0ULL : op.val;
                return;
            }
        }

        if (have_tomb) {
            buckets[tomb_b].keys[tomb_s] = key;
            buckets[tomb_b].vals[tomb_s] = op.val;
            out_bucket  = tomb_b;
            out_slot    = tomb_s;
            out_mutated = true;
            out_st      = 1u;
            out_rv      = (opcode == GNO_V66_OP_PUT) ? 0ULL : op.val;
        }
        return;
    }

    if (opcode == GNO_V66_OP_CAS) {
        for (uint32_t step = 0u; step < n_buckets; ++step) {
            uint32_t b = (step == 0u) ? b0 : gno66_probe_next(b0, step, mask, use_quad);
            Bucket64_66Dev* bk = &buckets[b];
            bool saw_empty = false;
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint64_t k = bk->keys[s];
                if (k == key) {
                    uint64_t cur = bk->vals[s];
                    out_bucket = b;
                    out_slot   = s;
                    out_rv     = cur;
                    if (cur == op.aux) {
                        bk->vals[s] = op.val;
                        out_mutated = true;
                        out_st      = 1u;
                    }
                    return;
                }
                if (k == GNO_V66_KEY_EMPTY) {
                    saw_empty = true;
                }
            }
            if (saw_empty) return;
        }
        return;
    }

    if (opcode == GNO_V66_OP_DEL) {
        for (uint32_t step = 0u; step < n_buckets; ++step) {
            uint32_t b = (step == 0u) ? b0 : gno66_probe_next(b0, step, mask, use_quad);
            Bucket64_66Dev* bk = &buckets[b];
            bool saw_empty = false;
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint64_t k = bk->keys[s];
                if (k == key) {
                    bk->keys[s] = GNO_V66_KEY_TOMB;
                    bk->vals[s] = 0ULL;
                    out_bucket  = b;
                    out_slot    = s;
                    out_mutated = true;
                    out_st      = 1u;
                    out_rv      = 1ULL;
                    return;
                }
                if (k == GNO_V66_KEY_EMPTY) {
                    saw_empty = true;
                }
            }
            if (saw_empty) return;
        }
        return;
    }
}

// -----------------------------------------------------------------------------
// Optional Producer-Side Heavy-Hitter LPT Direct Ring Enqueue Kernel
// -----------------------------------------------------------------------------
// Demonstrates warp-level skew-free shard routing directly into per-CTA disjoint
// submission rings using the L1-resident H=32 Heavy-Hitter LPT table, with
// fallback `(splitmix64(key) >> 56) & (n_shards - 1)`.

__global__ __launch_bounds__(256, 4)
void gno_v66_producer_route_lpt_kernel(
    const GnoOp66Dev*         __restrict__ raw_ops,
    uint32_t                               n_ops,
    uint32_t                               n_shards,
    const HeavyLptEntry66Dev* __restrict__ heavy_table,   // nullptr -> use __constant__ table
    uint32_t                               heavy_count,
    GnoOp66Dev*       const*  __restrict__ shard_ops,
    uint32_t*         const*  __restrict__ shard_orig_idx,
    uint32_t*                 __restrict__ shard_counts)
{
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t lane   = threadIdx.x & 31u;

    for (uint32_t idx = tid; idx < n_ops; idx += stride) {
        GnoOp66Dev op = raw_ops[idx];
        uint32_t s = (heavy_table != nullptr)
                         ? gno66_route_shard_ldg(op.key, n_shards, heavy_table, heavy_count)
                         : gno66_route_shard_const(op.key, n_shards);

        // Warp-aggregated enqueue per target shard to minimize global atomicAdd pressure
        uint32_t active  = __activemask();
        uint32_t peers   = __match_any_sync(active, s);
        uint32_t leader  = static_cast<uint32_t>(__ffs(peers) - 1);
        uint32_t peer_n  = static_cast<uint32_t>(__popc(peers));
        uint32_t base    = 0u;
        if (lane == leader) {
            base = atomicAdd(&shard_counts[s], peer_n);
        }
        base = __shfl_sync(peers, base, leader);
        uint32_t off = static_cast<uint32_t>(__popc(peers & gno66_lanemask_lt()));

        shard_ops[s][base + off]      = op;
        shard_orig_idx[s][base + off] = idx;
    }
}

// -----------------------------------------------------------------------------
// Main SM90 Megakernel: `gno_v66_heavy_lpt_megakernel`
//   - 1 CTA per disjoint shard (zero runtime scatter, zero inter-CTA contention)
//   - Warp-level online locality estimator + L1 prefetch ring (16.125 KiB SMEM)
//   - Intra-warp same-key conflict serialization via `__match_any_sync`
//   - Deferred 4-bit slot dirty-mask + warp-compacted `dirty_list`
//   - Associative/commutative warp `__shfl_xor_sync` + block XOR `out_xor` digest
//     -> single `atomicXor` per CTA
//   - `O(K_dirty)` incremental `kv_hash` reduction over per-shard `dirty_list`
//     -> single `atomicXor` per CTA
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 4)
void gno_v66_heavy_lpt_megakernel(
    const ShardRing66Dev* __restrict__ shards,
    uint32_t                           n_shards,
    uint64_t*             __restrict__ global_out_xor,
    uint64_t*             __restrict__ global_kv_hash,
    uint64_t*             __restrict__ shard_out_xor,
    uint64_t*             __restrict__ shard_kv_hash)
{
    __shared__ PrefetchSlot66 smem_ring[8][8][32];  // 16,384 B SMEM
    __shared__ uint64_t       smem_warp_out_xor[8]; //     64 B SMEM
    __shared__ uint64_t       smem_warp_kv_xor[8];  //     64 B SMEM

    const uint32_t shard_id = blockIdx.x;
    if (shard_id >= n_shards) return;

    const ShardRing66Dev sh = shards[shard_id];

    const uint32_t warp_id      = threadIdx.x >> 5;
    const uint32_t lane         = threadIdx.x & 31u;
    const uint32_t cta_warps    = blockDim.x >> 5;
    const uint32_t table_bytes  = sh.n_buckets * static_cast<uint32_t>(sizeof(Bucket64_66Dev));
    uint32_t*      dirty_mask32 = reinterpret_cast<uint32_t*>(sh.dirty_mask_u8);

    uint64_t thread_out_xor = 0ULL;
    uint8_t  cold_streak    = 0u;
    uint32_t tile_base      = warp_id * 32u;
    const uint32_t tile_stride = cta_warps * 32u;

    // Phase 1: Execute disjoint per-CTA shard submission ring (zero runtime scatter)
    while (tile_base < sh.op_cnt) {
        uint32_t op_idx = tile_base + lane;
        bool     valid  = (op_idx < sh.op_cnt);
        uint32_t active = __ballot_sync(0xFFFFFFFFu, valid);
        if (!valid) break;

        uint64_t key   = sh.ops[op_idx].key;
        uint32_t b0    = static_cast<uint32_t>(gno66_splitmix64(key)) & sh.mask;
        bool     is_cold = gno66_warp_estimate_cold(active, b0, table_bytes, cold_streak);

        if (!is_cold) {
            GnoOp66Dev op = sh.ops[op_idx];
            uint32_t orig = sh.orig_idx[op_idx];

            // Serialize intra-warp same-key peers in ascending lane order for deterministic
            // hot-key updates within the shard.
            uint32_t key_peers = __match_any_sync(active, op.key);
            uint32_t out_b     = b0;
            uint32_t out_s     = 0u;
            bool     mutated   = false;
            uint8_t  st        = 0u;
            uint64_t rv        = 0ULL;

            uint32_t pending = key_peers;
            while (pending != 0u) {
                uint32_t turn = static_cast<uint32_t>(__ffs(pending) - 1);
                if (lane == turn) {
                    gno66_exec_bucket_op(
                        sh.buckets, sh.n_buckets, sh.mask, sh.use_quad,
                        b0, op, true, out_b, out_s, mutated, st, rv);
                }
                pending &= (pending - 1u);
            }

            thread_out_xor ^= gno66_splitmix64((static_cast<uint64_t>(orig) << 8) | static_cast<uint64_t>(st))
                            ^ gno66_rotl64(rv, 13u);

            bool enq = mutated ? gno66_mark_slot_dirty(out_b, out_s, sh.dirty_mask_u8, dirty_mask32) : false;
            gno66_warp_alloc_dirty(active, enq, out_b, sh.dirty_list, sh.dirty_count);
            tile_base += tile_stride;
        } else {
            // Cold-table K=8 software prefetch pipeline into L1
            #pragma unroll 1
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t pf_op = tile_base + k * tile_stride + lane;
                uint32_t pf_b  = (pf_op < sh.op_cnt)
                                     ? (static_cast<uint32_t>(gno66_splitmix64(sh.ops[pf_op].key)) & sh.mask)
                                     : 0u;
                smem_ring[warp_id][k][lane] = {pf_op, pf_b};
                if (pf_op < sh.op_cnt) {
                    gno66_prefetch_bucket_l1(&sh.buckets[pf_b]);
                }
            }
            #pragma unroll 1
            for (uint32_t k = 0u; k < 8u; ++k) {
                PrefetchSlot66 ps = smem_ring[warp_id][k][lane];
                bool     v_k   = (ps.op_idx < sh.op_cnt);
                uint32_t act_k = __ballot_sync(0xFFFFFFFFu, v_k);
                if (!v_k) continue;

                GnoOp66Dev op = sh.ops[ps.op_idx];
                uint32_t orig = sh.orig_idx[ps.op_idx];
                uint32_t key_peers = __match_any_sync(act_k, op.key);

                uint32_t out_b   = ps.b_idx;
                uint32_t out_s   = 0u;
                bool     mutated = false;
                uint8_t  st      = 0u;
                uint64_t rv      = 0ULL;

                uint32_t pending = key_peers;
                while (pending != 0u) {
                    uint32_t turn = static_cast<uint32_t>(__ffs(pending) - 1);
                    if (lane == turn) {
                        gno66_exec_bucket_op(
                            sh.buckets, sh.n_buckets, sh.mask, sh.use_quad,
                            ps.b_idx, op, false, out_b, out_s, mutated, st, rv);
                    }
                    pending &= (pending - 1u);
                }

                thread_out_xor ^= gno66_splitmix64((static_cast<uint64_t>(orig) << 8) | static_cast<uint64_t>(st))
                                ^ gno66_rotl64(rv, 13u);

                bool enq = mutated ? gno66_mark_slot_dirty(out_b, out_s, sh.dirty_mask_u8, dirty_mask32) : false;
                gno66_warp_alloc_dirty(act_k, enq, out_b, sh.dirty_list, sh.dirty_count);
            }
            tile_base += 8u * tile_stride;
        }
    }

    // Phase 2: Associative/commutative warp + block XOR reduction for `out_xor`
    //          -> single `atomicXor` per CTA
    uint64_t cta_out_xor = gno66_block_reduce_xor_256(thread_out_xor, smem_warp_out_xor);
    if (threadIdx.x == 0u) {
        if (shard_out_xor != nullptr) {
            shard_out_xor[shard_id] = cta_out_xor;
        }
        if (global_out_xor != nullptr) {
            atomicXor(
                reinterpret_cast<unsigned long long*>(global_out_xor),
                static_cast<unsigned long long>(cta_out_xor));
        }
    }

    // Phase 3: O(K_dirty) incremental `kv_hash` reduction over per-shard `dirty_list`
    //          (gno66_block_reduce_xor_256 already executed __syncthreads(), ensuring
    //           all dirty_list enqueues and bucket writes in this CTA are visible).
    uint32_t k_dirty = *sh.dirty_count;
    if (k_dirty > sh.n_buckets) {
        k_dirty = sh.n_buckets;
    }

    uint64_t thread_kv_xor = 0ULL;
    for (uint32_t i = threadIdx.x; i < k_dirty; i += blockDim.x) {
        uint32_t b_idx = sh.dirty_list[i];
        const Bucket64_66Dev* bk = &sh.buckets[b_idx];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint64_t k = bk->keys[s];
            if (k != GNO_V66_KEY_EMPTY && k != GNO_V66_KEY_TOMB) {
                thread_kv_xor ^= gno66_splitmix64(k ^ gno66_rotl64(bk->vals[s], 17u));
            }
        }
    }

    uint64_t cta_kv_xor = gno66_block_reduce_xor_256(thread_kv_xor, smem_warp_kv_xor);
    if (threadIdx.x == 0u) {
        if (shard_kv_hash != nullptr) {
            shard_kv_hash[shard_id] = cta_kv_xor;
        }
        if (global_kv_hash != nullptr) {
            atomicXor(
                reinterpret_cast<unsigned long long*>(global_kv_hash),
                static_cast<unsigned long long>(cta_kv_xor));
        }
    }
}

// -----------------------------------------------------------------------------
// Single-Thread Digest Finalizer (exact match to v65_kernel.c final_xor_hash)
// -----------------------------------------------------------------------------

__global__ void gno_v66_finalize_digest_kernel(
    const uint64_t* __restrict__ global_kv_hash,
    const uint64_t* __restrict__ global_out_xor,
    uint64_t*       __restrict__ out_final_xor_hash)
{
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint64_t kh = *global_kv_hash;
        uint64_t ox = *global_out_xor;
        *out_final_xor_hash = gno66_splitmix64(kh ^ gno66_rotl64(ox, 29u));
    }
}
