"""GPU-Native OS v6.0 Runtime (`GNO-KV16`): Decoupled SIMD8/16 Key-Value Arena, 1-Bit Epoch Bitmap, Zero-Alloc Ckpt Slab & SM70+/SM90+ CUDA Megakernel."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

try:
    from experiments.v59.runtime import GnoV59NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass


class _GnoV60ConfigC(ctypes.Structure):
    _fields_ = [
        ("rho_thresh_pct", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("skew_mult", ctypes.c_uint32),
        ("pre_promote_rec", ctypes.c_uint32),
        ("headroom_pct", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("ipc_ring_bits", ctypes.c_uint32),
        ("filter_gran", ctypes.c_uint32),
        ("load_factor_pct", ctypes.c_uint32),
        ("probe_step_mode", ctypes.c_uint32),
        ("bucket_ways", ctypes.c_uint32),
    ]


class _GnoV60BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("regime", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("ipc_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("read_xor_64", ctypes.c_uint64),
        ("ipc_xor_64", ctypes.c_uint64),
        ("recovered_xor_64", ctypes.c_uint64),
        ("retained_bytes", ctypes.c_uint64),
        ("written_bytes", ctypes.c_uint64),
        ("ipc_payload_copied_bytes", ctypes.c_uint64),
        ("pages_promoted_exec", ctypes.c_uint64),
        ("pages_promoted_rec", ctypes.c_uint64),
        ("exec_p0_alloc_calls", ctypes.c_uint64),
        ("exec_p1_alloc_calls", ctypes.c_uint64),
        ("ckpt_alloc_calls", ctypes.c_uint64),
        ("recovery_alloc_calls", ctypes.c_uint64),
        ("rec_pass0_skips", ctypes.c_uint64),
        ("filter_ipc_chunks_skipped", ctypes.c_uint64),
        ("filter_rec_probes_skipped", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("sparse_resets", ctypes.c_uint64),
        ("gen_wraps", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
        ("adaptive_quad_selected", ctypes.c_uint64),
        ("ipc_msgs_committed", ctypes.c_uint64),
        ("ipc_msgs_aborted", ctypes.c_uint64),
        ("cap_fault_cnt", ctypes.c_uint64),
        ("compactions", ctypes.c_uint64),
        ("fault_cnt", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("aborted_writes", ctypes.c_uint64),
        ("exec_rehashes", ctypes.c_uint64),
        ("recovery_rehashes", ctypes.c_uint64),
    ]


_LIB60_CACHE = None
_BUILD60_DIR = None


def _shutdown_v60_pool() -> None:
    if _LIB60_CACHE is not None:
        try:
            _LIB60_CACHE.gno_v60_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v60_pool)


def _load_v60_lib() -> ctypes.CDLL:
    global _LIB60_CACHE, _BUILD60_DIR
    if _LIB60_CACHE is not None:
        return _LIB60_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src_path = os.path.join(hdr_dir, "v60_kernel.c")
    h_src_path = os.path.join(hdr_dir, "kernel_abi_v60.h")
    h = hashlib.sha256()
    with open(c_src_path, "rb") as f:
        h.update(f.read())
    with open(h_src_path, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD60_DIR is None:
        _BUILD60_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD60_DIR.name, f"libgno_v60_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src_path, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v60_run_kv16_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoV60ConfigC), ctypes.POINTER(_GnoV60BenchResultC),
    ]
    lib.gno_v60_run_kv16_bench.restype = ctypes.c_int
    lib.gno_v60_pool_shutdown.argtypes = []
    lib.gno_v60_pool_shutdown.restype = None
    _LIB60_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_kv16_python_oracle

_MODE60_MAP = {
    "posix_pipe_criu": 0,
    "v60_kv16_simd": 1,
}


class GnoV60NativeKernel(_BaseKernel):
    """v6.0 Kernel exposing Decoupled SIMD8/16 Key-Value Arena + 1-Bit Epoch Bitmap + Zero-Alloc Ckpt Slab."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v60_lib = _load_v60_lib()

    def run_kv16_bench(
        self,
        mode: str = "v60_kv16_simd",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE60_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoV60ConfigC(
            rho_thresh_pct=int(c.get("rho_thresh_pct", 150)),
            promote_thresh=int(c.get("promote_thresh", 16)),
            skew_mult=int(c.get("skew_mult", 12)),
            pre_promote_rec=int(c.get("pre_promote_rec", 1)),
            headroom_pct=int(c.get("headroom_pct", 120)),
            hash_fn=int(c.get("hash_fn", 0)),
            ipc_ring_bits=int(c.get("ipc_ring_bits", 8)),
            filter_gran=int(c.get("filter_gran", 2)),
            load_factor_pct=int(c.get("load_factor_pct", 85)),
            probe_step_mode=int(c.get("probe_step_mode", 2)),
            bucket_ways=int(c.get("bucket_ways", 16)),
        )
        out = _GnoV60BenchResultC()
        self._v60_lib.gno_v60_run_kv16_bench(
            mode_id, int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        return {
            "mode": mode,
            "workers_used": int(out.workers_used),
            "n_ops": int(out.n_ops),
            "regime": int(out.regime),
            "elapsed_us": float(out.elapsed_us),
            "exec_us": float(out.exec_us),
            "ipc_us": float(out.ipc_us),
            "ckpt_us": float(out.ckpt_us),
            "recover_us": float(out.recover_us),
            "m_ops_per_sec": float(out.m_ops_per_sec),
            "read_xor_64": int(out.read_xor_64),
            "ipc_xor_64": int(out.ipc_xor_64),
            "recovered_xor_64": int(out.recovered_xor_64),
            "retained_bytes": int(out.retained_bytes),
            "written_bytes": int(out.written_bytes),
            "ipc_payload_copied_bytes": int(out.ipc_payload_copied_bytes),
            "pages_promoted_exec": int(out.pages_promoted_exec),
            "pages_promoted_rec": int(out.pages_promoted_rec),
            "exec_p0_alloc_calls": int(out.exec_p0_alloc_calls),
            "exec_p1_alloc_calls": int(out.exec_p1_alloc_calls),
            "ckpt_alloc_calls": int(out.ckpt_alloc_calls),
            "recovery_alloc_calls": int(out.recovery_alloc_calls),
            "rec_pass0_skips": int(out.rec_pass0_skips),
            "filter_ipc_chunks_skipped": int(out.filter_ipc_chunks_skipped),
            "filter_rec_probes_skipped": int(out.filter_rec_probes_skipped),
            "slot_direct_undos": int(out.slot_direct_undos),
            "sparse_resets": int(out.sparse_resets),
            "gen_wraps": int(out.gen_wraps),
            "bucket_overflows": int(out.bucket_overflows),
            "adaptive_quad_selected": int(out.adaptive_quad_selected),
            "ipc_msgs_committed": int(out.ipc_msgs_committed),
            "ipc_msgs_aborted": int(out.ipc_msgs_aborted),
            "cap_fault_cnt": int(out.cap_fault_cnt),
            "compactions": int(out.compactions),
            "fault_cnt": int(out.fault_cnt),
            "committed_writes": int(out.committed_writes),
            "aborted_writes": int(out.aborted_writes),
            "exec_rehashes": int(out.exec_rehashes),
            "recovery_rehashes": int(out.recovery_rehashes),
        }


_V60_CUDA_SOURCE = r'''// =============================================================================
// gno_v60_kv16_megakernel.cu
// GPU-Native OS v6.0 (GNO-KV16) SM70+ / SM90+ CUDA C++17 Megakernel
//
// NOTE: physical_gpu_ready = false
//       This file is a static architecture & kernel implementation target.
//       It has NOT been compiled or benchmarked on physical SM70+/SM90+ silicon.
// =============================================================================

#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#error "GNO-KV16 megakernel requires SM70+ (Volta or newer) for __match_any_sync."
#endif

namespace gno::v60 {

static constexpr bool physical_gpu_ready = false;

static constexpr uint32_t kFullWarpMask   = 0xFFFFFFFFU;
static constexpr uint32_t kSlotsPerBucket = 16U;
static constexpr uint32_t kNumBuckets     = 2048U;
static constexpr uint32_t kBucketMask     = kNumBuckets - 1U;
static constexpr uint32_t kEpochBmWords   = 1024U; // 4 KiB = 32,768 slots (2048 * 16)
static constexpr uint32_t kSectorBmWords  = 2048U; // 8 KiB = 65,536 IPC slots
static constexpr uint32_t kDenseBmWords   = 32U;   // 128 B = 1-to-1 SMEM bank map
static constexpr uint32_t kEmptyKeyGen    = 0U;
static constexpr uint32_t kInvalidSlot    = 0xFFFFFFFFU;
static constexpr uint32_t kCkptFlagQuad   = 1U << 0;

struct __align__(64) KeyBlock16_60 {
    uint32_t key_gen[16];
};
static_assert(sizeof(KeyBlock16_60) == 64 && alignof(KeyBlock16_60) == 64,
              "KeyBlock16_60 must be 64B aligned and sized");

struct __align__(128) ValBlock16_60 {
    uint64_t val[16];
};
static_assert(sizeof(ValBlock16_60) == 128 && alignof(ValBlock16_60) == 128,
              "ValBlock16_60 must be 128B aligned and sized");

struct __align__(128) AsidBitmapSmem60 {
    uint32_t sector_bm[2048];
    uint32_t dense_bm[32];
};
static_assert(sizeof(AsidBitmapSmem60) == 8320 && alignof(AsidBitmapSmem60) == 128,
              "AsidBitmapSmem60 must be 128B aligned");

struct __align__(128) EpochBitmap60 {
    uint32_t epoch_bm[1024];
};
static_assert(sizeof(EpochBitmap60) == 4096 && alignof(EpochBitmap60) == 128,
              "EpochBitmap60 must be 4 KiB and 128B aligned");

struct __align__(16) IpcReqDesc60 {
    uint64_t key;
    uint32_t asid;
    uint32_t flags;
};

struct __align__(16) UndoIpcRecord60 {
    uint64_t val;
    uint32_t msg_idx;
    uint32_t bucket_slot;
};

struct __align__(32) CkptRecord60 {
    uint64_t val;
    uint32_t key_gen;
    uint32_t bucket_slot;
    uint32_t epoch_id;
    uint32_t flags;
    uint64_t reserved;
};

__device__ __host__ __forceinline__ uint64_t gno_v60_mix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t gno_v60_warp_alloc_undo(
    uint32_t* __restrict__ global_cursor,
    bool need_alloc,
    uint32_t capacity) noexcept
{
    const uint32_t active_mask = __activemask();
    const uint32_t req_mask    = __ballot_sync(active_mask, need_alloc);
    if (req_mask == 0U) return kInvalidSlot;

    const uint32_t lane   = threadIdx.x & 31U;
    const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(req_mask)) - 1);
    const uint32_t total  = static_cast<uint32_t>(__popc(req_mask));
    const uint32_t prefix = static_cast<uint32_t>(__popc(req_mask & ((1U << lane) - 1U)));

    uint32_t base = 0U;
    if (lane == leader) {
        base = atomicAdd(global_cursor, total);
    }
    base = __shfl_sync(active_mask, base, static_cast<int>(leader));
    if (!need_alloc) return kInvalidSlot;
    const uint32_t idx = base + prefix;
    return (idx < capacity) ? idx : kInvalidSlot;
}

template <bool QUAD>
__device__ __forceinline__ bool gno_v60_probe_kv16_dedup(
    const KeyBlock16_60* __restrict__ key_blocks,
    const ValBlock16_60* __restrict__ val_blocks,
    uint32_t bucket_mask,
    uint32_t b_idx,
    uint32_t rk,
    bool valid_query,
    uint32_t max_probes,
    uint64_t* __restrict__ out_val,
    uint32_t* __restrict__ out_bucket,
    uint32_t* __restrict__ out_slot) noexcept
{
    const uint32_t entry_mask = __activemask();
    const uint32_t lane_id    = threadIdx.x & 31U;
    const bool active_q = valid_query && (rk != kEmptyKeyGen);
    bool found          = false;
    uint64_t hit_val    = 0ULL;
    uint32_t hit_bucket = 0U;
    uint32_t hit_slot_u = kInvalidSlot;

    for (uint32_t p = 0U; p < max_probes; ++p) {
        const uint32_t pending_mask = __ballot_sync(entry_mask, active_q && !found);
        if (pending_mask == 0U) break;
        if (active_q && !found) {
            const uint32_t step  = QUAD ? ((p * (p + 1U)) >> 1U) : p;
            const uint32_t cur_b = (b_idx + step) & bucket_mask;
            const uint64_t tag   = (static_cast<uint64_t>(cur_b) << 32) | static_cast<uint64_t>(rk);
            const uint32_t peer_mask = __match_any_sync(pending_mask, tag);
            const uint32_t leader    = static_cast<uint32_t>(__ffs(static_cast<int>(peer_mask)) - 1);

            int matched_slot = -1;
            if (lane_id == leader) {
                const uint4* __restrict__ kb_vec = reinterpret_cast<const uint4*>(&key_blocks[cur_b]);
                const uint4 v0 = __ldg(&kb_vec[0]);
                const uint4 v1 = __ldg(&kb_vec[1]);
                const uint4 v2 = __ldg(&kb_vec[2]);
                const uint4 v3 = __ldg(&kb_vec[3]);

                uint32_t hmask = 0U;
                hmask |= (v0.x == rk) ? (1U << 0)  : 0U;
                hmask |= (v0.y == rk) ? (1U << 1)  : 0U;
                hmask |= (v0.z == rk) ? (1U << 2)  : 0U;
                hmask |= (v0.w == rk) ? (1U << 3)  : 0U;
                hmask |= (v1.x == rk) ? (1U << 4)  : 0U;
                hmask |= (v1.y == rk) ? (1U << 5)  : 0U;
                hmask |= (v1.z == rk) ? (1U << 6)  : 0U;
                hmask |= (v1.w == rk) ? (1U << 7)  : 0U;
                hmask |= (v2.x == rk) ? (1U << 8)  : 0U;
                hmask |= (v2.y == rk) ? (1U << 9)  : 0U;
                hmask |= (v2.z == rk) ? (1U << 10) : 0U;
                hmask |= (v2.w == rk) ? (1U << 11) : 0U;
                hmask |= (v3.x == rk) ? (1U << 12) : 0U;
                hmask |= (v3.y == rk) ? (1U << 13) : 0U;
                hmask |= (v3.z == rk) ? (1U << 14) : 0U;
                hmask |= (v3.w == rk) ? (1U << 15) : 0U;
                if (hmask != 0U) matched_slot = __ffs(static_cast<int>(hmask)) - 1;
            }
            matched_slot = __shfl_sync(peer_mask, matched_slot, static_cast<int>(leader));
            if (matched_slot >= 0) {
                uint64_t v_loaded = 0ULL;
                if (lane_id == leader) {
                    v_loaded = __ldg(&val_blocks[cur_b].val[matched_slot]);
                }
                hit_val    = __shfl_sync(peer_mask, v_loaded, static_cast<int>(leader));
                hit_bucket = cur_b;
                hit_slot_u = static_cast<uint32_t>(matched_slot);
                found      = true;
            }
        }
    }
    if (found) {
        if (out_val != nullptr) *out_val = hit_val;
        if (out_bucket != nullptr) *out_bucket = hit_bucket;
        if (out_slot != nullptr) *out_slot = hit_slot_u;
    }
    return found;
}

template <bool QUAD>
__global__ void gno_v60_kv16_warp_ipc_kernel(
    const AsidBitmapSmem60* __restrict__ asid_bms,
    const IpcReqDesc60* __restrict__ ipc_reqs,
    const KeyBlock16_60* __restrict__ key_blocks,
    const ValBlock16_60* __restrict__ val_blocks,
    UndoIpcRecord60* __restrict__ undo_ring,
    uint32_t* __restrict__ undo_cursor,
    uint32_t undo_capacity,
    uint32_t bucket_mask,
    uint32_t max_probes)
{
    __shared__ AsidBitmapSmem60 smem_bm;
    const uint32_t tid       = threadIdx.x;
    const uint32_t bdim      = blockDim.x;
    const uint32_t lane_id   = tid & 31U;
    const uint32_t warp_id   = tid >> 5U;
    const uint32_t num_warps = bdim >> 5U;
    const AsidBitmapSmem60* __restrict__ g_bm = &asid_bms[blockIdx.x];

    for (uint32_t i = tid; i < kSectorBmWords; i += bdim) {
        smem_bm.sector_bm[i] = __ldg(&g_bm->sector_bm[i]);
    }
    if (tid < kDenseBmWords) {
        smem_bm.dense_bm[tid] = __ldg(&g_bm->dense_bm[tid]);
    }
    __syncthreads();
    if (num_warps == 0U || warp_id >= num_warps) return;

    const uint32_t g_per_warp = (32U + num_warps - 1U) / num_warps;
    const uint32_t g_start    = warp_id * g_per_warp;
    const uint32_t g_end      = (g_start + g_per_warp < 32U) ? (g_start + g_per_warp) : 32U;

    uint32_t d_word = 0U;
    if (g_start < 32U) {
        const uint32_t count = g_end - g_start;
        const uint32_t wmask = (count == 32U) ? 0xFFFFFFFFU : (((1U << count) - 1U) << g_start);
        d_word = smem_bm.dense_bm[lane_id] & wmask;
    }

    uint32_t s_word = 0U, pending_pair = 0U, cur_group = 0U, cur_sector = 0U;
    while (__any_sync(kFullWarpMask, (s_word != 0U) || (pending_pair != 0U) || (d_word != 0U))) {
        while (s_word == 0U && ((pending_pair != 0U) || (d_word != 0U))) {
            if (pending_pair != 0U) {
                cur_sector   = ((cur_group << 1U) + 1U) * 32U + lane_id;
                s_word       = smem_bm.sector_bm[cur_sector];
                pending_pair = 0U;
            } else {
                const uint32_t g = static_cast<uint32_t>(__ffs(static_cast<int>(d_word)) - 1);
                d_word          &= (d_word - 1U);
                cur_group        = g;
                cur_sector       = (g << 1U) * 32U + lane_id;
                s_word           = smem_bm.sector_bm[cur_sector];
                pending_pair     = 1U;
            }
        }
        bool has_query = false;
        uint32_t msg_idx = 0U, b_idx = 0U, rk = kEmptyKeyGen;
        if (s_word != 0U) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(s_word)) - 1);
            s_word            &= (s_word - 1U);
            msg_idx            = (cur_sector << 5U) | bit;
            const IpcReqDesc60 req = __ldg(&ipc_reqs[msg_idx]);
            const uint64_t h = gno_v60_mix64(req.key ^ (static_cast<uint64_t>(req.asid) << 32));
            b_idx = static_cast<uint32_t>(h) & bucket_mask;
            rk    = static_cast<uint32_t>(h >> 32);
            if (rk == kEmptyKeyGen) rk = 1U;
            has_query = true;
        }
        uint64_t hit_val = 0ULL;
        uint32_t hit_bucket = 0U, hit_slot = kInvalidSlot;
        const bool hit = gno_v60_probe_kv16_dedup<QUAD>(
            key_blocks, val_blocks, bucket_mask, b_idx, rk, has_query, max_probes,
            &hit_val, &hit_bucket, &hit_slot);
        const uint32_t out_idx = gno_v60_warp_alloc_undo(undo_cursor, hit, undo_capacity);
        if (hit && out_idx != kInvalidSlot) {
            UndoIpcRecord60 rec;
            rec.val         = hit_val;
            rec.msg_idx     = msg_idx;
            rec.bucket_slot = (hit_bucket << 4U) | (hit_slot & 0xFU);
            undo_ring[out_idx] = rec;
        }
    }
}

template <bool QUAD>
__global__ void gno_v60_kv16_ckpt_compact_kernel(
    uint32_t* __restrict__ epoch_bm_global,
    const KeyBlock16_60* __restrict__ key_blocks,
    const ValBlock16_60* __restrict__ val_blocks,
    CkptRecord60* __restrict__ ckpt_slab,
    uint32_t* __restrict__ slab_cursor,
    uint32_t slab_capacity,
    uint32_t epoch_id,
    bool clear_epoch_bm)
{
    __shared__ uint32_t smem_epoch_bm[kEpochBmWords];
    const uint32_t tid       = threadIdx.x;
    const uint32_t bdim      = blockDim.x;
    const uint32_t lane_id   = tid & 31U;
    const uint32_t warp_id   = tid >> 5U;
    const uint32_t num_warps = bdim >> 5U;

    for (uint32_t i = tid; i < kEpochBmWords; i += bdim) {
        smem_epoch_bm[i] = __ldg(&epoch_bm_global[i]);
    }
    __syncthreads();
    if (num_warps == 0U || warp_id >= num_warps) return;

    const uint32_t global_warp_id   = blockIdx.x * num_warps + warp_id;
    const uint32_t total_grid_warps = gridDim.x * num_warps;
    const uint32_t ckpt_flags       = QUAD ? kCkptFlagQuad : 0U;

    for (uint32_t w = global_warp_id; w < kEpochBmWords; w += total_grid_warps) {
        const uint32_t bm_word = smem_epoch_bm[w];
        if (bm_word == 0U) continue;
        const bool dirty       = ((bm_word >> lane_id) & 1U) != 0U;
        const uint32_t out_idx = gno_v60_warp_alloc_undo(slab_cursor, dirty, slab_capacity);
        if (dirty && out_idx != kInvalidSlot) {
            const uint32_t b_idx = (w << 1U) | (lane_id >> 4U);
            const uint32_t slot  = lane_id & 15U;
            CkptRecord60 rec;
            rec.val         = __ldg(&val_blocks[b_idx].val[slot]);
            rec.key_gen     = __ldg(&key_blocks[b_idx].key_gen[slot]);
            rec.bucket_slot = (b_idx << 4U) | slot;
            rec.epoch_id    = epoch_id;
            rec.flags       = ckpt_flags;
            rec.reserved    = 0ULL;
            ckpt_slab[out_idx] = rec;
        }
        if (clear_epoch_bm && lane_id == 0U) {
            epoch_bm_global[w] = 0U;
        }
    }
}

template __global__ void gno_v60_kv16_warp_ipc_kernel<false>(
    const AsidBitmapSmem60* __restrict__, const IpcReqDesc60* __restrict__,
    const KeyBlock16_60* __restrict__, const ValBlock16_60* __restrict__,
    UndoIpcRecord60* __restrict__, uint32_t* __restrict__, uint32_t, uint32_t, uint32_t);
template __global__ void gno_v60_kv16_warp_ipc_kernel<true>(
    const AsidBitmapSmem60* __restrict__, const IpcReqDesc60* __restrict__,
    const KeyBlock16_60* __restrict__, const ValBlock16_60* __restrict__,
    UndoIpcRecord60* __restrict__, uint32_t* __restrict__, uint32_t, uint32_t, uint32_t);
template __global__ void gno_v60_kv16_ckpt_compact_kernel<false>(
    uint32_t* __restrict__, const KeyBlock16_60* __restrict__, const ValBlock16_60* __restrict__,
    CkptRecord60* __restrict__, uint32_t* __restrict__, uint32_t, uint32_t, bool);
template __global__ void gno_v60_kv16_ckpt_compact_kernel<true>(
    uint32_t* __restrict__, const KeyBlock16_60* __restrict__, const ValBlock16_60* __restrict__,
    CkptRecord60* __restrict__, uint32_t* __restrict__, uint32_t, uint32_t, bool);

} // namespace gno::v60
'''


def emit_v60_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V60_CUDA_SOURCE)
    return hashlib.sha256(_V60_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
