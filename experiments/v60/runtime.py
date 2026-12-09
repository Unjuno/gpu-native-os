"""GPU-Native OS v6.0 Runtime (`GNO-SIMD8`): SoA 8-Way AVX2 Probing, 4 KiB 1-Bit `epoch_bm` & SM70+/SM90+ 8-Lane Sub-Warp CUDA Megakernel."""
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


class _GnoSimd8ConfigC(ctypes.Structure):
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
    ]


class _GnoSimd8BenchResultC(ctypes.Structure):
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
    lib.gno_v60_run_simd8_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoSimd8ConfigC), ctypes.POINTER(_GnoSimd8BenchResultC),
    ]
    lib.gno_v60_run_simd8_bench.restype = ctypes.c_int
    lib.gno_v60_pool_shutdown.argtypes = []
    lib.gno_v60_pool_shutdown.restype = None
    _LIB60_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_simd8_python_oracle

_MODE60_MAP = {
    "posix_pipe_criu": 0,
    "v60_simd8": 1,
}


class GnoV60NativeKernel(_BaseKernel):
    """v6.0 Kernel exposing SoA 8-Way AVX2 SIMD Probing + 4 KiB 1-Bit `epoch_bm`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v60_lib = _load_v60_lib()

    def run_simd8_bench(
        self,
        mode: str = "v60_simd8",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE60_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoSimd8ConfigC(
            rho_thresh_pct=int(c.get("rho_thresh_pct", 150)),
            promote_thresh=int(c.get("promote_thresh", 16)),
            skew_mult=int(c.get("skew_mult", 12)),
            pre_promote_rec=int(c.get("pre_promote_rec", 1)),
            headroom_pct=int(c.get("headroom_pct", 120)),
            hash_fn=int(c.get("hash_fn", 0)),
            ipc_ring_bits=int(c.get("ipc_ring_bits", 8)),
            filter_gran=int(c.get("filter_gran", 2)),
            load_factor_pct=int(c.get("load_factor_pct", 80)),
            probe_step_mode=int(c.get("probe_step_mode", 2)),
        )
        out = _GnoSimd8BenchResultC()
        self._v60_lib.gno_v60_run_simd8_bench(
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


_V60_CUDA_SOURCE = r'''// GPU-Native OS v6.0 (`GNO-SIMD8`): SM70+/SM90+ 8-Lane Sub-Warp Cooperative Megakernel
// NOTE: Compiled & profiled on physical SM70+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. 32B Single-L2-Sector `KeyBucket8_60` (`alignas(32) uint32_t key_gen[8]`) + decoupled
//      64B `ValBucket8_60` (`alignas(64) uint64_t val[8]`): 8-lane sub-warp coalesced load fetches
//      exact 1 L2 sector (32B) per probe and never touches `ValBucket8_60` on probe misses.
//   2. 8-Lane Sub-Warp Cooperative Probing (`0xFFu << sub_shift`, `__ballot_sync` + `__ffs`):
//      4 independent queries proceed in parallel per 32-lane warp with zero bank conflicts.
//   3. 1-Bit `epoch_bm` with Read-Before-Atomic Filtering (`mark_epoch_dirty_once`):
//      Avoids redundant L2 `atomicOr` on repeated writes to the same slot within an epoch.
//   4. Warp-Aggregated Undo Allocation (`gno_v60_warp_alloc_undo`): 1 leader `atomicAdd` per warp.

#include <stdint.h>

#define GNO_V60_KEY_BITS 19u
#define GNO_V60_KEY_MASK ((1u << GNO_V60_KEY_BITS) - 1u)

struct __align__(8) ExecMeta60 {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

struct __align__(32) KeyBucket8_60 {
    uint32_t key_gen[8];
};

struct __align__(64) ValBucket8_60 {
    uint64_t val[8];
};

struct __align__(128) AsidBitmapSmem60 {
    uint32_t sector_bm[2048]; // 8,192 B
    uint32_t dense_bm[32];    //   128 B (1-to-1 across 32 SMEM banks)
};

__device__ __forceinline__ uint64_t gno_v60_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Read-before-atomic 1-bit epoch_bm dirty marker
__device__ __forceinline__ bool gno_v60_mark_epoch_once(
    uint32_t* __restrict__ epoch_bm, uint32_t slot_gid
) {
    uint32_t word = slot_gid >> 5u;
    uint32_t bit  = 1u << (slot_gid & 31u);
    if (epoch_bm[word] & bit) return false;
    return (atomicOr(&epoch_bm[word], bit) & bit) == 0u;
}

// Warp-aggregated undo log slot allocation (1 global atomicAdd per warp)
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

// 8-lane sub-warp cooperative single-L2-sector KeyBucket8 probe (4 queries / warp)
template <bool QUAD>
__device__ __forceinline__ bool gno_v60_probe_bucket8_subwarp(
    const KeyBucket8_60* __restrict__ key_buckets,
    const ValBucket8_60* __restrict__ val_buckets,
    uint32_t rk,
    uint32_t gen_hi,
    uint32_t b_mask,
    uint64_t& out_val
) {
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t sub_lane  = lane & 7u;
    const uint32_t sub_shift = (lane >> 3u) << 3u;
    const uint32_t sub_mask  = 0xFFu << sub_shift;

    uint32_t target = gen_hi | rk;
    uint32_t b_idx  = ((rk * 2654435761u) >> 3u) & b_mask;
    uint32_t step   = 1u;

    while (true) {
        // 8 consecutive 32-bit loads = 32B coalesced = exact 1 L2 sector
        uint32_t kg = __ldg(&key_buckets[b_idx].key_gen[sub_lane]);
        uint32_t hit_bm = (__ballot_sync(sub_mask, kg == target) >> sub_shift) & 0xFFu;
        if (hit_bm) {
            int hit_lane = __ffs(hit_bm) - 1;
            uint64_t v = 0ull;
            if (sub_lane == static_cast<uint32_t>(hit_lane)) {
                v = __ldg(&val_buckets[b_idx].val[hit_lane]);
            }
            out_val = __shfl_sync(sub_mask, v, sub_shift + hit_lane);
            return true;
        }
        uint32_t live_bm = (__ballot_sync(sub_mask, (kg & ~GNO_V60_KEY_MASK) == gen_hi) >> sub_shift) & 0xFFu;
        if (live_bm != 0xFFu) return false;
        b_idx = (b_idx + (QUAD ? step++ : 1u)) & b_mask;
    }
}

template <bool QUAD>
__global__ void gno_v60_simd8_subwarp_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const uint64_t*      __restrict__ sender_dense_bm,
    const uint64_t*      __restrict__ sender_sector_bm,
    const ExecMeta60*    __restrict__ sender_emeta,
    const KeyBucket8_60* __restrict__ sender_key_buckets,
    const ValBucket8_60* __restrict__ sender_val_buckets,
    const uint64_t*      __restrict__ sender_dense_vals_flat,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_mask,
    const uint64_t*      __restrict__ root_pages_flat,
    uint64_t*            __restrict__ out_slice_xor
) {
    __shared__ AsidBitmapSmem60 s_bm;
    uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        s_bm.dense_bm[tid] = reinterpret_cast<const uint32_t*>(sender_dense_bm)[tid];
    }
    __syncthreads();

    // 512 threads = 64 8-lane sub-warps = 1 sub-warp per word of 64-word IPC slice
    uint32_t word_idx = tid >> 3u;
    if (word_idx >= 64u) return;
    uint32_t sub_lane = tid & 7u;
    uint32_t rk  = base_key + word_idx;
    uint32_t pg  = rk >> 9u;
    uint32_t off = rk & 511u;

    uint64_t val = 0ull;
    if (s_bm.dense_bm[pg >> 5u] & (1u << (pg & 31u))) {
        if (sub_lane == 0u) {
            uint32_t di = sender_emeta[pg].dense_idx_p1;
            val = __ldg(&sender_dense_vals_flat[((di - 1u) << 9u) | off]);
        }
    } else {
        bool dirty = (__ldg(&sender_sector_bm[pg]) & (1ULL << (off >> 3u))) != 0ULL;
        bool hit = false;
        if (dirty) {
            hit = gno_v60_probe_bucket8_subwarp<QUAD>(
                sender_key_buckets, sender_val_buckets, rk, sender_gen_hi, sender_bucket_mask, val
            );
        }
        if (!hit && sub_lane == 0u) {
            val = __ldg(&root_pages_flat[rk]);
        }
    }
    if (sub_lane == 0u) {
        uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
        out_slice_xor[word_idx] = gno_v60_mix64(key_hi | (uint64_t)rk) ^ val;
    }
}
'''


def emit_v60_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V60_CUDA_SOURCE)
    return hashlib.sha256(_V60_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
