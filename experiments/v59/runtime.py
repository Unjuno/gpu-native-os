"""GPU-Native OS v5.9 Runtime (`GNO-HOIST`): Loop-Hoisted Branchless SIMD4 Probing + Hybrid SoA-HotSplit + SM70+/SM90+ Warp-Cooperative CUDA Megakernel."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

try:
    from experiments.v58.runtime import GnoV58NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass


class _GnoHoistConfigC(ctypes.Structure):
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


class _GnoHoistBenchResultC(ctypes.Structure):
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


_LIB59_CACHE = None
_BUILD59_DIR = None


def _shutdown_v59_pool() -> None:
    if _LIB59_CACHE is not None:
        try:
            _LIB59_CACHE.gno_v59_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v59_pool)


def _load_v59_lib() -> ctypes.CDLL:
    global _LIB59_CACHE, _BUILD59_DIR
    if _LIB59_CACHE is not None:
        return _LIB59_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src_path = os.path.join(hdr_dir, "v59_kernel.c")
    h_src_path = os.path.join(hdr_dir, "kernel_abi_v59.h")
    h = hashlib.sha256()
    with open(c_src_path, "rb") as f:
        h.update(f.read())
    with open(h_src_path, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD59_DIR is None:
        _BUILD59_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD59_DIR.name, f"libgno_v59_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src_path, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v59_run_hoist_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoHoistConfigC), ctypes.POINTER(_GnoHoistBenchResultC),
    ]
    lib.gno_v59_run_hoist_bench.restype = ctypes.c_int
    lib.gno_v59_pool_shutdown.argtypes = []
    lib.gno_v59_pool_shutdown.restype = None
    _LIB59_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_hoist_python_oracle

_MODE59_MAP = {
    "posix_pipe_criu": 0,
    "v59_hoist_simd4": 1,
}


class GnoV59NativeKernel(_BaseKernel):
    """v5.9 Kernel exposing Loop-Hoisted Branchless SIMD4 Probing + Hybrid SoA-HotSplit."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v59_lib = _load_v59_lib()

    def run_hoist_bench(
        self,
        mode: str = "v59_hoist_simd4",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 2901,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE59_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoHoistConfigC(
            rho_thresh_pct=int(c.get("rho_thresh_pct", 150)),
            promote_thresh=int(c.get("promote_thresh", 16)),
            skew_mult=int(c.get("skew_mult", 12)),
            pre_promote_rec=int(c.get("pre_promote_rec", 1)),
            headroom_pct=int(c.get("headroom_pct", 120)),
            hash_fn=int(c.get("hash_fn", 0)),
            ipc_ring_bits=int(c.get("ipc_ring_bits", 8)),
            filter_gran=int(c.get("filter_gran", 2)),
            load_factor_pct=int(c.get("load_factor_pct", 70)),
            probe_step_mode=int(c.get("probe_step_mode", 2)),
        )
        out = _GnoHoistBenchResultC()
        self._v59_lib.gno_v59_run_hoist_bench(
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


_V59_CUDA_SOURCE = r'''// GPU-Native OS v5.9 (`GNO-HOIST`): SM70+/SM90+ Warp-Cooperative Megakernel
// NOTE: Compiled & profiled on physical SM70+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. `AsidBitmapSmem` (8,320 B, 128B aligned): `uint32_t sector_bm[2048]` + `uint32_t dense_bm[32]`
//      1-to-1 bank-mapped across all 32 SMEM banks (0 bank conflicts on warp-wide scans).
//   2. `__match_any_sync` same-(bucket, key) deduplication + `uint4` `LDG.E.128` 2-sector coalesced loads.
//   3. Warp-aggregated `warp_alloc_undo` (`__ballot_sync` + `__popc` + single leader `atomicAdd`,
//      up to 32x reduction in L2 atomic traffic).
//   4. Template-specialized `QUAD` probing hoisted outside the kernel loop.

#include <stdint.h>

#define GNO_V59_KEY_BITS 19u
#define GNO_V59_KEY_MASK ((1u << GNO_V59_KEY_BITS) - 1u)

struct __align__(8) ExecMeta59 {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

struct __align__(64) Bucket4_59 {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
};

struct __align__(128) AsidBitmapSmem59 {
    uint32_t sector_bm[2048]; // 8,192 B (32-bit words for full-rate SMEM atomicOr)
    uint32_t dense_bm[32];    //   128 B (1-to-1 mapped across all 32 SMEM banks)
};

__device__ __forceinline__ uint64_t gno_v59_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Warp-aggregated undo log slot allocation (1 global atomicAdd per warp)
__device__ __forceinline__ uint64_t gno_v59_warp_alloc_undo(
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

// Skew-tolerant deduplicated Bucket4 probe via __match_any_sync + uint4 LDG.E.128
template <bool QUAD>
__device__ __forceinline__ bool gno_v59_probe_bucket4_dedup(
    const Bucket4_59* __restrict__ buckets,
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
            const Bucket4_59* b = &buckets[b_idx];
            uint4 kvec = __ldg(reinterpret_cast<const uint4*>(b->key_gen));
            if (kvec.x == target) { val = __ldg(&b->val[0]); found = true; break; }
            if (kvec.y == target) { val = __ldg(&b->val[1]); found = true; break; }
            if (kvec.z == target) { val = __ldg(&b->val[2]); found = true; break; }
            if (kvec.w == target) { val = __ldg(&b->val[3]); found = true; break; }
            bool any_empty =
                ((kvec.x & ~GNO_V59_KEY_MASK) != gen_hi) ||
                ((kvec.y & ~GNO_V59_KEY_MASK) != gen_hi) ||
                ((kvec.z & ~GNO_V59_KEY_MASK) != gen_hi) ||
                ((kvec.w & ~GNO_V59_KEY_MASK) != gen_hi);
            if (any_empty) break;
            b_idx = (b_idx + (QUAD ? step++ : 1u)) & b_mask;
        }
    }
    out_val = __shfl_sync(peers, val, leader);
    return __shfl_sync(peers, (int)found, leader) != 0;
}

template <bool QUAD>
__global__ void gno_v59_hoist_warp_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const uint64_t*     __restrict__ sender_dense_bm,
    const uint64_t*     __restrict__ sender_sector_bm,
    const ExecMeta59*   __restrict__ sender_emeta,
    const Bucket4_59*   __restrict__ sender_buckets,
    const uint64_t*     __restrict__ sender_dense_vals_flat,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_mask,
    const uint64_t*     __restrict__ root_pages_flat,
    uint64_t*           __restrict__ out_lane_xor
) {
    __shared__ AsidBitmapSmem59 s_bm;
    uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        s_bm.dense_bm[tid] = reinterpret_cast<const uint32_t*>(sender_dense_bm)[tid];
    }
    __syncthreads();

    if (tid >= 64u) return;
    uint32_t rk = base_key + tid;
    uint32_t pg = rk >> 9u;
    uint32_t off = rk & 511u;

    uint64_t val;
    if (s_bm.dense_bm[pg >> 5u] & (1u << (pg & 31u))) {
        uint32_t di = sender_emeta[pg].dense_idx_p1;
        val = __ldg(&sender_dense_vals_flat[((di - 1u) << 9u) | off]);
    } else {
        val = __ldg(&root_pages_flat[rk]);
        bool dirty = (__ldg(&sender_sector_bm[pg]) & (1ULL << (off >> 3u))) != 0ULL;
        uint32_t dirty_mask = __ballot_sync(0xFFFFFFFFu, dirty);
        if (dirty) {
            uint64_t probed = 0;
            if (gno_v59_probe_bucket4_dedup<QUAD>(
                    sender_buckets, rk, sender_gen_hi, sender_bucket_mask, probed, dirty_mask)) {
                val = probed;
            }
        }
    }
    uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
    out_lane_xor[tid] = gno_v59_mix64(key_hi | (uint64_t)rk) ^ val;
}
'''


def emit_v59_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V59_CUDA_SOURCE)
    return hashlib.sha256(_V59_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
