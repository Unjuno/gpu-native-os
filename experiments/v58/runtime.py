"""GPU-Native OS v5.8 Runtime (`GNO-SPLIT`): Hybrid SoA sector_bm + 8B ExecMeta58 + L1 dense_bm Guard + Adaptive Probing."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

try:
    from experiments.v57.runtime import GnoV57NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass


class _GnoSplitConfigC(ctypes.Structure):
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


class _GnoSplitBenchResultC(ctypes.Structure):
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


_LIB58_CACHE = None
_BUILD58_DIR = None


def _shutdown_v58_pool() -> None:
    if _LIB58_CACHE is not None:
        try:
            _LIB58_CACHE.gno_v58_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v58_pool)


def _load_v58_lib() -> ctypes.CDLL:
    global _LIB58_CACHE, _BUILD58_DIR
    if _LIB58_CACHE is not None:
        return _LIB58_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src_path = os.path.join(hdr_dir, "v58_kernel.c")
    h_src_path = os.path.join(hdr_dir, "kernel_abi_v58.h")
    h = hashlib.sha256()
    with open(c_src_path, "rb") as f:
        h.update(f.read())
    with open(h_src_path, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD58_DIR is None:
        _BUILD58_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD58_DIR.name, f"libgno_v58_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src_path, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v58_run_split_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoSplitConfigC), ctypes.POINTER(_GnoSplitBenchResultC),
    ]
    lib.gno_v58_run_split_bench.restype = ctypes.c_int
    lib.gno_v58_pool_shutdown.argtypes = []
    lib.gno_v58_pool_shutdown.restype = None
    _LIB58_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_split_python_oracle

_MODE58_MAP = {
    "posix_pipe_criu": 0,
    "v58_split_simd4": 1,
}


class GnoV58NativeKernel(_BaseKernel):
    """v5.8 Kernel exposing Hybrid SoA sector_bm + 8B ExecMeta58 + L1 dense_bm Guard + Adaptive Probing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v58_lib = _load_v58_lib()

    def run_split_bench(
        self,
        mode: str = "v58_split_simd4",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 2801,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE58_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoSplitConfigC(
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
        out = _GnoSplitBenchResultC()
        self._v58_lib.gno_v58_run_split_bench(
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


_V58_CUDA_SOURCE = r'''// GPU-Native OS v5.8 (`GNO-SPLIT`): SM70+ Hybrid SoA sector_bm + 8B ExecMeta58 + Adaptive SIMD4 IPC Kernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles advance over v5.7:
//   - Restores 8 KiB contiguous SoA `sender_sector_bm` (8 pages per 64B cache line) guarded by
//     128B L1/shared `sender_dense_bm`, so sparse IPC warps never fetch `ExecMeta58`.
//   - Template-specializes linear (`QUAD=false`) vs triangular quadratic (`QUAD=true`) probing
//     with zero inner-loop branch overhead.

#include <stdint.h>

#define GNO_V58_KEY_BITS 19u
#define GNO_V58_KEY_MASK ((1u << GNO_V58_KEY_BITS) - 1u)

struct __align__(8) ExecMeta58 {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

struct __align__(64) Bucket4_58 {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
};

__device__ __forceinline__ uint64_t gno_v58_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

template <bool QUAD>
__global__ void gno_v58_split_simd4_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const uint64_t*     __restrict__ sender_dense_bm,
    const uint64_t*     __restrict__ sender_sector_bm,
    const ExecMeta58*   __restrict__ sender_emeta,
    const Bucket4_58*   __restrict__ sender_buckets,
    const uint64_t*     __restrict__ sender_dense_vals_flat,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_mask,
    const uint64_t*     __restrict__ root_pages_flat,
    uint64_t*           __restrict__ out_lane_xor
) {
    uint32_t j = threadIdx.x;
    if (j >= 64u) return;
    uint32_t rk = base_key + j;
    uint32_t pg = rk >> 9u;
    uint32_t off = rk & 511u;

    uint64_t val;
    if (sender_dense_bm[pg >> 6u] & (1ULL << (pg & 63u))) {
        uint32_t di = sender_emeta[pg].dense_idx_p1;
        val = __ldg(&sender_dense_vals_flat[((di - 1u) << 9u) | off]);
    } else {
        val = __ldg(&root_pages_flat[rk]);
        if (__ldg(&sender_sector_bm[pg]) & (1ULL << (off >> 3u))) {
            uint32_t target = sender_gen_hi | rk;
            uint32_t b_idx = ((rk * 2654435761u) >> 2u) & sender_bucket_mask;
            uint32_t step = 1u;
            while (true) {
                const Bucket4_58* b = &sender_buckets[b_idx];
                uint4 kvec = *reinterpret_cast<const uint4*>(b->key_gen);
                if (kvec.x == target) { val = b->val[0]; break; }
                if (kvec.y == target) { val = b->val[1]; break; }
                if (kvec.z == target) { val = b->val[2]; break; }
                if (kvec.w == target) { val = b->val[3]; break; }
                bool any_empty =
                    ((kvec.x & ~GNO_V58_KEY_MASK) != sender_gen_hi) ||
                    ((kvec.y & ~GNO_V58_KEY_MASK) != sender_gen_hi) ||
                    ((kvec.z & ~GNO_V58_KEY_MASK) != sender_gen_hi) ||
                    ((kvec.w & ~GNO_V58_KEY_MASK) != sender_gen_hi);
                if (any_empty) break;
                b_idx = (b_idx + (QUAD ? step++ : 1u)) & sender_bucket_mask;
            }
        }
    }
    uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
    out_lane_xor[j] = gno_v58_mix64(key_hi | (uint64_t)rk) ^ val;
}
'''


def emit_v58_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V58_CUDA_SOURCE)
    return hashlib.sha256(_V58_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
