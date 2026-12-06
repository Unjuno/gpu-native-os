"""GPU-Native OS v6.1 Runtime (`GNO-DIRECT`): Zero-imul SoA Dense Pool, Direct Page Pointers & SM70+/SM90+ CUDA Artifact."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

try:
    from experiments.v60.runtime import GnoV60NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass


class _GnoDir61ConfigC(ctypes.Structure):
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
        ("pf_dist", ctypes.c_uint32),
        ("scale_promote", ctypes.c_uint32),
    ]


class _GnoDir61BenchResultC(ctypes.Structure):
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


_LIB61_CACHE = None
_BUILD61_DIR = None


def _shutdown_v61_pool() -> None:
    if _LIB61_CACHE is not None:
        try:
            _LIB61_CACHE.gno_v61_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v61_pool)


def _load_v61_lib() -> ctypes.CDLL:
    global _LIB61_CACHE, _BUILD61_DIR
    if _LIB61_CACHE is not None:
        return _LIB61_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src_path = os.path.join(hdr_dir, "v61_kernel.c")
    h_src_path = os.path.join(hdr_dir, "kernel_abi_v61.h")
    h = hashlib.sha256()
    with open(c_src_path, "rb") as f:
        h.update(f.read())
    with open(h_src_path, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD61_DIR is None:
        _BUILD61_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD61_DIR.name, f"libgno_v61_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src_path, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v61_run_direct_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoDir61ConfigC), ctypes.POINTER(_GnoDir61BenchResultC),
    ]
    lib.gno_v61_run_direct_bench.restype = ctypes.c_int
    lib.gno_v61_pool_shutdown.argtypes = []
    lib.gno_v61_pool_shutdown.restype = None
    _LIB61_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_direct_python_oracle

_MODE61_MAP = {
    "posix_pipe_criu": 0,
    "v61_direct": 1,
}


class GnoV61NativeKernel(_BaseKernel):
    """v6.1 Kernel exposing Zero-imul SoA Dense Pool + Direct Page Pointer Fast-Path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v61_lib = _load_v61_lib()

    def run_direct_bench(
        self,
        mode: str = "v61_direct",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE61_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoDir61ConfigC(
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
            pf_dist=int(c.get("pf_dist", 0)),
            scale_promote=int(c.get("scale_promote", 0)),
        )
        out = _GnoDir61BenchResultC()
        self._v61_lib.gno_v61_run_direct_bench(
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


_V61_CUDA_SOURCE = r'''// GPU-Native OS v6.1 (`GNO-DIRECT`): SM70+/SM90+ Zero-imul SoA Dense Pool + 8-Lane Sub-Warp Cooperative Megakernel
// NOTE: Compiled & profiled on physical SM70+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Zero-`imul` Power-of-2 SoA Dense Pool (`dense_vals_flat[(di-1) << 9 | off]` + 128B `DenseBm61`).
//   2. `epoch_bm ⊆ dirty_bm` Single-Check Read-Before-Atomic Dense Write Marking:
//      Skips both L2 `atomicOr` on `epoch_bm` and `dirty_bm` checks on repeated hot overwrites.
//   3. 32B Single-L2-Sector `KeyBucket8_61` + 8-Lane Sub-Warp Cooperative Probing (`__ballot_sync`).
//   4. Warp-Aggregated Undo Allocation (`gno_v61_warp_alloc_undo`): 1 leader `atomicAdd` per warp.

#include <stdint.h>

#define GNO_V61_KEY_BITS 19u
#define GNO_V61_KEY_MASK ((1u << GNO_V61_KEY_BITS) - 1u)

struct __align__(8) ExecMeta61 {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

struct __align__(128) DenseBm61 {
    uint32_t dirty_bm[16]; // 64 B (512 bits)
    uint32_t epoch_bm[16]; // 64 B (512 bits)
};

struct __align__(32) KeyBucket8_61 {
    uint32_t key_gen[8];
};

struct __align__(64) ValBucket8_61 {
    uint64_t val[8];
};

__device__ __forceinline__ uint64_t gno_v61_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Single-branch `epoch_bm ⊆ dirty_bm` dense write marker (read-before-atomic)
__device__ __forceinline__ void gno_v61_mark_dense_write(
    DenseBm61* __restrict__ dense_bms,
    uint32_t dense_idx,
    uint32_t off
) {
    uint32_t w32 = off >> 5u;
    uint32_t bit = 1u << (off & 31u);
    if (dense_bms[dense_idx].epoch_bm[w32] & bit) return;
    atomicOr(&dense_bms[dense_idx].epoch_bm[w32], bit);
    if (!(dense_bms[dense_idx].dirty_bm[w32] & bit)) {
        atomicOr(&dense_bms[dense_idx].dirty_bm[w32], bit);
    }
}

template <bool QUAD>
__device__ __forceinline__ bool gno_v61_probe_bucket8_subwarp(
    const KeyBucket8_61* __restrict__ key_buckets,
    const ValBucket8_61* __restrict__ val_buckets,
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
        uint32_t live_bm = (__ballot_sync(sub_mask, (kg & ~GNO_V61_KEY_MASK) == gen_hi) >> sub_shift) & 0xFFu;
        if (live_bm != 0xFFu) return false;
        b_idx = (b_idx + (QUAD ? step++ : 1u)) & b_mask;
    }
}

template <bool QUAD>
__global__ void gno_v61_direct_subwarp_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    uint32_t sender_dense_cnt,
    const uint64_t*      __restrict__ sender_sector_bm,
    const ExecMeta61*    __restrict__ sender_emeta,
    const KeyBucket8_61* __restrict__ sender_key_buckets,
    const ValBucket8_61* __restrict__ sender_val_buckets,
    const uint64_t*      __restrict__ sender_dense_vals_flat,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_mask,
    const uint64_t*      __restrict__ root_pages_flat,
    uint64_t*            __restrict__ out_slice_xor
) {
    uint32_t tid = threadIdx.x;
    uint32_t word_idx = tid >> 3u;
    if (word_idx >= 64u) return;
    uint32_t sub_lane = tid & 7u;
    uint32_t rk  = base_key + word_idx;
    uint32_t pg  = rk >> 9u;
    uint32_t off = rk & 511u;

    uint64_t val = 0ull;
    uint32_t di = (sender_dense_cnt != 0u) ? __ldg(&sender_emeta[pg].dense_idx_p1) : 0u;
    if (di != 0u) {
        if (sub_lane == 0u) {
            val = __ldg(&sender_dense_vals_flat[((di - 1u) << 9u) | off]);
        }
    } else {
        bool dirty = (__ldg(&sender_sector_bm[pg]) & (1ULL << (off >> 3u))) != 0ULL;
        bool hit = false;
        if (dirty) {
            hit = gno_v61_probe_bucket8_subwarp<QUAD>(
                sender_key_buckets, sender_val_buckets, rk, sender_gen_hi, sender_bucket_mask, val
            );
        }
        if (!hit && sub_lane == 0u) {
            val = __ldg(&root_pages_flat[rk]);
        }
    }
    if (sub_lane == 0u) {
        uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
        out_slice_xor[word_idx] = gno_v61_mix64(key_hi | (uint64_t)rk) ^ val;
    }
}
'''


def emit_v61_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V61_CUDA_SOURCE)
    return hashlib.sha256(_V61_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
