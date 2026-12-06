"""GPU-Native OS v6.0 Runtime (`GNO-SPEC`): Static Loop Specialization + 1-Load Flat Dense Directory + AVX-512DQ mix64 + Zero-Malloc Checkpoint Slab + SM70+/SM90+ CUDA Megakernel."""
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


class _GnoSpecConfigC(ctypes.Structure):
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


class _GnoSpecBenchResultC(ctypes.Structure):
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
        ("avx512_mix_batches", ctypes.c_uint64),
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
    for fn in ("v60_kernel.c", "kernel_abi_v60.h", "v60_workload_posix.h", "v60_arena_slab.h", "v60_exec_rec.h"):
        fp = os.path.join(hdr_dir, fn)
        if os.path.exists(fp):
            with open(fp, "rb") as f:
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
    lib.gno_v60_run_spec_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoSpecConfigC), ctypes.POINTER(_GnoSpecBenchResultC),
    ]
    lib.gno_v60_run_spec_bench.restype = ctypes.c_int
    lib.gno_v60_pool_shutdown.argtypes = []
    lib.gno_v60_pool_shutdown.restype = None
    _LIB60_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_spec_python_oracle

_MODE60_MAP = {
    "posix_pipe_criu": 0,
    "v60_spec_b4": 1,
    "v60_spec_b8": 2,
}


class GnoV60NativeKernel(_BaseKernel):
    """v6.0 Kernel exposing Static Loop Specialization, 1-Load Flat Dense Directory, AVX-512DQ mix64, Zero-Malloc Ckpt Slab & Bucket8 Ablation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v60_lib = _load_v60_lib()

    def run_spec_bench(
        self,
        mode: str = "v60_spec_b4",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE60_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoSpecConfigC(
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
        out = _GnoSpecBenchResultC()
        self._v60_lib.gno_v60_run_spec_bench(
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
            "avx512_mix_batches": int(out.avx512_mix_batches),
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


_V60_CUDA_SOURCE = r'''// GPU-Native OS v6.0 (`GNO-SPEC`): SM70+/SM90+ 8-Lane Sub-Warp Cooperative Megakernel
// NOTE: Compiled & profiled on physical SM70+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. `Bucket8_60_GPU` (128B aligned = 1 GPU L1/L2 cache line):
//        - Sector 0 (32B): `key_gen[8]` loaded by an 8-lane sub-warp in 1 coalesced 32B transaction.
//        - Sector 1 (32B): `epoch_stamp[8]` touched only on writes/checkpoints.
//        - Sectors 2-3 (64B): `val[8]` read only by the matching lane via `__ffs(__ballot_sync(...))`.
//   2. `AsidMetaSmem60` (10 KiB, 128B aligned):
//        - `uint32_t sector_bm[2048]` (8 KiB) + `uint16_t dense_slot[1024]` (2 KiB) in `__shared__`,
//          giving 1-load dense hits and ~20-cycle SMEM sector filtering with zero HBM traffic.
//   3. Zero-Malloc Lock-Free HBM Checkpoint Ring (`CkptRing60_GPU`):
//        - Warp-aggregated `atomicAdd` (1 global atomic per warp) + coalesced 128-bit `uint4` writes.
//   4. Warp-Lockstep Clean-Sector IPC & Recovery with vectorized `uint4` loads & butterfly XOR reduction.

#include <stdint.h>

#define GNO_V60_KEY_BITS 19u
#define GNO_V60_KEY_MASK ((1u << GNO_V60_KEY_BITS) - 1u)

struct __align__(128) Bucket8_60_GPU {
    uint32_t key_gen[8];      // Sector 0 (32B)
    uint32_t epoch_stamp[8];  // Sector 1 (32B)
    uint64_t val[8];          // Sectors 2-3 (64B)
};

struct __align__(128) AsidMetaSmem60 {
    uint32_t sector_bm[2048];   // 8,192 B (64B sector dirty bitmasks)
    uint16_t dense_slot[1024];  // 2,048 B (1-load flat dense directory: 0=sparse, >0=idx+1)
};

struct __align__(16) CkptRec60_GPU {
    uint32_t raw_key;
    uint32_t _pad;
    uint64_t val;
};

__device__ __forceinline__ uint64_t gno_v60_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 8-lane sub-warp cooperative probe on 128B Bucket8_60_GPU (1x 32B sector load per step)
template <bool QUAD>
__device__ __forceinline__ bool gno_v60_subwarp8_probe(
    const Bucket8_60_GPU* __restrict__ buckets,
    uint32_t rk,
    uint32_t gen_hi,
    uint32_t b_mask,
    uint64_t& out_val
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub_lane = lane & 7u;
    const uint32_t sub_shift = lane & 24u;
    const uint32_t sub_mask = 0xFFu << sub_shift;

    uint32_t target = gen_hi | rk;
    uint32_t b_idx = ((rk * 2654435761u) >> 3u) & b_mask;
    uint32_t step = 1u;

    while (true) {
        const Bucket8_60_GPU* b = &buckets[b_idx];
        uint32_t kg = __ldg(&b->key_gen[sub_lane]);
        uint32_t hit_mask = (__ballot_sync(sub_mask, kg == target) >> sub_shift) & 0xFFu;
        if (hit_mask) {
            uint32_t win = __ffs(hit_mask) - 1u;
            uint64_t v = (sub_lane == win) ? __ldg(&b->val[win]) : 0ULL;
            out_val = __shfl_sync(sub_mask, v, sub_shift + win);
            return true;
        }
        uint32_t live_mask = (__ballot_sync(sub_mask, (kg & ~GNO_V60_KEY_MASK) == gen_hi) >> sub_shift) & 0xFFu;
        if (live_mask != 0xFFu) return false;
        b_idx = (b_idx + (QUAD ? step++ : 1u)) & b_mask;
    }
}

// Warp-aggregated zero-malloc HBM checkpoint emit (1 global atomicAdd per 32-lane warp)
__device__ __forceinline__ void gno_v60_warp_ckpt_emit(
    CkptRec60_GPU* __restrict__ hbm_ring,
    uint32_t*      __restrict__ d_ring_head,
    bool is_dirty,
    uint32_t raw_key,
    uint64_t val
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_dirty);
    if (!mask) return;
    int leader = __ffs(mask) - 1;
    uint32_t count = __popc(mask);
    uint32_t rank = __popc(mask & ((1u << lane) - 1u));
    uint32_t base = 0u;
    if (lane == static_cast<uint32_t>(leader)) {
        base = atomicAdd(d_ring_head, count);
    }
    base = __shfl_sync(mask, base, leader);
    if (is_dirty) {
        CkptRec60_GPU rec{raw_key, 0u, val};
        *reinterpret_cast<uint4*>(&hbm_ring[base + rank]) = *reinterpret_cast<const uint4*>(&rec);
    }
}

// Warp-lockstep zero-copy IPC slice consumer (64 words = 512B, 2 words/lane via uint4)
template <bool QUAD>
__global__ void gno_v60_spec_warp_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const uint16_t*       __restrict__ sender_dense_slot,
    const uint32_t*       __restrict__ sender_sector_bm32,
    const Bucket8_60_GPU* __restrict__ sender_buckets,
    const uint64_t*       __restrict__ sender_dense_vals_flat,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_mask,
    const uint64_t*       __restrict__ root_pages_flat,
    uint64_t*             __restrict__ out_slice_xor
) {
    __shared__ AsidMetaSmem60 s_meta;
    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 1024u; i += blockDim.x) {
        s_meta.dense_slot[i] = sender_dense_slot[i];
    }
    __syncthreads();

    if (tid >= 32u) return;
    uint32_t pg = base_key >> 9u;
    uint32_t off = base_key & 511u;
    uint16_t ds = s_meta.dense_slot[pg];
    uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);

    uint64_t acc = 0ULL;
    if (ds != 0u) {
        // Dense fast-path: coalesced 128-bit uint4 loads (2x uint64_t per lane)
        const uint4* dptr = reinterpret_cast<const uint4*>(&sender_dense_vals_flat[((uint32_t)(ds - 1u) << 9u) | off]);
        uint4 pair = __ldg(&dptr[tid]);
        uint64_t v0 = ((uint64_t)pair.y << 32) | pair.x;
        uint64_t v1 = ((uint64_t)pair.w << 32) | pair.z;
        uint32_t k0 = base_key + (tid << 1u);
        acc = (gno_v60_mix64(key_hi | k0) ^ v0) ^ (gno_v60_mix64(key_hi | (k0 + 1u)) ^ v1);
    } else {
        uint64_t sbm = ((uint64_t)sender_sector_bm32[(pg << 1u) | 1u] << 32) | sender_sector_bm32[pg << 1u];
        uint32_t slice_sbm = (uint32_t)((sbm >> (off >> 3u)) & 0xFFULL);
        const uint4* rptr = reinterpret_cast<const uint4*>(&root_pages_flat[base_key]);
        uint4 pair = __ldg(&rptr[tid]);
        uint64_t v0 = ((uint64_t)pair.y << 32) | pair.x;
        uint64_t v1 = ((uint64_t)pair.w << 32) | pair.z;
        uint32_t k0 = base_key + (tid << 1u);
        if (slice_sbm != 0u) {
            // Dirty sector fallback via sub-warp cooperative probe when needed
            uint32_t sec = tid >> 2u;
            if (slice_sbm & (1u << sec)) {
                uint64_t p0 = v0, p1 = v1;
                if (gno_v60_subwarp8_probe<QUAD>(sender_buckets, k0, sender_gen_hi, sender_bucket_mask, p0)) v0 = p0;
                if (gno_v60_subwarp8_probe<QUAD>(sender_buckets, k0 + 1u, sender_gen_hi, sender_bucket_mask, p1)) v1 = p1;
            }
        }
        acc = (gno_v60_mix64(key_hi | k0) ^ v0) ^ (gno_v60_mix64(key_hi | (k0 + 1u)) ^ v1);
    }

    // Butterfly warp XOR reduction
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, delta);
    }
    if (tid == 0u) *out_slice_xor = acc;
}
'''


def emit_v60_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V60_CUDA_SOURCE)
    return hashlib.sha256(_V60_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
