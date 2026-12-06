"""GPU-Native OS v6.1 Runtime (`GNO-PREFETCH`): Union-Aliased 512KiB Slab (50% reduction) + Lookahead Prefetch + AVX-512DQ Exec Read-XOR + Adaptive B4/B8 + SM80+/SM90+ CUDA Megakernel."""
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


class _GnoPfConfigC(ctypes.Structure):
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
        ("prefetch_dist", ctypes.c_uint32),
        ("adaptive_b8_mode", ctypes.c_uint32),
    ]


class _GnoPfBenchResultC(ctypes.Structure):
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
        ("arena_slab_bytes", ctypes.c_uint64),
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
        ("adaptive_b8_selected", ctypes.c_uint64),
        ("avx512_mix_batches", ctypes.c_uint64),
        ("exec_read_vec_batches", ctypes.c_uint64),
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
    h = hashlib.sha256()
    for fn in ("v61_kernel.c", "kernel_abi_v61.h", "v61_workload_posix.h", "v61_arena_slab.h", "v61_exec_rec.h"):
        fp = os.path.join(hdr_dir, fn)
        if os.path.exists(fp):
            with open(fp, "rb") as f:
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
    lib.gno_v61_run_pf_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoPfConfigC), ctypes.POINTER(_GnoPfBenchResultC),
    ]
    lib.gno_v61_run_pf_bench.restype = ctypes.c_int
    lib.gno_v61_pool_shutdown.argtypes = []
    lib.gno_v61_pool_shutdown.restype = None
    _LIB61_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_pf_python_oracle

_MODE61_MAP = {
    "posix_pipe_criu": 0,
    "v61_pf_b4": 1,
    "v61_pf_b8": 2,
    "v61_pf_adapt": 3,
}


class GnoV61NativeKernel(_BaseKernel):
    """v6.1 Kernel exposing Union-Aliased Slab, Lookahead Prefetch, AVX-512DQ Exec Read-XOR & Adaptive B4/B8."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v61_lib = _load_v61_lib()

    def run_pf_bench(
        self,
        mode: str = "v61_pf_adapt",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 3101,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE61_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoPfConfigC(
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
            prefetch_dist=int(c.get("prefetch_dist", 4)),
            adaptive_b8_mode=int(c.get("adaptive_b8_mode", 2)),
        )
        out = _GnoPfBenchResultC()
        self._v61_lib.gno_v61_run_pf_bench(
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
            "arena_slab_bytes": int(out.arena_slab_bytes),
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
            "adaptive_b8_selected": int(out.adaptive_b8_selected),
            "avx512_mix_batches": int(out.avx512_mix_batches),
            "exec_read_vec_batches": int(out.exec_read_vec_batches),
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


_V61_CUDA_SOURCE = r'''// GPU-Native OS v6.1 (`GNO-PREFETCH`): SM80+/SM90+ Union-Aliased Slab + cp.async 2-Stage Lookahead + Warp REDUX.SYNC.XOR
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. `BucketSlab61_GPU` (union-aliased 128B-aligned slab, 50% memory footprint reduction vs separate B4+B8):
//        - `Bucket4_61_GPU` (64B) vs `Bucket8_61_GPU` (128B = 1 exact GPU L1/L2 cache line).
//   2. 2-Stage Asynchronous Global->Shared Lookahead (`cp.async.cg` / `__pipeline_memcpy_async`):
//        - Maps CPU `PREFETCHT1` (L2-cached, L1D-bypass) directly to `cp.async.cg.shared.global` 16B transfers.
//   3. SM80+ Hardware Warp XOR Reduction (`__reduce_xor_sync` / `REDUX.SYNC.XOR.B32` with `__shfl_xor_sync` fallback):
//        - Replaces scalar read_xor accumulation with warp-wide batched reduction, bit-exact under (Z_2^64, XOR).

#include <cuda_pipeline.h>
#include <stdint.h>

#define GNO_V61_KEY_BITS 19u
#define GNO_V61_KEY_MASK ((1u << GNO_V61_KEY_BITS) - 1u)
#define GNO_V61_CAP      32768u

struct __align__(64) Bucket4_61_GPU {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
};

struct __align__(128) Bucket8_61_GPU {
    uint32_t key_gen[8];
    uint32_t epoch_stamp[8];
    uint64_t val[8];
};

union __align__(128) BucketSlab61_GPU {
    Bucket4_61_GPU b4[GNO_V61_CAP >> 2u];
    Bucket8_61_GPU b8[GNO_V61_CAP >> 3u];
};

struct TxOp61_GPU {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
};

__device__ __forceinline__ uint64_t gno_v61_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v61_warp_reduce_xor64(uint64_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t lo = __reduce_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(val));
    uint32_t hi = __reduce_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(val >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val ^= __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    return val;
#endif
}

// 2-stage cp.async.cg lookahead over a 64-op read-only batch (2 tiles of 32 lanes)
// Note: Write-containing batches map 1 ASID per warp lane to eliminate intra-batch RAW hazards.
__global__ void gno_v61_prefetch_read_batch_kernel(
    const BucketSlab61_GPU* __restrict__ slab,
    const TxOp61_GPU*       __restrict__ ops,
    const uint64_t*         __restrict__ root_pages_flat,
    uint32_t actor_id,
    uint32_t gen_hi,
    uint32_t b_mask,
    bool is_b8,
    uint64_t*               __restrict__ out_read_xor
) {
    extern __shared__ __align__(128) uint8_t smem_stage[]; // [2][32][128] = 8 KiB
    const uint32_t lane = threadIdx.x & 31u;
    if (threadIdx.x >= 32u) return;
    const uint32_t b_bytes = is_b8 ? 128u : 64u;
    const uint32_t shift = is_b8 ? 3u : 2u;

    auto issue_tile = [&](int tile, int stage) {
        const uint32_t rk = ops[tile * 32 + lane].raw_key;
        const uint32_t b_idx = ((rk * 2654435761u) >> shift) & b_mask;
        const uint8_t* g_src = is_b8
            ? reinterpret_cast<const uint8_t*>(&slab->b8[b_idx])
            : reinterpret_cast<const uint8_t*>(&slab->b4[b_idx]);
        uint8_t* s_dst = smem_stage + ((stage * 32u + lane) * 128u);
        for (uint32_t off = 0u; off < b_bytes; off += 16u) {
            __pipeline_memcpy_async(s_dst + off, g_src + off, 16u);
        }
        __pipeline_commit();
    };

    issue_tile(0, 0);
    issue_tile(1, 1);

    uint64_t lane_xor = 0ULL;
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        __pipeline_wait_prior(1 - tile);
        const TxOp61_GPU op = ops[tile * 32 + lane];
        const uint32_t target = gen_hi | op.raw_key;
        const uint8_t* s_bkt = smem_stage + ((tile * 32u + lane) * 128u);
        uint64_t v = __ldg(&root_pages_flat[op.raw_key]);
        if (is_b8) {
            const Bucket8_61_GPU* b = reinterpret_cast<const Bucket8_61_GPU*>(s_bkt);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (b->key_gen[w] == target) { v = b->val[w]; break; }
            }
        } else {
            const Bucket4_61_GPU* b = reinterpret_cast<const Bucket4_61_GPU*>(s_bkt);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (b->key_gen[w] == target) { v = b->val[w]; break; }
            }
        }
        lane_xor ^= gno_v61_mix64((static_cast<uint64_t>(actor_id) << 32) | op.raw_key) ^ v;
    }

    uint64_t warp_xor = gno_v61_warp_reduce_xor64(lane_xor);
    if (lane == 0u) *out_read_xor ^= warp_xor;
}
'''


def emit_v61_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V61_CUDA_SOURCE)
    return hashlib.sha256(_V61_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
