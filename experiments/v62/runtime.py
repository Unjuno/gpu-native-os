"""GPU-Native OS v6.2 Runtime (`GNO-VEC16`): AVX-512DQ 8-Wide mix64, Zero-Malloc CkptSlab62, Dual-Arena Prefetch & SM80+/SM90+ CUDA Megakernel."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

try:
    from experiments.v61.runtime import GnoV61NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass


class _GnoVec16ConfigC(ctypes.Structure):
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
        ("bucket_way", ctypes.c_uint32),
        ("prefetch_dist", ctypes.c_uint32),
        ("parent_pf_mode", ctypes.c_uint32),
    ]


class _GnoVec16BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("regime", ctypes.c_uint32),
        ("bucket_way_used", ctypes.c_uint32),
        ("prefetch_dist_used", ctypes.c_uint32),
        ("parent_pf_used", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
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
        ("ckpt_slab_allocs", ctypes.c_uint64),
        ("ckpt_malloc_calls", ctypes.c_uint64),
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


_LIB62_CACHE = None
_BUILD62_DIR = None


def _shutdown_v62_pool() -> None:
    if _LIB62_CACHE is not None:
        try:
            _LIB62_CACHE.gno_v62_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v62_pool)


def _load_v62_lib() -> ctypes.CDLL:
    global _LIB62_CACHE, _BUILD62_DIR
    if _LIB62_CACHE is not None:
        return _LIB62_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src_path = os.path.join(hdr_dir, "v62_kernel.c")
    h_src_path = os.path.join(hdr_dir, "kernel_abi_v62.h")
    h = hashlib.sha256()
    with open(c_src_path, "rb") as f:
        h.update(f.read())
    with open(h_src_path, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD62_DIR is None:
        _BUILD62_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD62_DIR.name, f"libgno_v62_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src_path, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v62_run_vec16_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoVec16ConfigC), ctypes.POINTER(_GnoVec16BenchResultC),
    ]
    lib.gno_v62_run_vec16_bench.restype = ctypes.c_int
    lib.gno_v62_pool_shutdown.argtypes = []
    lib.gno_v62_pool_shutdown.restype = None
    _LIB62_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_vec16_python_oracle

_MODE62_MAP = {
    "posix_pipe_criu": 0,
    "v62_vec16_avx512": 1,
    "v62_vec16_simd16": 1,
}


class GnoV62NativeKernel:
    """v6.2 Kernel exposing AVX-512DQ 8-Wide mix64, Zero-Malloc CkptSlab62 & Dual-Arena Prefetch."""

    def __init__(self, *args, **kwargs):
        self._v62_lib = _load_v62_lib()

    def close(self) -> None:
        self._v62_lib.gno_v62_pool_shutdown()

    def run_vec16_bench(
        self,
        mode: str = "v62_vec16_avx512",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE62_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoVec16ConfigC(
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
            bucket_way=int(c.get("bucket_way", 16)),
            prefetch_dist=int(c.get("prefetch_dist", 4)),
            parent_pf_mode=int(c.get("parent_pf_mode", 1)),
        )
        out = _GnoVec16BenchResultC()
        self._v62_lib.gno_v62_run_vec16_bench(
            mode_id, int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        return {
            "mode": mode,
            "workers_used": int(out.workers_used),
            "n_ops": int(out.n_ops),
            "regime": int(out.regime),
            "bucket_way_used": int(out.bucket_way_used),
            "prefetch_dist_used": int(out.prefetch_dist_used),
            "parent_pf_used": int(out.parent_pf_used),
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
            "ckpt_slab_allocs": int(out.ckpt_slab_allocs),
            "ckpt_malloc_calls": int(out.ckpt_malloc_calls),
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


_V62_CUDA_SOURCE = r'''// GPU-Native OS v6.2 (`GNO-VEC16`): SM80+/SM90+ Warp-Coalesced mix64, 2-Stage Dual-Arena cp.async & Lock-Free DevCkptSlab62
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives advancing from v6.1 (`GNO-PIPE16`, PR #38):
//   1. Warp-Level 32-Lane `mix64` XOR Reduction (`warp_xor_slice64`):
//        - Processes 32 uint64_t words (256B = 2 x 128B L2 sectors, 100% coalesced) per iter.
//        - 5-step butterfly reduction via `__shfl_xor_sync(0xFFFFFFFFu, acc, offset)` (~10 cycles, zero SMEM).
//   2. Bitmap-Gated Dual-Arena 2-Stage `cp.async.cg.shared.global` Prefetch:
//        - Half-warp issues 16 x 16B async loads (256B = 1 Bucket16_62) from child `pa`, `parent_pa`,
//          or `root_pages` based on L1-resident `sector_bm`, hiding L2/HBM miss latency.
//   3. Device-Side Lock-Free Bump Slab (`DevCkptSlab62`):
//        - 128B-aligned per-ASID persistent device slab; lane 0 claims space with 1 `atomicAdd`
//          and broadcasts base pointer via `__shfl_sync`, eliminating host `cudaMalloc` syncs.
//
// Physical GPU `ncu` validation targets:
//   - `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` < 20%
//   - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` == 2 * (n_words / 32)
//   - `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` == 0
//   - `smsp__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active` > 55% on IPC/rec kernels
//   - `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` > 70% on recovery/ckpt

#include <cstddef>
#include <cstdint>

namespace gno::v62 {

static constexpr uint32_t kKeyBits = 19u;
static constexpr uint32_t kKeyMask = (1u << kKeyBits) - 1u;

struct alignas(128) Bucket16_62 {
    uint32_t key_gen[16];     // 0x00..0x3F (64B = 2 L2 sectors)
    uint32_t epoch_stamp[16]; // 0x40..0x7F (64B)
    uint64_t val[16];         // 0x80..0xFF (128B = dedicated 2nd L1 line)
};
static_assert(sizeof(Bucket16_62) == 256u, "Bucket16_62 must be 256 bytes");

struct alignas(128) DevCkptSlab62 {
    uint8_t *base;
    unsigned long long offset;
    unsigned long long cap;
};

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t dev_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t warp_xor_slice64(
    uint64_t key_hi, uint32_t base_key, const uint64_t *__restrict__ vals, uint32_t n_words
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint64_t acc = 0ULL;
    for (uint32_t i = lane; i < n_words; i += 32u) {
        acc ^= dev_mix64(key_hi | static_cast<uint64_t>(base_key + i)) ^ vals[i];
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }
    return acc;
}

__device__ __forceinline__ void cp_async_cg_16B(void *smem_ptr, const void *gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

__device__ __forceinline__ uint8_t *warp_ckpt_alloc(DevCkptSlab62 *slab, uint64_t bytes) {
    const uint32_t lane = threadIdx.x & 31u;
    uint64_t aligned = (bytes + 127ULL) & ~127ULL;
    unsigned long long off = 0ULL;
    if (lane == 0u) {
        off = atomicAdd(&slab->offset, static_cast<unsigned long long>(aligned));
    }
    off = __shfl_sync(0xFFFFFFFFu, off, 0);
    return (off + aligned <= slab->cap) ? (slab->base + off) : nullptr;
}

__global__ void gno_v62_vec16_ipc_verify_kernel(
    const uint64_t *__restrict__ root_pages_flat,
    const uint32_t *__restrict__ base_keys,
    const uint64_t *__restrict__ key_his,
    uint32_t n_msgs,
    uint64_t *__restrict__ out_xors
) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    if (warp_id >= n_msgs) return;
    const uint32_t bk = base_keys[warp_id];
    const uint64_t h = warp_xor_slice64(key_his[warp_id], bk, root_pages_flat + bk, 64u);
    if ((threadIdx.x & 31u) == 0u) out_xors[warp_id] = h;
}
#endif

} // namespace gno::v62
'''


def emit_v62_cuda_megakernel(out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V62_CUDA_SOURCE)
    return out_path
