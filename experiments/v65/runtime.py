"""GPU-Native OS v6.5 Runtime (`GNO-UNION16`): Coalesced 8 KiB L1d Union Sector Filter, Batched 8-Wide AVX-512DQ Read Hashing & SM80+/SM90+ CUDA Spec."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

try:
    from experiments.v64.runtime import GnoV64NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass


class _GnoUnion16ConfigC(ctypes.Structure):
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
        ("adapt_pf_mode", ctypes.c_uint32),
        ("rec_m4_mode", ctypes.c_uint32),
        ("union_filter_mode", ctypes.c_uint32),
        ("read_hash_mode", ctypes.c_uint32),
    ]


class _GnoUnion16BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("regime", ctypes.c_uint32),
        ("bucket_way_used", ctypes.c_uint32),
        ("adapt_pf_mode_used", ctypes.c_uint32),
        ("rec_m4_used", ctypes.c_uint32),
        ("union_filter_mode_used", ctypes.c_uint32),
        ("read_hash_mode_used", ctypes.c_uint32),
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
        ("rec_fast_pairs", ctypes.c_uint64),
        ("rec_m4_fast_pages", ctypes.c_uint64),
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
        ("asid_pf_enabled_p0", ctypes.c_uint64),
        ("asid_pf_enabled_p1", ctypes.c_uint64),
        ("asid_pf_enabled_rec", ctypes.c_uint64),
        ("asid_union_enabled_p1", ctypes.c_uint64),
        ("union_read_fast_hits", ctypes.c_uint64),
    ]


_LIB65_CACHE = None
_BUILD65_DIR = None


def _shutdown_v65_pool() -> None:
    if _LIB65_CACHE is not None:
        try:
            _LIB65_CACHE.gno_v65_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v65_pool)


def _load_v65_lib() -> ctypes.CDLL:
    global _LIB65_CACHE, _BUILD65_DIR
    if _LIB65_CACHE is not None:
        return _LIB65_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src_path = os.path.join(hdr_dir, "v65_kernel.c")
    h_src_path = os.path.join(hdr_dir, "kernel_abi_v65.h")
    h = hashlib.sha256()
    with open(c_src_path, "rb") as f:
        h.update(f.read())
    with open(h_src_path, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD65_DIR is None:
        _BUILD65_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD65_DIR.name, f"libgno_v65_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src_path, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v65_run_union16_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoUnion16ConfigC), ctypes.POINTER(_GnoUnion16BenchResultC),
    ]
    lib.gno_v65_run_union16_bench.restype = ctypes.c_int
    lib.gno_v65_pool_shutdown.argtypes = []
    lib.gno_v65_pool_shutdown.restype = None
    _LIB65_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_union16_python_oracle

_MODE65_MAP = {
    "posix_pipe_criu": 0,
    "v65_union16_avx512": 1,
    "v65_union16_simd16": 1,
}


class GnoV65NativeKernel:
    """v6.5 Kernel exposing Coalesced 8 KiB L1d Union Sector Filter & Batched 8-Wide AVX-512DQ Execution Read Hashing."""

    def __init__(self, *args, **kwargs):
        self._v65_lib = _load_v65_lib()

    def close(self) -> None:
        self._v65_lib.gno_v65_pool_shutdown()

    def run_union16_bench(
        self,
        mode: str = "v65_union16_avx512",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 4001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE65_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoUnion16ConfigC(
            rho_thresh_pct=int(c.get("rho_thresh_pct", 150)),
            promote_thresh=int(c.get("promote_thresh", 16)),
            skew_mult=int(c.get("skew_mult", 12)),
            pre_promote_rec=int(c.get("pre_promote_rec", 1)),
            headroom_pct=int(c.get("headroom_pct", 120)),
            hash_fn=int(c.get("hash_fn", 0)),
            ipc_ring_bits=int(c.get("ipc_ring_bits", 8)),
            filter_gran=int(c.get("filter_gran", 2)),
            load_factor_pct=int(c.get("load_factor_pct", 80)),
            probe_step_mode=int(c.get("probe_step_mode", 0)),
            bucket_way=int(c.get("bucket_way", 16)),
            adapt_pf_mode=int(c.get("adapt_pf_mode", 2)),
            rec_m4_mode=int(c.get("rec_m4_mode", 1)),
            union_filter_mode=int(c.get("union_filter_mode", 2)),
            read_hash_mode=int(c.get("read_hash_mode", 1)),
        )
        out = _GnoUnion16BenchResultC()
        self._v65_lib.gno_v65_run_union16_bench(
            mode_id, int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        return {
            "mode": mode,
            "workers_used": int(out.workers_used),
            "n_ops": int(out.n_ops),
            "regime": int(out.regime),
            "bucket_way_used": int(out.bucket_way_used),
            "adapt_pf_mode_used": int(out.adapt_pf_mode_used),
            "rec_m4_used": int(out.rec_m4_used),
            "union_filter_mode_used": int(out.union_filter_mode_used),
            "read_hash_mode_used": int(out.read_hash_mode_used),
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
            "rec_fast_pairs": int(out.rec_fast_pairs),
            "rec_m4_fast_pages": int(out.rec_m4_fast_pages),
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
            "asid_pf_enabled_p0": int(out.asid_pf_enabled_p0),
            "asid_pf_enabled_p1": int(out.asid_pf_enabled_p1),
            "asid_pf_enabled_rec": int(out.asid_pf_enabled_rec),
            "asid_union_enabled_p1": int(out.asid_union_enabled_p1),
            "union_read_fast_hits": int(out.union_read_fast_hits),
        }


_V65_CUDA_SOURCE = r'''// GPU-Native OS v6.5 (`GNO-UNION16`): SM80+/SM90+ CTA-SMEM 8 KiB Union Sector Filter & Warp `REDUX.SYNC.XOR.B32` Read Hashing
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives advancing from v6.4 (`GNO-ADAPT16`, PR #58):
//   1. CTA-SMEM 8 KiB Coalesced Union Sector Filter (H1):
//        - Maps `union_sector_bm[1024]` directly into `__shared__ alignas(128) uint64_t s_union_bm[1024]` (8 KiB/CTA).
//        - 128-bit (`uint4`) cooperative load copies immutable `parent_pa->sector_bm` into SMEM, marking dense parent pages `~0ULL`.
//        - Adaptive gate (`union_filter_mode=2`, `parent_sparse_pages >= 64`) skips SMEM staging on dense hot-overwrite ASIDs.
//        - Single SMEM bit-test `(s_union_bm[pg] & sbit) == 0ULL` routes untouched reads straight to `__ldg(&root_flat[rk])`.
//   2. Warp-Wide `REDUX.SYNC.XOR.B32` Execution Read Hashing (H2):
//        - Eliminates 5-stage `__shfl_xor_sync` trees (10 insts/warp) with 2 hardware `redux.sync.xor.b32` instructions on SM80+.
//
// Physical GPU `ncu` validation targets:
//   - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`: >= 25% drop on `massive_sparse` Phase-1 reads
//   - `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct`: reduced on Phase-1 read warps
//   - `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`: < 1.15x conflict-free baseline on `s_union_bm`
//   - `sm__warps_active.avg.pct_of_peak_sustained_active`: zero occupancy regression vs v6.4 (8 KiB SMEM/CTA)

#include <cstdint>

namespace gno::v65 {

static constexpr uint32_t kNumPages            = 1024u;
static constexpr uint32_t kWordsPerPage        = 512u;
static constexpr uint32_t kUnionMinSparse      = 64u;

struct GnoV65DevicePA {
    const uint64_t *__restrict__ sector_bm;
    const uint16_t *__restrict__ dense_pages;
    uint32_t                     dense_page_cnt;
    uint32_t                     sparse_pages;
};

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t pa65_filter_bit_dev(uint32_t off, uint32_t fg) {
    return (fg == 2u) ? (1ULL << (off >> 3))
         : (fg == 1u) ? (1ULL << (off >> 4))
                      : 1ULL;
}

__device__ __forceinline__ uint64_t mix64_dev(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ uint64_t warp_xor_reduce_u64(uint32_t mask, uint64_t val) {
    uint32_t lo = static_cast<uint32_t>(val);
    uint32_t hi = static_cast<uint32_t>(val >> 32);
#if __CUDA_ARCH__ >= 800
    uint32_t xlo, xhi;
    asm volatile("redux.sync.xor.b32 %0, %1, %2;" : "=r"(xlo) : "r"(lo), "r"(mask));
    asm volatile("redux.sync.xor.b32 %0, %1, %2;" : "=r"(xhi) : "r"(hi), "r"(mask));
    return (static_cast<uint64_t>(xhi) << 32) | xlo;
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        lo ^= __shfl_xor_sync(mask, lo, d);
        hi ^= __shfl_xor_sync(mask, hi, d);
    }
    return (static_cast<uint64_t>(hi) << 32) | lo;
#endif
}

__global__ void __launch_bounds__(128, 8)
gno_v65_p1_union16_kernel(
    uint32_t asid_base,
    uint32_t filter_gran,
    uint8_t  union_filter_mode,
    const GnoV65DevicePA *__restrict__ parent_pas,
    const uint64_t *__restrict__ root_flat,
    const uint32_t *__restrict__ ops_key_op,
    const uint32_t *__restrict__ asid_op_offsets,
    uint64_t *__restrict__ out_read_xor,
    uint64_t *__restrict__ out_union_hits
) {
    __shared__ alignas(128) uint64_t s_union_bm[kNumPages];
    const uint32_t a    = asid_base + blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const GnoV65DevicePA ppa = parent_pas[a];
    const bool union_en = (union_filter_mode == 1u) ||
                          (union_filter_mode == 2u && ppa.sparse_pages >= kUnionMinSparse);

    if (union_en) {
        const uint4 *__restrict__ src4 = reinterpret_cast<const uint4 *>(ppa.sector_bm);
        uint4 *dst4 = reinterpret_cast<uint4 *>(s_union_bm);
        for (uint32_t i = tid; i < 512u; i += blockDim.x) dst4[i] = src4[i];
        __syncthreads();
        for (uint32_t i = tid; i < ppa.dense_page_cnt; i += blockDim.x) {
            s_union_bm[ppa.dense_pages[i]] = ~0ULL;
        }
        __syncthreads();
    }

    const uint32_t beg = asid_op_offsets[a];
    const uint32_t end = asid_op_offsets[a + 1u];
    uint64_t local_xor  = 0ULL;
    uint32_t local_hits = 0u;

    for (uint32_t idx = beg + tid; idx < end; idx += blockDim.x) {
        uint32_t ko = ops_key_op[idx];
        uint64_t h  = 0ULL;
        if (static_cast<int32_t>(ko) >= 0) {
            const uint32_t rk   = ko & ((1u << 19u) - 1u);
            const uint32_t pg   = rk >> 9u;
            const uint64_t sbit = pa65_filter_bit_dev(rk & 511u, filter_gran);
            uint64_t v = 0ULL;
            if (union_en && ((s_union_bm[pg] & sbit) == 0ULL)) {
                v = __ldg(&root_flat[rk]);
                local_hits++;
            }
            h = mix64_dev((static_cast<uint64_t>(a) << 32) | rk) ^ v;
        }
        uint32_t active = __activemask();
        uint64_t wxor   = warp_xor_reduce_u64(active, h);
        if (lane == static_cast<uint32_t>(__ffs(active) - 1)) local_xor ^= wxor;
    }

    if (lane == 0u && local_xor != 0ULL) {
        atomicXor(reinterpret_cast<unsigned long long *>(&out_read_xor[a]), local_xor);
    }
    if (local_hits > 0u) {
        atomicAdd(reinterpret_cast<unsigned long long *>(out_union_hits),
                  static_cast<unsigned long long>(local_hits));
    }
}
#endif

} // namespace gno::v65
'''


def emit_v65_cuda_megakernel(out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V65_CUDA_SOURCE)
    return out_path
