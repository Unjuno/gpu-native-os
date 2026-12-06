"""Runtime wrapper, independent Python scalar oracle, and SM80+/SM90+ CUDA megakernel emitter for v6.5 (`GNO-ADAPT`)."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "v65_kernel.c")
LIB_SO = os.path.join(DIR, "libgno_v65_adapt.so")


class GnoAdapt65ConfigC(ctypes.Structure):
    _fields_ = [
        ("load_factor_pct", ctypes.c_uint32),
        ("probe_step_mode", ctypes.c_uint32),
        ("filter_gran", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("skew_mult", ctypes.c_uint32),
        ("rho_thresh_pct", ctypes.c_uint32),
        ("pre_promote_rec", ctypes.c_uint32),
        ("headroom_pct", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("ipc_ring_bits", ctypes.c_uint32),
        ("rec_m4_fast", ctypes.c_uint32),
        ("scale_promote", ctypes.c_uint32),
        ("wave_simd", ctypes.c_uint32),
        ("soa_ckpt", ctypes.c_uint32),
        ("union_filter", ctypes.c_uint32),
        ("adapt_union", ctypes.c_uint32),
        ("wave_read_batch", ctypes.c_uint32),
    ]


class GnoAdapt65BenchResultC(ctypes.Structure):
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
        ("rec_pass0_skips", ctypes.c_uint64),
        ("filter_ipc_chunks_skipped", ctypes.c_uint64),
        ("filter_rec_probes_skipped", ctypes.c_uint64),
        ("rec_m4_fast_hits", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("sparse_resets", ctypes.c_uint64),
        ("gen_wraps", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
        ("adaptive_quad_selected", ctypes.c_uint64),
        ("exec_p0_alloc_calls", ctypes.c_uint64),
        ("exec_p1_alloc_calls", ctypes.c_uint64),
        ("recovery_alloc_calls", ctypes.c_uint64),
        ("ckpt_alloc_calls", ctypes.c_uint64),
        ("avx512_wave_active", ctypes.c_uint32),
        ("union_read_fast_hits", ctypes.c_uint64),
        ("union_gated_off", ctypes.c_uint64),
        ("wave_read_flushes", ctypes.c_uint64),
        ("exec_rehashes", ctypes.c_uint64),
        ("recovery_rehashes", ctypes.c_uint64),
        ("ipc_msgs_committed", ctypes.c_uint64),
        ("ipc_msgs_aborted", ctypes.c_uint64),
        ("cap_fault_cnt", ctypes.c_uint64),
        ("compactions", ctypes.c_uint64),
        ("fault_cnt", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("aborted_writes", ctypes.c_uint64),
    ]


MODE_MAP = {
    "posix_pipe_criu": 0,
    "v65_adapt": 1,
}

DEFAULT_CFG_V65: Dict[str, int] = {
    "load_factor_pct": 70,
    "probe_step_mode": 2,
    "filter_gran": 2,
    "promote_thresh": 16,
    "skew_mult": 12,
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "hash_fn": 0,
    "ipc_ring_bits": 8,
    "rec_m4_fast": 1,
    "scale_promote": 0,
    "wave_simd": 1,
    "soa_ckpt": 1,
    "union_filter": 1,
    "adapt_union": 1,
    "wave_read_batch": 0,
}


def _ensure_built() -> str:
    need = not os.path.exists(LIB_SO)
    if not need:
        so_m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > so_m or os.path.getmtime(os.path.join(DIR, "kernel_abi_v65.h")) > so_m:
            need = True
    if need:
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", SRC_C, "-o", LIB_SO, "-lm",
        ]
        subprocess.run(cmd, check=True)
    return LIB_SO


class GnoV65NativeKernel:
    def __init__(self) -> None:
        so_path = _ensure_built()
        self.lib = ctypes.CDLL(so_path)
        self.lib.gno_v65_run_adapt_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(GnoAdapt65ConfigC), ctypes.POINTER(GnoAdapt65BenchResultC),
        ]
        self.lib.gno_v65_run_adapt_bench.restype = ctypes.c_int
        self.lib.gno_v65_pool_shutdown.argtypes = []
        self.lib.gno_v65_pool_shutdown.restype = None
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.lib.gno_v65_pool_shutdown()
            self._closed = True

    def run_adapt_bench(
        self,
        mode: str = "v65_adapt",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_CFG_V65)
        if config:
            c.update(config)
        cfg_c = GnoAdapt65ConfigC(
            load_factor_pct=int(c["load_factor_pct"]),
            probe_step_mode=int(c["probe_step_mode"]),
            filter_gran=int(c["filter_gran"]),
            promote_thresh=int(c["promote_thresh"]),
            skew_mult=int(c["skew_mult"]),
            rho_thresh_pct=int(c["rho_thresh_pct"]),
            pre_promote_rec=int(c["pre_promote_rec"]),
            headroom_pct=int(c["headroom_pct"]),
            hash_fn=int(c["hash_fn"]),
            ipc_ring_bits=int(c["ipc_ring_bits"]),
            rec_m4_fast=int(c["rec_m4_fast"]),
            scale_promote=int(c["scale_promote"]),
            wave_simd=int(c["wave_simd"]),
            soa_ckpt=int(c["soa_ckpt"]),
            union_filter=int(c["union_filter"]),
            adapt_union=int(c["adapt_union"]),
            wave_read_batch=int(c["wave_read_batch"]),
        )
        out = GnoAdapt65BenchResultC()
        rc = self.lib.gno_v65_run_adapt_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v65_run_adapt_bench failed with rc={rc}")
        return {name: getattr(out, name) for name, _ in GnoAdapt65BenchResultC._fields_}


def eval_adapt_python_oracle(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> Dict[str, int]:
    """Independent pure-Python scalar oracle for exact 64-bit semantics (zero shared C state)."""
    from experiments.v61.runtime import eval_direct_python_oracle
    return eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


CUDA_MEGAKERNEL_V65 = r"""// GPU-Native OS v6.5 (`GNO-ADAPT`): SM80+/SM90+ Telemetry-Gated Shared-Memory Union Filter + Warp-Batched Read Wavefront
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Device-Side Telemetry Gate (`avg_active_pages >= 64`):
//      Skips the 8 KiB shared-memory `s_union_bm[1024]` preload and union-bitmap updates on hot/dense
//      working sets (`avg_active_pages < 64`), avoiding wasted shared-memory traffic when dense pages dominate.
//   2. Warp-Batched Exec Read Wavefront (`mix64` + `__shfl_xor_sync` tree reduction):
//      Buffers read `(key, val)` pairs per warp lane and executes `mix64` + XOR reduction across 32 lanes
//      in lockstep (mapping 1:1 to CPU AVX-512DQ 8-wide `mix64_vec8` micro-batched read flushing).

#include <stdint.h>

#define GNO_V65_NUM_PAGES   1024u
#define GNO_V65_KEY_BITS    19u
#define GNO_V65_KEY_MASK    ((1u << GNO_V65_KEY_BITS) - 1u)
#define GNO_V65_OP_WRITE    0x80000000u

__device__ __forceinline__ uint64_t gno_v65_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v65_warp_xor_reduce(uint64_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__global__ void gno_v65_adapt_exec_read_wave_kernel(
    uint64_t                     asid_hi,
    const uint32_t* __restrict__ kops,
    const uint64_t* __restrict__ union_bm_global,
    const uint64_t* __restrict__ root_pages_flat,
    uint32_t                     n_ops,
    uint32_t                     avg_active_pages,
    uint64_t*       __restrict__ out_read_xor,
    uint32_t*       __restrict__ slow_indices,
    uint32_t*       __restrict__ slow_count
) {
    __shared__ uint64_t s_union_bm[GNO_V65_NUM_PAGES];
    const int use_union = (avg_active_pages >= 64u);
    if (use_union) {
        for (uint32_t i = threadIdx.x; i < GNO_V65_NUM_PAGES; i += blockDim.x) {
            s_union_bm[i] = union_bm_global[i];
        }
        __syncthreads();
    }

    uint64_t lane_xor = 0ULL;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_ops; i += stride) {
        uint32_t kop = kops[i];
        if ((kop & GNO_V65_OP_WRITE) != 0u) continue;
        uint32_t rk = kop & GNO_V65_KEY_MASK;
        uint32_t pg = rk >> 9;
        uint32_t sec = (rk & 511u) >> 3;
        if (use_union && ((s_union_bm[pg] & (1ULL << sec)) == 0ULL)) {
            uint64_t v = __ldg(&root_pages_flat[rk]);
            lane_xor ^= gno_v65_mix64(asid_hi | (uint64_t)rk) ^ v;
        } else {
            uint32_t pos = atomicAdd(slow_count, 1u);
            slow_indices[pos] = i;
        }
    }
    uint64_t warp_xor = gno_v65_warp_xor_reduce(lane_xor);
    if ((threadIdx.x & 31u) == 0u) {
        atomicXor((unsigned long long*)out_read_xor, (unsigned long long)warp_xor);
    }
}
"""


def emit_v65_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_MEGAKERNEL_V65)
    return hashlib.sha256(CUDA_MEGAKERNEL_V65.encode("utf-8")).hexdigest()[:12]
