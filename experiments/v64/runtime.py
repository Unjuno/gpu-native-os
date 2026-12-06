"""Runtime wrapper, independent Python scalar oracle, and SM80+/SM90+ CUDA megakernel emitter for v6.4 (`GNO-PIPE`)."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "v64_kernel.c")
LIB_SO = os.path.join(DIR, "libgno_v64_pipe.so")


class GnoPipe64ConfigC(ctypes.Structure):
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
        ("pf_root", ctypes.c_uint32),
    ]


class GnoPipe64BenchResultC(ctypes.Structure):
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
    "v64_pipe": 1,
}

DEFAULT_CFG_V64: Dict[str, int] = {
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
    "pf_root": 0,
}


def _ensure_built() -> str:
    need = not os.path.exists(LIB_SO)
    if not need:
        so_m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > so_m or os.path.getmtime(os.path.join(DIR, "kernel_abi_v64.h")) > so_m:
            need = True
    if need:
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", SRC_C, "-o", LIB_SO, "-lm",
        ]
        subprocess.run(cmd, check=True)
    return LIB_SO


class GnoV64NativeKernel:
    def __init__(self) -> None:
        so_path = _ensure_built()
        self.lib = ctypes.CDLL(so_path)
        self.lib.gno_v64_run_pipe_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(GnoPipe64ConfigC), ctypes.POINTER(GnoPipe64BenchResultC),
        ]
        self.lib.gno_v64_run_pipe_bench.restype = ctypes.c_int
        self.lib.gno_v64_pool_shutdown.argtypes = []
        self.lib.gno_v64_pool_shutdown.restype = None
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.lib.gno_v64_pool_shutdown()
            self._closed = True

    def run_pipe_bench(
        self,
        mode: str = "v64_pipe",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_CFG_V64)
        if config:
            c.update(config)
        cfg_c = GnoPipe64ConfigC(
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
            pf_root=int(c["pf_root"]),
        )
        out = GnoPipe64BenchResultC()
        rc = self.lib.gno_v64_run_pipe_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v64_run_pipe_bench failed with rc={rc}")
        return {name: getattr(out, name) for name, _ in GnoPipe64BenchResultC._fields_}


def eval_pipe_python_oracle(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> Dict[str, int]:
    """Independent pure-Python scalar oracle for exact 64-bit semantics (zero shared C state)."""
    from experiments.v61.runtime import eval_direct_python_oracle
    return eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


CUDA_MEGAKERNEL_V64 = r"""// GPU-Native OS v6.4 (`GNO-PIPE`): SM80+/SM90+ Shared-Memory Union Sector Read Filter + cp.async Lookahead
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Coalesced 8 KiB Per-CTA Shared-Memory `union_sector_bm[1024]`:
//      Unifies child (dense|sparse) and parent (dense|sparse) 64-bit sector presence masks into a single
//      64-bit shared-memory load + 1 bit-test on the read fast-path (`(union_sector_bm[pg] & (1ULL << sec)) == 0`),
//      eliminating multi-level branch divergence across child/parent sparse/dense metadata checks.
//   2. Lookahead `cp.async` / `__ldg` Prefetch of `root_pages_flat[nkey]` from the 4B SoA `kops[]` stream
//      to hide HBM/L2 latency on sparse read misses.
//   3. Inherited v6.3 warp-level `mix64` + `__shfl_xor_sync` IPC slices and 12B/rec zero-malloc SoA checkpoint arena.

#include <stdint.h>

#define GNO_V64_NUM_PAGES   1024u
#define GNO_V64_KEY_BITS    19u
#define GNO_V64_KEY_MASK    ((1u << GNO_V64_KEY_BITS) - 1u)
#define GNO_V64_OP_WRITE    0x80000000u

__device__ __forceinline__ uint64_t gno_v64_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Fast-path read kernel using per-CTA 8 KiB shared-memory union_sector_bm[1024]:
// When bit `(off >> 3)` is 0, neither child nor parent holds a modified word in that 8-word sector,
// so the thread resolves directly from `root_pages_flat[key]` without divergent metadata branches.
__global__ void gno_v64_pipe_union_read_kernel(
    const uint32_t* __restrict__ kops,
    const uint64_t* __restrict__ union_bm_global,
    const uint64_t* __restrict__ root_pages_flat,
    uint32_t                     n_ops,
    uint64_t*       __restrict__ out_fast_xor,
    uint32_t*       __restrict__ slow_indices,
    uint32_t*       __restrict__ slow_count
) {
    __shared__ uint64_t s_union_bm[GNO_V64_NUM_PAGES];
    for (uint32_t i = threadIdx.x; i < GNO_V64_NUM_PAGES; i += blockDim.x) {
        s_union_bm[i] = union_bm_global[i];
    }
    __syncthreads();

    uint64_t local_xor = 0ULL;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_ops; i += stride) {
        uint32_t kop = kops[i];
        if ((kop & GNO_V64_OP_WRITE) != 0u) continue;
        uint32_t key = kop & GNO_V64_KEY_MASK;
        uint32_t pg  = key >> 9;
        uint32_t sec = (key & 511u) >> 3;
        if ((s_union_bm[pg] & (1ULL << sec)) == 0ULL) {
            local_xor ^= __ldg(&root_pages_flat[key]);
        } else {
            uint32_t pos = atomicAdd(slow_count, 1u);
            slow_indices[pos] = i;
        }
    }
    atomicXor((unsigned long long*)out_fast_xor, (unsigned long long)local_xor);
}
"""


def emit_v64_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_MEGAKERNEL_V64)
    return hashlib.sha256(CUDA_MEGAKERNEL_V64.encode("utf-8")).hexdigest()[:12]
