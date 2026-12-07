"""Runtime wrapper, independent Python scalar oracle, and SM80+/SM90+ CUDA megakernel emitter for v6.8 (`GNO-GATE`)."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "v68_kernel.c")
LIB_SO = os.path.join(DIR, "libgno_v68_gate.so")


class GnoGate68ConfigC(ctypes.Structure):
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
        ("flat_ring", ctypes.c_uint32),
        ("rec_fused_unique", ctypes.c_uint32),
        ("rec_pf", ctypes.c_uint32),
        ("pg_slot_idx", ctypes.c_uint32),
        ("adapt_pg_idx", ctypes.c_uint32),
        ("rec_wave8", ctypes.c_uint32),
    ]


class GnoGate68BenchResultC(ctypes.Structure):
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
        ("ipc_alloc_calls", ctypes.c_uint64),
        ("rec_unique_inserts", ctypes.c_uint64),
        ("promo_slots_scanned", ctypes.c_uint64),
        ("pg_idx_gated_off", ctypes.c_uint64),
        ("rec_wave8_pairs", ctypes.c_uint64),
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
    "v68_gate": 1,
}

DEFAULT_CFG_V68: Dict[str, int] = {
    "load_factor_pct": 70,
    "probe_step_mode": 2,
    "filter_gran": 2,
    "promote_thresh": 16,
    "skew_mult": 12,
    "rho_thresh_pct": 150,
    "pre_promote_rec": 0,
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
    "flat_ring": 1,
    "rec_fused_unique": 0,
    "rec_pf": 0,
    "pg_slot_idx": 1,
    "adapt_pg_idx": 1,
    "rec_wave8": 0,
}


def _ensure_built() -> str:
    from .build_v68_kernel import ensure_v68_sources
    ensure_v68_sources()
    need = not os.path.exists(LIB_SO)
    if not need:
        so_m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > so_m or os.path.getmtime(os.path.join(DIR, "kernel_abi_v68.h")) > so_m:
            need = True
    if need:
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", SRC_C, "-o", LIB_SO, "-lm",
        ]
        subprocess.run(cmd, check=True)
    return LIB_SO


class GnoV68NativeKernel:
    def __init__(self) -> None:
        so_path = _ensure_built()
        self.lib = ctypes.CDLL(so_path)
        self.lib.gno_v68_run_gate_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(GnoGate68ConfigC), ctypes.POINTER(GnoGate68BenchResultC),
        ]
        self.lib.gno_v68_run_gate_bench.restype = ctypes.c_int
        self.lib.gno_v68_pool_shutdown.argtypes = []
        self.lib.gno_v68_pool_shutdown.restype = None
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.lib.gno_v68_pool_shutdown()
            self._closed = True

    def run_gate_bench(
        self,
        mode: str = "v68_gate",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_CFG_V68)
        if config:
            c.update(config)
        cfg_c = GnoGate68ConfigC(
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
            flat_ring=int(c["flat_ring"]),
            rec_fused_unique=int(c["rec_fused_unique"]),
            rec_pf=int(c["rec_pf"]),
            pg_slot_idx=int(c["pg_slot_idx"]),
            adapt_pg_idx=int(c["adapt_pg_idx"]),
            rec_wave8=int(c["rec_wave8"]),
        )
        out = GnoGate68BenchResultC()
        rc = self.lib.gno_v68_run_gate_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v68_run_gate_bench failed with rc={rc}")
        return {name: getattr(out, name) for name, _ in GnoGate68BenchResultC._fields_}


def eval_gate_python_oracle(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> Dict[str, int]:
    """Independent pure-Python scalar oracle for exact 64-bit semantics (zero shared C state)."""
    from experiments.v61.runtime import eval_direct_python_oracle
    return eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


CUDA_MEGAKERNEL_V68 = r"""// GPU-Native OS v6.8 (`GNO-GATE`): SM80+/SM90+ 32-Lane Warp-Coalesced Clean-Page Recovery Wavefront
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitive incorporated:
//   Maps 8 consecutive clean/dense/m4-fast pages (4 deterministic samples/page = 32 words) onto a single
//   32-lane GPU warp: each lane computes one `(key, __ldg(val))` mix64 + XOR and reduces across all 32 lanes
//   with a single `__shfl_xor_sync` tree reduction (mirroring CPU 8-wide 512-bit AVX-512DQ `rec_wave8`).

#include <stdint.h>

__device__ __forceinline__ uint64_t gno_v68_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v68_warp_xor_reduce(uint64_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__global__ void gno_v68_gate_rec_clean_warp_kernel(
    uint32_t                     asid,
    const uint32_t* __restrict__ clean_pages,
    uint32_t                     n_clean_pages,
    const uint64_t* __restrict__ root_pages_flat,
    uint64_t*       __restrict__ out_rec_xor
) {
    uint64_t a_hi = ((uint64_t)asid) << 32;
    uint64_t lane_xor = 0ULL;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t total_samples = n_clean_pages << 2;

    for (uint32_t idx = tid; idx < total_samples; idx += stride) {
        uint32_t p = clean_pages[idx >> 2];
        uint32_t s = idx & 3u;
        uint32_t off = (p * 37u + s * 113u + asid * 17u) & 511u;
        uint32_t rk = (p << 9) | off;
        uint64_t v = __ldg(&root_pages_flat[rk]);
        lane_xor ^= gno_v68_mix64(a_hi | (uint64_t)rk) ^ v;
    }

    uint64_t warp_xor = gno_v68_warp_xor_reduce(lane_xor);
    if ((threadIdx.x & 31u) == 0u) {
        atomicXor((unsigned long long*)out_rec_xor, (unsigned long long)warp_xor);
    }
}
"""


def emit_v68_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_MEGAKERNEL_V68)
    return hashlib.sha256(CUDA_MEGAKERNEL_V68.encode("utf-8")).hexdigest()[:12]
