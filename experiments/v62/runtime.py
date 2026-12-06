"""Runtime wrapper, independent Python scalar oracle, and SM70+/SM90+ CUDA megakernel emitter for v6.2 (`GNO-STREAM`)."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "v62_kernel.c")
LIB_SO = os.path.join(DIR, "libgno_v62_stream.so")


class GnoStr62ConfigC(ctypes.Structure):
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
    ]


class GnoStr62BenchResultC(ctypes.Structure):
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
    "v62_stream": 1,
}

DEFAULT_CFG_V62: Dict[str, int] = {
    "load_factor_pct": 80,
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
}


def _ensure_built() -> str:
    need = not os.path.exists(LIB_SO)
    if not need:
        so_m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > so_m or os.path.getmtime(os.path.join(DIR, "kernel_abi_v62.h")) > so_m:
            need = True
    if need:
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", SRC_C, "-o", LIB_SO, "-lm",
        ]
        subprocess.run(cmd, check=True)
    return LIB_SO


class GnoV62NativeKernel:
    def __init__(self) -> None:
        so_path = _ensure_built()
        self.lib = ctypes.CDLL(so_path)
        self.lib.gno_v62_run_stream_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(GnoStr62ConfigC), ctypes.POINTER(GnoStr62BenchResultC),
        ]
        self.lib.gno_v62_run_stream_bench.restype = ctypes.c_int
        self.lib.gno_v62_pool_shutdown.argtypes = []
        self.lib.gno_v62_pool_shutdown.restype = None
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.lib.gno_v62_pool_shutdown()
            self._closed = True

    def run_stream_bench(
        self,
        mode: str = "v62_stream",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_CFG_V62)
        if config:
            c.update(config)
        cfg_c = GnoStr62ConfigC(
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
        )
        out = GnoStr62BenchResultC()
        rc = self.lib.gno_v62_run_stream_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v62_run_stream_bench failed with rc={rc}")
        return {name: getattr(out, name) for name, _ in GnoStr62BenchResultC._fields_}


def eval_stream_python_oracle(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> Dict[str, int]:
    """Independent pure-Python scalar oracle for exact 64-bit semantics (zero shared C state)."""
    from experiments.v61.runtime import eval_direct_python_oracle
    return eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


CUDA_MEGAKERNEL_V62 = r"""// GPU-Native OS v6.2 (`GNO-STREAM`): SM70+/SM90+ SoA Flat-Stream + 4-Sample m4 Recovery Megakernel
// NOTE: Compiled & profiled on physical SM70+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Coalesced SoA Instruction Stream (`uint32_t key_op[]` + `uint64_t val[]`):
//      Read ops fetch only 4B/thread (128B warp transaction) instead of 24B AoS structs.
//   2. Flat 2 MiB-Aligned `root_pages_flat[rk]`: zero page-pointer indirection.
//   3. Zero-`imul` Power-of-2 SoA Dense Pool (`dense_vals_flat[(di-1) << 9 | off]` + 128B `DenseBm62`).
//   4. 4-Sample Sector-Mask (`m4`) ILP4 Recovery Fast-Path: skips sparse probes when all 4 sample sectors are clean.

#include <stdint.h>

#define GNO_V62_KEY_BITS 19u
#define GNO_V62_KEY_MASK ((1u << GNO_V62_KEY_BITS) - 1u)
#define GNO_V62_OP_WRITE_BIT 0x80000000u

struct __align__(8) ExecMeta62 {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

struct __align__(128) DenseBm62 {
    uint32_t dirty_bm[16];
    uint32_t epoch_bm[16];
};

struct __align__(32) KeyBucket8_62 {
    uint32_t key_gen[8];
};

struct __align__(64) ValBucket8_62 {
    uint64_t val[8];
};

__device__ __forceinline__ uint64_t gno_v62_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v62_rec_page_samples_ilp4(
    uint32_t a, uint32_t p, const uint64_t* __restrict__ vals
) {
    uint64_t hi = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (o0 + 113u) & 511u;
    uint32_t o2 = (o0 + 226u) & 511u;
    uint32_t o3 = (o0 + 339u) & 511u;
    uint64_t r0 = gno_v62_mix64(hi | o0) ^ __ldg(&vals[o0]);
    uint64_t r1 = gno_v62_mix64(hi | o1) ^ __ldg(&vals[o1]);
    uint64_t r2 = gno_v62_mix64(hi | o2) ^ __ldg(&vals[o2]);
    uint64_t r3 = gno_v62_mix64(hi | o3) ^ __ldg(&vals[o3]);
    return (r0 ^ r1) ^ (r2 ^ r3);
}

__global__ void gno_v62_stream_m4_recover_kernel(
    uint32_t asid,
    const uint64_t* __restrict__ arena_sector_bm,
    const uint64_t* __restrict__ parent_sector_bm,
    const uint64_t* __restrict__ root_pages_flat,
    uint64_t*       __restrict__ out_page_xor,
    uint32_t*       __restrict__ out_slow_flags
) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= 1024u) return;
    uint32_t o0 = (p * 37u + asid * 17u) & 511u;
    uint32_t o1 = (o0 + 113u) & 511u;
    uint32_t o2 = (o0 + 226u) & 511u;
    uint32_t o3 = (o0 + 339u) & 511u;
    uint64_t m4 = (1ULL << (o0 >> 3)) | (1ULL << (o1 >> 3))
                | (1ULL << (o2 >> 3)) | (1ULL << (o3 >> 3));
    uint64_t bm = __ldg(&arena_sector_bm[p]) | __ldg(&parent_sector_bm[p]);
    if ((bm & m4) == 0ULL) {
        out_page_xor[p] = gno_v62_rec_page_samples_ilp4(asid, p, &root_pages_flat[(size_t)p << 9]);
        out_slow_flags[p] = 0u;
    } else {
        out_page_xor[p] = 0ULL;
        out_slow_flags[p] = 1u;
    }
}
"""


def emit_v62_cuda_megakernel(path: str) -> str:
    with open(path, "w", encoding="utf-8") as f:
        f.write(CUDA_MEGAKERNEL_V62)
    return hashlib.sha256(CUDA_MEGAKERNEL_V62.encode("utf-8")).hexdigest()[:12]
