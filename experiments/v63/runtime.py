"""Runtime wrapper, independent Python scalar oracle, and SM80+/SM90+ CUDA megakernel emitter for v6.3 (`GNO-WAVE`)."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "v63_kernel.c")
LIB_SO = os.path.join(DIR, "libgno_v63_wave.so")


class GnoWave63ConfigC(ctypes.Structure):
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
    ]


class GnoWave63BenchResultC(ctypes.Structure):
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
    "v63_wave": 1,
}

DEFAULT_CFG_V63: Dict[str, int] = {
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
}


def _ensure_built() -> str:
    need = not os.path.exists(LIB_SO)
    if not need:
        so_m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > so_m or os.path.getmtime(os.path.join(DIR, "kernel_abi_v63.h")) > so_m:
            need = True
    if need:
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", SRC_C, "-o", LIB_SO, "-lm",
        ]
        subprocess.run(cmd, check=True)
    return LIB_SO


class GnoV63NativeKernel:
    def __init__(self) -> None:
        so_path = _ensure_built()
        self.lib = ctypes.CDLL(so_path)
        self.lib.gno_v63_run_wave_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(GnoWave63ConfigC), ctypes.POINTER(GnoWave63BenchResultC),
        ]
        self.lib.gno_v63_run_wave_bench.restype = ctypes.c_int
        self.lib.gno_v63_pool_shutdown.argtypes = []
        self.lib.gno_v63_pool_shutdown.restype = None
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.lib.gno_v63_pool_shutdown()
            self._closed = True

    def run_wave_bench(
        self,
        mode: str = "v63_wave",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_CFG_V63)
        if config:
            c.update(config)
        cfg_c = GnoWave63ConfigC(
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
        )
        out = GnoWave63BenchResultC()
        rc = self.lib.gno_v63_run_wave_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v63_run_wave_bench failed with rc={rc}")
        return {name: getattr(out, name) for name, _ in GnoWave63BenchResultC._fields_}


def eval_wave_python_oracle(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> Dict[str, int]:
    """Independent pure-Python scalar oracle for exact 64-bit semantics (zero shared C state)."""
    from experiments.v61.runtime import eval_direct_python_oracle
    return eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


CUDA_MEGAKERNEL_V63 = r"""// GPU-Native OS v6.3 (`GNO-WAVE`): SM80+/SM90+ Warp-Level Wavefront Mix64 + Flat SoA Checkpoint Arena
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Warp-Level 32-Lane SIMT `mix64` + `__shfl_xor_sync` Tree Reduction for 64-word IPC slices
//      (maps 1:1 to CPU AVX-512DQ 8-wide `mix64_vec8` wavefront emulation).
//   2. Pre-Allocated Zero-Malloc 12B/rec Flat SoA Checkpoint Arena (`uint32_t ckpt_keys[]`, `uint64_t ckpt_vals[]`):
//      eliminates device-side `malloc` and cuts Pass-0 histogram memory traffic by 4x (4B/rec vs 16B/rec AoS).
//   3. Inherited v6.2 SoA 4B `key_op` + 8B `val` op stream, flat `root_pages_flat[rk]`, and `m4` recovery fast-path.

#include <stdint.h>

#define GNO_V63_KEY_BITS 19u
#define GNO_V63_KEY_MASK ((1u << GNO_V63_KEY_BITS) - 1u)
#define GNO_V63_SLICE_WORDS 64u

__device__ __forceinline__ uint64_t gno_v63_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v63_warp_xor_reduce(uint64_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// 1 warp computes a 64-word IPC slice in 2 coalesced 256B loads + 1 warp-shuffle reduction.
__global__ void gno_v63_wave_ipc_slice64_kernel(
    uint64_t key_hi,
    uint32_t base_key,
    const uint64_t* __restrict__ src_vals,
    uint64_t*       __restrict__ out_xor
) {
    uint32_t lane = threadIdx.x & 31u;
    uint64_t v0 = gno_v63_mix64(key_hi | (uint64_t)(base_key + lane)) ^ __ldg(&src_vals[lane]);
    uint64_t v1 = gno_v63_mix64(key_hi | (uint64_t)(base_key + lane + 32u)) ^ __ldg(&src_vals[lane + 32u]);
    uint64_t acc = gno_v63_warp_xor_reduce(v0 ^ v1);
    if (lane == 0u) out_xor[blockIdx.x] = acc;
}

// Zero-malloc SoA checkpoint bump-emit (12B/rec: 4B key + 8B val)
__global__ void gno_v63_soa_ckpt_emit_kernel(
    const uint32_t* __restrict__ dirty_slots,
    const uint32_t* __restrict__ key_gen_flat,
    const uint64_t* __restrict__ val_flat,
    uint32_t                     n_dirty,
    uint32_t                     base_off,
    uint32_t*       __restrict__ ckpt_keys,
    uint64_t*       __restrict__ ckpt_vals
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_dirty) return;
    uint32_t slot = dirty_slots[idx];
    ckpt_keys[base_off + idx] = key_gen_flat[slot] & GNO_V63_KEY_MASK;
    ckpt_vals[base_off + idx] = val_flat[slot];
}
"""


def emit_v63_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_MEGAKERNEL_V63)
    return hashlib.sha256(CUDA_MEGAKERNEL_V63.encode("utf-8")).hexdigest()[:12]
