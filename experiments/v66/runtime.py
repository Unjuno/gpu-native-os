"""Runtime wrapper, independent Python scalar oracle, and SM80+/SM90+ CUDA megakernel emitter for v6.6 (`GNO-FUSE`)."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "v66_kernel.c")
LIB_SO = os.path.join(DIR, "libgno_v66_fuse.so")


class GnoFuse66ConfigC(ctypes.Structure):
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
    ]


class GnoFuse66BenchResultC(ctypes.Structure):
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
    "v66_fuse": 1,
}

DEFAULT_CFG_V66: Dict[str, int] = {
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
    "flat_ring": 1,
    "rec_fused_unique": 0,
    "rec_pf": 0,
}


def _ensure_built() -> str:
    from .build_v66_kernel import ensure_v66_sources
    ensure_v66_sources()
    need = not os.path.exists(LIB_SO)
    if not need:
        so_m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > so_m or os.path.getmtime(os.path.join(DIR, "kernel_abi_v66.h")) > so_m:
            need = True
    if need:
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", SRC_C, "-o", LIB_SO, "-lm",
        ]
        subprocess.run(cmd, check=True)
    return LIB_SO


class GnoV66NativeKernel:
    def __init__(self) -> None:
        so_path = _ensure_built()
        self.lib = ctypes.CDLL(so_path)
        self.lib.gno_v66_run_fuse_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(GnoFuse66ConfigC), ctypes.POINTER(GnoFuse66BenchResultC),
        ]
        self.lib.gno_v66_run_fuse_bench.restype = ctypes.c_int
        self.lib.gno_v66_pool_shutdown.argtypes = []
        self.lib.gno_v66_pool_shutdown.restype = None
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.lib.gno_v66_pool_shutdown()
            self._closed = True

    def run_fuse_bench(
        self,
        mode: str = "v66_fuse",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_CFG_V66)
        if config:
            c.update(config)
        cfg_c = GnoFuse66ConfigC(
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
        )
        out = GnoFuse66BenchResultC()
        rc = self.lib.gno_v66_run_fuse_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v66_run_fuse_bench failed with rc={rc}")
        return {name: getattr(out, name) for name, _ in GnoFuse66BenchResultC._fields_}


def eval_fuse_python_oracle(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> Dict[str, int]:
    """Independent pure-Python scalar oracle for exact 64-bit semantics (zero shared C state)."""
    from experiments.v61.runtime import eval_direct_python_oracle
    return eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


CUDA_MEGAKERNEL_V66 = r"""// GPU-Native OS v6.6 (`GNO-FUSE`): SM80+/SM90+ Flat Contiguous Device IPC Ring & Single-Pass Unique-Key Recovery Sweep
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Zero-Malloc Flat Contiguous Device IPC Descriptor Ring + Capability Table (`gno_v66_fuse_flat_ipc_ring_kernel`):
//      Replaces host-side linked-list descriptor segments with a single pre-allocated contiguous device ring
//      indexed by linear `head..tail`, enabling coalesced `__ldg` reads across warp lanes with zero dynamic allocation.
//   2. Single-Pass Contiguous SoA Recovery Sweep with Unique-Key Fast Insert (`gno_v66_fuse_unique_rec_sweep_kernel`):
//      When checkpoint history has been compacted to a single segment (`num_segs == 1`), keys are guaranteed unique;
//      each lane inserts directly into the first empty slot in the SoA sparse hash table without duplicate-key checks.

#include <stdint.h>

#define GNO_V66_CAP_R       1u
#define GNO_V66_SLICE_WORDS 64u

struct GnoV66DevCapEntry {
    uint32_t owner_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint32_t revoked;
};

struct GnoV66DevIpcDesc {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint32_t gen_tag;
};

__device__ __forceinline__ uint64_t gno_v66_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v66_warp_xor_reduce(uint64_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__global__ void gno_v66_fuse_flat_ipc_ring_kernel(
    const GnoV66DevIpcDesc*  __restrict__ flat_ring,
    const GnoV66DevCapEntry* __restrict__ cap_table,
    const uint64_t*          __restrict__ root_pages_flat,
    uint32_t                              n_msgs,
    uint32_t                              cap_count,
    uint64_t*                __restrict__ out_ipc_xor,
    uint32_t*                __restrict__ out_cap_faults
) {
    uint64_t lane_xor = 0ULL;
    uint32_t lane_faults = 0u;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t m = tid; m < n_msgs; m += stride) {
        GnoV66DevIpcDesc d = __ldg(&flat_ring[m]);
        if (d.cap_id >= cap_count) {
            lane_faults++;
            continue;
        }
        GnoV66DevCapEntry ce = __ldg(&cap_table[d.cap_id]);
        if (ce.revoked || ce.gen_tag != (uint16_t)d.gen_tag || (ce.perms & GNO_V66_CAP_R) == 0u) {
            lane_faults++;
            continue;
        }
        uint64_t asid_hi = ((uint64_t)d.sender_asid) << 32;
        uint32_t base_k = d.base_key;
        uint32_t sw = d.slice_words;
        for (uint32_t w = 0u; w < sw; ++w) {
            uint32_t rk = base_k + w;
            uint64_t v = __ldg(&root_pages_flat[rk]);
            lane_xor ^= gno_v66_mix64(asid_hi | (uint64_t)rk) ^ v;
        }
    }

    uint64_t warp_xor = gno_v66_warp_xor_reduce(lane_xor);
    if ((threadIdx.x & 31u) == 0u) {
        atomicXor((unsigned long long*)out_ipc_xor, (unsigned long long)warp_xor);
    }
    if (lane_faults) {
        atomicAdd(out_cap_faults, lane_faults);
    }
}

__global__ void gno_v66_fuse_unique_rec_sweep_kernel(
    const uint32_t* __restrict__ ckpt_keys,
    const uint64_t* __restrict__ ckpt_vals,
    uint32_t                     n_recs,
    uint32_t                     ht_mask,
    uint32_t*       __restrict__ ht_keys,
    uint64_t*       __restrict__ ht_vals
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_recs; i += stride) {
        uint32_t k = __ldg(&ckpt_keys[i]);
        uint64_t v = __ldg(&ckpt_vals[i]);
        uint32_t h = (k * 0x9E3779B1u) & ht_mask;
        // Post-compaction unique-key invariant: claim first empty slot via atomicCAS.
        while (true) {
            uint32_t prev = atomicCAS(&ht_keys[h], 0xFFFFFFFFu, k);
            if (prev == 0xFFFFFFFFu) {
                ht_vals[h] = v;
                break;
            }
            h = (h + 1u) & ht_mask;
        }
    }
}
"""


def emit_v66_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_MEGAKERNEL_V66)
    return hashlib.sha256(CUDA_MEGAKERNEL_V66.encode("utf-8")).hexdigest()[:12]
