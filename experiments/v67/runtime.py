"""Runtime wrapper, independent Python scalar oracle, and SM80+/SM90+ CUDA megakernel emitter for v6.7 (`GNO-INDEX`)."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "v67_kernel.c")
LIB_SO = os.path.join(DIR, "libgno_v67_index.so")


class GnoIndex67ConfigC(ctypes.Structure):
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
    ]


class GnoIndex67BenchResultC(ctypes.Structure):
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
    "v67_index": 1,
}

DEFAULT_CFG_V67: Dict[str, int] = {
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
}


def _ensure_built() -> str:
    from .build_v67_kernel import ensure_v67_sources
    ensure_v67_sources()
    need = not os.path.exists(LIB_SO)
    if not need:
        so_m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > so_m or os.path.getmtime(os.path.join(DIR, "kernel_abi_v67.h")) > so_m:
            need = True
    if need:
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", SRC_C, "-o", LIB_SO, "-lm",
        ]
        subprocess.run(cmd, check=True)
    return LIB_SO


class GnoV67NativeKernel:
    def __init__(self) -> None:
        so_path = _ensure_built()
        self.lib = ctypes.CDLL(so_path)
        self.lib.gno_v67_run_index_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(GnoIndex67ConfigC), ctypes.POINTER(GnoIndex67BenchResultC),
        ]
        self.lib.gno_v67_run_index_bench.restype = ctypes.c_int
        self.lib.gno_v67_pool_shutdown.argtypes = []
        self.lib.gno_v67_pool_shutdown.restype = None
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.lib.gno_v67_pool_shutdown()
            self._closed = True

    def run_index_bench(
        self,
        mode: str = "v67_index",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_CFG_V67)
        if config:
            c.update(config)
        cfg_c = GnoIndex67ConfigC(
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
        )
        out = GnoIndex67BenchResultC()
        rc = self.lib.gno_v67_run_index_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v67_run_index_bench failed with rc={rc}")
        return {name: getattr(out, name) for name, _ in GnoIndex67BenchResultC._fields_}


def eval_index_python_oracle(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> Dict[str, int]:
    """Independent pure-Python scalar oracle for exact 64-bit semantics (zero shared C state)."""
    from experiments.v61.runtime import eval_direct_python_oracle
    return eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


CUDA_MEGAKERNEL_V67 = r"""// GPU-Native OS v6.7 (`GNO-INDEX`): SM80+/SM90+ Per-Page Intrusive Slot Chain (`atomicExch`) for O(dirty_on_pg) Page Promotion
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitive incorporated:
//   Eliminates O(P_promoted * N_dirty) quadratic scans during copy-on-write page promotion and parent page
//   materialization by maintaining a lock-free per-page intrusive singly-linked slot chain (`pg_slot_head[1024]`
//   + `slot_next[]`) via `atomicExch`. A single threadblock materializes a 4 KiB page from `root_pages_flat`
//   and replays ONLY the dirty slots belonging to `pg` in O(dirty_on_pg) time.

#include <stdint.h>

#define GNO_V67_WORDS_PER_PAGE 512u
#define GNO_V67_KEY_MASK       ((1u << 19u) - 1u)

__device__ __forceinline__ void gno_v67_push_pg_slot(
    int32_t* __restrict__ pg_slot_head,
    int32_t* __restrict__ slot_next,
    uint32_t              pg,
    int32_t               slot
) {
    int32_t prev = atomicExch(&pg_slot_head[pg], slot);
    slot_next[slot] = prev;
}

__global__ void gno_v67_index_promote_page_kernel(
    uint32_t                     pg,
    const uint64_t* __restrict__ root_pages_flat,
    const int32_t*  __restrict__ parent_pg_head,
    const int32_t*  __restrict__ parent_slot_next,
    const uint32_t* __restrict__ parent_keys,
    const uint64_t* __restrict__ parent_vals,
    const int32_t*  __restrict__ child_pg_head,
    const int32_t*  __restrict__ child_slot_next,
    const uint32_t* __restrict__ child_keys,
    const uint64_t* __restrict__ child_vals,
    uint64_t*       __restrict__ dst_dense_page
) {
    // 1. Coalesced 4 KiB base copy across warp/block lanes
    const uint64_t* src = &root_pages_flat[(size_t)pg << 9];
    for (uint32_t w = threadIdx.x; w < GNO_V67_WORDS_PER_PAGE; w += blockDim.x) {
        dst_dense_page[w] = __ldg(&src[w]);
    }
    __syncthreads();

    // 2. O(dirty_on_pg) replay of parent dirty chain, then child dirty chain (lane 0; typically 1-16 entries)
    if (threadIdx.x == 0u) {
        if (parent_pg_head != nullptr) {
            for (int32_t s = parent_pg_head[pg]; s >= 0; s = parent_slot_next[s]) {
                uint32_t rk = parent_keys[s] & GNO_V67_KEY_MASK;
                dst_dense_page[rk & 511u] = parent_vals[s];
            }
        }
        for (int32_t s = child_pg_head[pg]; s >= 0; s = child_slot_next[s]) {
            uint32_t rk = child_keys[s] & GNO_V67_KEY_MASK;
            dst_dense_page[rk & 511u] = child_vals[s];
        }
    }
}
"""


def emit_v67_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_MEGAKERNEL_V67)
    return hashlib.sha256(CUDA_MEGAKERNEL_V67.encode("utf-8")).hexdigest()[:12]
