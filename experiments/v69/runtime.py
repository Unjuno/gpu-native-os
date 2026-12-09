"""Runtime wrapper, independent Python scalar oracle, and SM80+/SM90+ CUDA megakernel emitter for v6.9 (`GNO-COMPACT`)."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "v69_kernel.c")
LIB_SO = os.path.join(DIR, "libgno_v69_compact.so")


class GnoCompact69ConfigC(ctypes.Structure):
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
        ("hot_dense_fast", ctypes.c_uint32),
    ]


class GnoCompact69BenchResultC(ctypes.Structure):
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
    "v69_compact": 1,
}

DEFAULT_CFG_V69: Dict[str, int] = {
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
    "rec_wave8": 1,
    "hot_dense_fast": 0,
}


def _ensure_built() -> str:
    from .build_v69_kernel import ensure_v69_sources
    ensure_v69_sources()
    need = not os.path.exists(LIB_SO)
    if not need:
        so_m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > so_m or os.path.getmtime(os.path.join(DIR, "kernel_abi_v69.h")) > so_m:
            need = True
    if need:
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", SRC_C, "-o", LIB_SO, "-lm",
        ]
        subprocess.run(cmd, check=True)
    return LIB_SO


class GnoV69NativeKernel:
    def __init__(self) -> None:
        so_path = _ensure_built()
        self.lib = ctypes.CDLL(so_path)
        self.lib.gno_v69_run_compact_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(GnoCompact69ConfigC), ctypes.POINTER(GnoCompact69BenchResultC),
        ]
        self.lib.gno_v69_run_compact_bench.restype = ctypes.c_int
        self.lib.gno_v69_pool_shutdown.argtypes = []
        self.lib.gno_v69_pool_shutdown.restype = None
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.lib.gno_v69_pool_shutdown()
            self._closed = True

    def run_compact_bench(
        self,
        mode: str = "v69_compact",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_CFG_V69)
        if config:
            c.update(config)
        cfg_c = GnoCompact69ConfigC(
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
            hot_dense_fast=int(c["hot_dense_fast"]),
        )
        out = GnoCompact69BenchResultC()
        rc = self.lib.gno_v69_run_compact_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v69_run_compact_bench failed with rc={rc}")
        return {name: getattr(out, name) for name, _ in GnoCompact69BenchResultC._fields_}


def eval_compact_python_oracle(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> Dict[str, int]:
    """Independent pure-Python scalar oracle for exact 64-bit semantics (zero shared C state)."""
    from experiments.v61.runtime import eval_direct_python_oracle
    return eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


CUDA_MEGAKERNEL_V69 = r"""// GPU-Native OS v6.9 (`GNO-COMPACT`): SM80+/SM90+ Single-Indirection Dense-Index Write Path
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitive incorporated:
//   Replaces the 8 KiB `dense_val_ptr[1024]` pointer table with a 2-byte `uint16_t dense_idx_p1`
//   already co-located in `ExecMeta` (2 KiB shared-memory footprint instead of 8 KiB), computing both
//   `dense_vals[(idx << 9) | off]` and `dense_bms[idx]` via 1-cycle shift-add with zero extra global/shared load.

#include <stdint.h>

#define GNO_V69_NUM_PAGES 1024u

struct GnoV69ExecMeta {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

__global__ void gno_v69_compact_dense_write_kernel(
    const uint32_t*       __restrict__ write_keys,
    const uint64_t*       __restrict__ write_vals,
    uint32_t                           n_writes,
    const GnoV69ExecMeta* __restrict__ emeta_global,
    uint64_t*             __restrict__ dense_vals_pool,
    uint64_t*             __restrict__ dense_epoch_bm,
    uint32_t*             __restrict__ sparse_overflow_idx,
    uint32_t*             __restrict__ sparse_overflow_cnt
) {
    __shared__ uint16_t s_dense_idx_p1[GNO_V69_NUM_PAGES];
    for (uint32_t p = threadIdx.x; p < GNO_V69_NUM_PAGES; p += blockDim.x) {
        s_dense_idx_p1[p] = emeta_global[p].dense_idx_p1;
    }
    __syncthreads();

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_writes; i += stride) {
        uint32_t rk = write_keys[i];
        uint32_t pg = rk >> 9;
        uint32_t idx_p1 = (uint32_t)s_dense_idx_p1[pg];
        if (idx_p1 != 0u) {
            uint32_t idx = idx_p1 - 1u;
            uint32_t off = rk & 511u;
            dense_vals_pool[((size_t)idx << 9) | off] = write_vals[i];
            atomicOr((unsigned long long*)&dense_epoch_bm[(idx << 3) | (off >> 6)], 1ULL << (off & 63u));
        } else {
            uint32_t pos = atomicAdd(sparse_overflow_cnt, 1u);
            sparse_overflow_idx[pos] = i;
        }
    }
}
"""


def emit_v69_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_MEGAKERNEL_V69)
    return hashlib.sha256(CUDA_MEGAKERNEL_V69.encode("utf-8")).hexdigest()[:12]
