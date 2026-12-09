"""Runtime wrapper, independent Python scalar oracle, and SM80+/SM90+ CUDA warp R/W-split megakernel emitter for v7.1 (`GNO-SPLIT`)."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "v71_kernel.c")
LIB_SO = os.path.join(DIR, "libgno_v71_split.so")


class GnoSplit71ConfigC(ctypes.Structure):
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
        ("avx512_cmpge_probe", ctypes.c_uint32),
        ("tx_lookahead_pf", ctypes.c_uint32),
        ("ro_sparse_pf", ctypes.c_uint32),
        ("rw_batch_split", ctypes.c_uint32),
    ]


class GnoSplit71BenchResultC(ctypes.Structure):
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
        ("avx512_cmpge_active", ctypes.c_uint32),
        ("rw_split_vec8_reads", ctypes.c_uint64),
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
    "v71_split": 1,
}

DEFAULT_CFG_V71: Dict[str, int] = {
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
    "avx512_cmpge_probe": 1,
    "tx_lookahead_pf": 0,
    "ro_sparse_pf": 1,
    "rw_batch_split": 0,
}


def _ensure_built() -> str:
    from .build_v71_kernel import ensure_v71_sources
    ensure_v71_sources()
    need = not os.path.exists(LIB_SO)
    if not need:
        so_m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > so_m or os.path.getmtime(os.path.join(DIR, "kernel_abi_v71.h")) > so_m:
            need = True
    if need:
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", SRC_C, "-o", LIB_SO, "-lm",
        ]
        subprocess.run(cmd, check=True)
    return LIB_SO


class GnoV71NativeKernel:
    def __init__(self) -> None:
        so_path = _ensure_built()
        self.lib = ctypes.CDLL(so_path)
        self.lib.gno_v71_run_split_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(GnoSplit71ConfigC), ctypes.POINTER(GnoSplit71BenchResultC),
        ]
        self.lib.gno_v71_run_split_bench.restype = ctypes.c_int
        self.lib.gno_v71_pool_shutdown.argtypes = []
        self.lib.gno_v71_pool_shutdown.restype = None
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.lib.gno_v71_pool_shutdown()
            self._closed = True

    def run_split_bench(
        self,
        mode: str = "v71_split",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_CFG_V71)
        if config:
            c.update(config)
        cfg_c = GnoSplit71ConfigC(**{k: int(c[k]) for k, _ in GnoSplit71ConfigC._fields_})
        out = GnoSplit71BenchResultC()
        rc = self.lib.gno_v71_run_split_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v71_run_split_bench failed with rc={rc}")
        return {name: getattr(out, name) for name, _ in GnoSplit71BenchResultC._fields_}


def eval_split_python_oracle(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> Dict[str, int]:
    from experiments.v61.runtime import eval_direct_python_oracle
    return eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


CUDA_MEGAKERNEL_V71 = r"""// GPU-Native OS v7.1 (`GNO-SPLIT`): SM80+/SM90+ Warp-Ballot Hazard-Free R/W Stream Separation Kernel
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitive:
//   Eliminates warp divergence between interleaved read and write operations inside a 32-op warp TX batch
//   by using `__match_any_sync` / `__ballot_sync` to detect intra-warp RAW hazards in 1 warp instruction,
//   hoisting all hazard-free clean union reads into a single divergence-free coalesced gather + warp XOR reduction.

#include <stdint.h>

#define GNO_V71_KEY_MASK ((1u << 19u) - 1u)
#define GNO_V71_WRITE_BIT 0x80000000u

__device__ __forceinline__ uint64_t gno_v71_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__global__ void gno_v71_warp_rw_split_clean_reads(
    const uint32_t * __restrict__ kops,
    const uint64_t * __restrict__ root_pages_flat,
    const uint64_t * __restrict__ union_sector_bm,
    uint32_t asid,
    uint32_t n_ops,
    uint64_t * __restrict__ out_clean_xor,
    uint32_t * __restrict__ out_rem_mask
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t batch_idx = blockIdx.x;
    const uint32_t i = (batch_idx << 5u) + lane;
    const uint32_t active = __ballot_sync(0xFFFFFFFFu, i < n_ops);
    if (i >= n_ops) return;

    const uint32_t kop = kops[i];
    const uint32_t rk = kop & GNO_V71_KEY_MASK;
    const bool is_w = (kop & GNO_V71_WRITE_BIT) != 0u;

    const uint32_t w_mask = __ballot_sync(active, is_w);
    const uint32_t same_key_mask = __match_any_sync(active, rk);
    const uint32_t earlier_mask = (1u << lane) - 1u;
    const bool raw_haz = (!is_w) && ((same_key_mask & w_mask & earlier_mask) != 0u);
    const bool clean_union = (!is_w) && (!raw_haz) &&
                             ((union_sector_bm[rk >> 9u] & (1ULL << ((rk & 511u) >> 3u))) == 0ULL);

    uint64_t rx = 0ULL;
    if (clean_union) {
        const uint64_t a_hi = ((uint64_t)asid) << 32u;
        rx = gno_v71_mix64(a_hi | (uint64_t)rk) ^ root_pages_flat[rk];
    }
    for (int off = 16; off > 0; off >>= 1) {
        rx ^= __shfl_xor_sync(active, rx, off);
    }
    const uint32_t rem_mask = __ballot_sync(active, !clean_union);
    if (lane == 0u) {
        atomicXor((unsigned long long *)out_clean_xor, (unsigned long long)rx);
        out_rem_mask[batch_idx] = rem_mask;
    }
}
"""


def emit_v71_cuda_megakernel(out_path: Optional[str] = None) -> Dict[str, Any]:
    path = out_path or os.path.join(DIR, "gno_v71_rw_split_megakernel.cu")
    with open(path, "w", encoding="utf-8") as f:
        f.write(CUDA_MEGAKERNEL_V71)
    digest = hashlib.sha256(CUDA_MEGAKERNEL_V71.encode("utf-8")).hexdigest()[:12]
    return {
        "cuda_path": path,
        "sha256_12": digest,
        "lines": len(CUDA_MEGAKERNEL_V71.splitlines()),
        "physical_gpu_ready": False,
    }
