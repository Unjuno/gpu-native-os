"""GPU-Native OS v6.5 (`GNO-SOA16`) Native Kernel Wrapper, Reference Oracle & SM80+/SM90+ CUDA Emitter."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

from experiments.v61.runtime import eval_pf_python_oracle

_DIR = os.path.dirname(os.path.abspath(__file__))

MODE_MAP: Dict[str, int] = {
    "posix_pipe_criu": 0,
    "v65_gt_b4": 1,
    "v65_gt_b8": 2,
    "v65_gt_b16": 3,
    "v65_gt_adapt": 4,
}

HASH_FN_NAMES: Dict[int, str] = {
    0: "fib_low",
    1: "murmur3",
    2: "fnv1a",
    3: "fib_high",
}

DEFAULT_GT_CONFIG: Dict[str, int] = {
    "rho_thresh_pct": 150,
    "promote_thresh": 16,
    "skew_mult": 12,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "hash_fn": 3,
    "ipc_ring_bits": 8,
    "filter_gran": 2,
    "load_factor_pct": 70,
    "probe_step_mode": 2,
    "prefetch_dist": 8,
    "bucket_policy": 2,   # 0=B4, 1=B8, 2=B16 (64B SoA), 3=Adapt B4->B16
    "prefetch_mode": 0,
    "pf_gate_pages": 64,
    "b16_ovf_thresh": 32,
}


class GnoGtConfigC(ctypes.Structure):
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
        ("prefetch_dist", ctypes.c_uint32),
        ("bucket_policy", ctypes.c_uint32),
        ("prefetch_mode", ctypes.c_uint32),
        ("pf_gate_pages", ctypes.c_uint32),
        ("b16_ovf_thresh", ctypes.c_uint32),
    ]


class GnoGtBenchResultC(ctypes.Structure):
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
        ("arena_slab_bytes", ctypes.c_uint64),
        ("pages_promoted_exec", ctypes.c_uint64),
        ("pages_promoted_rec", ctypes.c_uint64),
        ("exec_rehashes", ctypes.c_uint64),
        ("recovery_rehashes", ctypes.c_uint64),
        ("ckpt_alloc_calls", ctypes.c_uint64),
        ("rec_pass0_skips", ctypes.c_uint64),
        ("filter_ipc_chunks_skipped", ctypes.c_uint64),
        ("filter_rec_probes_skipped", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("sparse_resets", ctypes.c_uint64),
        ("gen_wraps", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
        ("adaptive_quad_selected", ctypes.c_uint64),
        ("adaptive_b16_selected", ctypes.c_uint64),
        ("avx512_mix_batches", ctypes.c_uint64),
        ("exec_read_vec_batches", ctypes.c_uint64),
        ("ipc_msgs_committed", ctypes.c_uint64),
        ("ipc_msgs_aborted", ctypes.c_uint64),
        ("cap_fault_cnt", ctypes.c_uint64),
        ("compactions", ctypes.c_uint64),
        ("fault_cnt", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("aborted_writes", ctypes.c_uint64),
        ("slab_zeroed_bytes", ctypes.c_uint64),
        ("slab_hwm_max_bytes", ctypes.c_uint64),
        ("pf_gate_enabled_asids", ctypes.c_uint64),
        ("pf_gate_bypassed_asids", ctypes.c_uint64),
        ("pf_tx_bypassed", ctypes.c_uint64),
        ("rec_pf_batches", ctypes.c_uint64),
        ("hash_fn_used", ctypes.c_uint64),
        ("hash_fastpath_dispatches", ctypes.c_uint64),
        ("hash_fallback_dispatches", ctypes.c_uint64),
        ("bucket_shift_min", ctypes.c_uint64),
        ("bucket_shift_max", ctypes.c_uint64),
        ("ipc_fastpath_slices", ctypes.c_uint64),
        ("dense_free_tx_batches", ctypes.c_uint64),
        ("b16_gate_triggered", ctypes.c_uint64),
        ("b16_asids_executed", ctypes.c_uint64),
    ]


def eval_soa16_python_oracle(n_ops: int = 9_600, regime: int = 0, seed: int = 3101) -> Dict[str, Any]:
    """Bit-identical pure-Python reference oracle (shared workload semantics with v6.0-v6.4)."""
    return eval_pf_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


class GnoV65NativeKernel:
    def __init__(self, so_override: Optional[str] = None, extra_cflags: Optional[list] = None) -> None:
        c_src = os.path.join(_DIR, "v65_kernel.c")
        headers = [
            os.path.join(_DIR, f)
            for f in ("kernel_abi_v65.h", "v65_workload_posix.h", "v65_arena_slab.h", "v65_exec_rec.h")
        ]
        so_path = so_override or os.path.join(_DIR, "libgno_v65_kernel.so")
        if so_override is None:
            newest_src = max(os.path.getmtime(p) for p in [c_src] + headers)
            if not os.path.exists(so_path) or os.path.getmtime(so_path) < newest_src:
                flags = [
                    "gcc", "-O3", "-march=native", "-shared", "-fPIC",
                    "-Wall", "-Wextra", "-Werror", "-pthread",
                ]
                if extra_cflags:
                    flags.extend(extra_cflags)
                flags.extend([c_src, "-lm", "-o", so_path])
                subprocess.check_call(flags)

        self._lib = ctypes.CDLL(so_path)
        self._lib.gno_v65_run_gt_bench.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(GnoGtConfigC),
            ctypes.POINTER(GnoGtBenchResultC),
        ]
        self._lib.gno_v65_run_gt_bench.restype = ctypes.c_int
        self._lib.gno_v65_pool_shutdown.argtypes = []
        self._lib.gno_v65_pool_shutdown.restype = None

    def run_gt_bench(
        self,
        mode: str = "v65_gt_adapt",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3101,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        merged = dict(DEFAULT_GT_CONFIG)
        if config:
            merged.update(config)
        cfg_c = GnoGtConfigC(**{k: int(merged[k]) for k, _ in GnoGtConfigC._fields_})
        res_c = GnoGtBenchResultC()
        rc = self._lib.gno_v65_run_gt_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(res_c),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v65_run_gt_bench returned {rc}")
        return {name: getattr(res_c, name) for name, _ in GnoGtBenchResultC._fields_}

    def close(self) -> None:
        if getattr(self, "_lib", None) is not None:
            self._lib.gno_v65_pool_shutdown()
            self._lib = None


CUDA_V65_MEGAKERNEL_SRC = r"""// GPU-Native OS v6.5 (`GNO-SOA16`): SM80+/SM90+ Split-SoA 16-Way Half-Warp Coalesced Probe & IPC Kernel
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired A/B vs v6.4 AoS Bucket8):
//   ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,
//                 dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,
//                 smsp__thread_inst_executed_per_inst_executed.ratio
//   plus NVML clock/power/throttle validation (reject if throttle_reasons != 0).

#include <stdint.h>

#define GNO_V65_KEY_BITS 19u
#define GNO_V65_KEY_MASK ((1u << GNO_V65_KEY_BITS) - 1u)
#define GNO_V65_CAP      32768u
#define GNO_V65_FIB_MUL  2654435761u

struct __align__(64) GnoSoa16DeviceView {
    uint32_t * __restrict__ key_gen;     // 64B-aligned, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;         // 64B-aligned, cap * 8B (256 KiB max)
    uint32_t * __restrict__ epoch_stamp; // 64B-aligned, cap * 4B (128 KiB max)
    uint32_t gen_hi;                     // gen << 19
    uint32_t bucket_mask;                // (cap >> 4) - 1
    uint32_t bucket_shift;               // in [21, 28] for B16
};

__device__ __forceinline__ uint32_t gno_v65_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V65_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v65_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 16-lane half-warp coalesced B16 probe: 1 x 64B transaction (2 x 32B sectors), zero val/epoch traffic on miss
__global__ void gno_v65_soa16_probe_kernel(
    GnoSoa16DeviceView tbl,
    const uint32_t * __restrict__ req_keys,
    const uint64_t * __restrict__ root_pages_flat,
    uint64_t       * __restrict__ out_vals,
    uint32_t num_ops
) {
    const uint32_t tid      = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t op_id    = tid >> 4u;
    if (op_id >= num_ops) return;

    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t hw_lane  = lane & 15u;
    const uint32_t hw_shift = lane & 16u;
    const uint32_t hw_mask  = 0xFFFFu << hw_shift;

    const uint32_t rk        = req_keys[op_id];
    const uint32_t target_kg = tbl.gen_hi | (rk & GNO_V65_KEY_MASK);
    uint32_t bkt_idx         = gno_v65_fib_high(rk, tbl.bucket_shift);

    while (true) {
        const uint32_t base    = bkt_idx << 4u;
        const uint32_t slot_kg = __ldg(&tbl.key_gen[base + hw_lane]);
        const uint32_t hit_m   = (__ballot_sync(hw_mask, slot_kg == target_kg) >> hw_shift) & 0xFFFFu;
        if (hit_m != 0u) {
            if (hw_lane == 0u) {
                out_vals[op_id] = __ldg(&tbl.val[base + static_cast<uint32_t>(__ffs(hit_m) - 1)]);
            }
            return;
        }
        const uint32_t live_m = (__ballot_sync(hw_mask, (slot_kg & ~GNO_V65_KEY_MASK) == tbl.gen_hi) >> hw_shift) & 0xFFFFu;
        if (live_m != 0xFFFFu) {
            if (hw_lane == 0u) {
                out_vals[op_id] = __ldg(&root_pages_flat[rk]);
            }
            return;
        }
        bkt_idx = (bkt_idx + 1u) & tbl.bucket_mask;
    }
}
"""


def emit_v65_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_V65_MEGAKERNEL_SRC)
    return hashlib.sha256(CUDA_V65_MEGAKERNEL_SRC.encode("utf-8")).hexdigest()[:12]
