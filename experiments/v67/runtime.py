"""GPU-Native OS v6.7 (`GNO-CMPGE16`) Native Kernel Wrapper, Reference Oracle & SM80+/SM90+ CUDA Emitter."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

from experiments.v61.runtime import eval_pf_python_oracle

_DIR = os.path.dirname(os.path.abspath(__file__))

MODE_MAP: Dict[str, int] = {
    "v67_posix": 0,
    "v67_gt_b4": 1,
    "v67_gt_b8": 2,
    "v67_gt_b16": 3,
    "v67_gt_adapt": 4,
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
    "bucket_policy": 2,        # 0=B4, 1=B8, 2=B16 (64B SoA), 3=Adapt B4->B16
    "prefetch_mode": 0,        # CPU default: PF_OFF
    "pf_gate_pages": 64,
    "b16_ovf_thresh": 32,
    "pipe_mode": 0,            # CPU default: OFF (v6.6 H1 negative finding)
    "unique_rec_fastpath": 1,  # 1=enable unique-key compacted ckpt replay
    "cmpge_live_mode": 1,      # 0=mask+eq, 1=unsigned cmpge (single instruction)
    "flat_root_mode": 1,       # 0=root_pages[pg][off], 1=root_slab[rk]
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
        ("pipe_mode", ctypes.c_uint32),
        ("unique_rec_fastpath", ctypes.c_uint32),
        ("cmpge_live_mode", ctypes.c_uint32),
        ("flat_root_mode", ctypes.c_uint32),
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
        ("pipe_prehash_batches", ctypes.c_uint64),
        ("rec_unique_inserts", ctypes.c_uint64),
        ("rec_pf_pages", ctypes.c_uint64),
        ("cmpge_fastpath_asids", ctypes.c_uint64),
        ("flat_root_reads", ctypes.c_uint64),
    ]


def eval_cmpge16_python_oracle(n_ops: int = 9_600, regime: int = 0, seed: int = 3101) -> Dict[str, Any]:
    """Bit-identical pure-Python reference oracle (shared workload semantics with v6.0-v6.6)."""
    return eval_pf_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


class GnoV67NativeKernel:
    def __init__(self, so_override: Optional[str] = None, extra_cflags: Optional[list] = None) -> None:
        c_src = os.path.join(_DIR, "v67_kernel.c")
        headers = [
            os.path.join(_DIR, f)
            for f in ("kernel_abi_v67.h", "v67_workload_posix.h", "v67_arena_slab.h", "v67_exec_rec.h")
        ]
        so_path = so_override or os.path.join(_DIR, "libgno_v67_kernel.so")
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
        self._lib.gno_v67_run_gt_bench.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(GnoGtConfigC),
            ctypes.POINTER(GnoGtBenchResultC),
        ]
        self._lib.gno_v67_run_gt_bench.restype = ctypes.c_int
        self._lib.gno_v67_pool_shutdown.argtypes = []
        self._lib.gno_v67_pool_shutdown.restype = None

    def run_gt_bench(
        self,
        mode: str = "v67_gt_b16",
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
        rc = self._lib.gno_v67_run_gt_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(res_c),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v67_run_gt_bench returned {rc}")
        return {name: getattr(res_c, name) for name, _ in GnoGtBenchResultC._fields_}

    def close(self) -> None:
        if getattr(self, "_lib", None) is not None:
            self._lib.gno_v67_pool_shutdown()
            self._lib = None


CUDA_V67_MEGAKERNEL_SRC = r"""// GPU-Native OS v6.7 (`GNO-CMPGE16`): SM80+/SM90+ Monotonic-Generation Unsigned-Compare
// Half-Warp B16 Probe (`setp.ge.u32`), Flat 64B-Aligned Root Backing Slab (`root_pages_flat[rk]`),
// & Unique-Key Compacted Checkpoint Replay
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired A/B vs v6.6 GNO-PIPE16 / v6.5 GNO-SOA16):
//   ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,
//                 dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,
//                 smsp__thread_inst_executed_per_inst_executed.ratio
//   plus NVML clock/power/throttle validation (reject if throttle_reasons != 0).

#include <stdint.h>

#define GNO_V67_KEY_BITS 19u
#define GNO_V67_KEY_MASK ((1u << GNO_V67_KEY_BITS) - 1u)
#define GNO_V67_CAP      32768u
#define GNO_V67_FIB_MUL  2654435761u

struct __align__(64) GnoCmpge16DeviceView {
    uint32_t * __restrict__ key_gen;     // 64B-aligned, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;         // 64B-aligned, cap * 8B (256 KiB max)
    uint32_t * __restrict__ epoch_stamp; // 64B-aligned, cap * 4B (128 KiB max)
    uint32_t gen_hi;                     // gen << 19 (monotonic between zeroing events)
    uint32_t bucket_mask;                // (cap >> 4) - 1
    uint32_t bucket_shift;               // in [21, 28] for B16
};

__device__ __forceinline__ uint32_t gno_v67_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V67_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v67_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 16-lane half-warp B16 probe with monotonic-generation unsigned-compare live check:
// Because `gen` strictly increases between `key_gen` zeroing events, `slot_kg >= tbl.gen_hi`
// compiles to a single PTX `setp.ge.u32` (replacing `and.b32` + `setp.eq.u32`), and clean-miss
// reads index the contiguous 64B-aligned flat backing slab `root_pages_flat[rk]` directly.
__global__ void gno_v67_cmpge16_probe_kernel(
    GnoCmpge16DeviceView tbl,
    const uint32_t * __restrict__ req_keys,
    const uint64_t * __restrict__ root_pages_flat,
    uint64_t       * __restrict__ out_vals,
    uint32_t num_ops
) {
    const uint32_t hw_id    = (blockIdx.x * blockDim.x + threadIdx.x) >> 4u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t hw_lane  = lane & 15u;
    const uint32_t hw_shift = lane & 16u;
    const uint32_t hw_mask  = 0xFFFFu << hw_shift;

    const uint32_t batch_base = hw_id << 4u;
    if (batch_base >= num_ops) return;

    // Stage 1: 16-lane parallel batch-16 Fibonacci-High pre-hash (1 op per lane, zero recompute)
    const uint32_t my_op   = batch_base + hw_lane;
    const uint32_t my_rk   = (my_op < num_ops) ? req_keys[my_op] : 0u;
    const uint32_t my_bidx = gno_v67_fib_high(my_rk, tbl.bucket_shift);

    // Stage 2: Execute each op in the 16-op batch using pre-hashed bucket index via warp shuffle
    const uint32_t batch_len = (num_ops - batch_base < 16u) ? (num_ops - batch_base) : 16u;
    for (uint32_t k = 0u; k < batch_len; k++) {
        const uint32_t src_lane  = hw_shift + k;
        const uint32_t rk        = __shfl_sync(hw_mask, my_rk, src_lane);
        uint32_t bkt_idx         = __shfl_sync(hw_mask, my_bidx, src_lane);
        const uint32_t target_kg = tbl.gen_hi | (rk & GNO_V67_KEY_MASK);

        while (true) {
            const uint32_t base    = bkt_idx << 4u;
            const uint32_t slot_kg = __ldg(&tbl.key_gen[base + hw_lane]);
            const uint32_t hit_m   = (__ballot_sync(hw_mask, slot_kg == target_kg) >> hw_shift) & 0xFFFFu;
            if (hit_m != 0u) {
                if (hw_lane == 0u) {
                    out_vals[batch_base + k] = __ldg(&tbl.val[base + static_cast<uint32_t>(__ffs(hit_m) - 1)]);
                }
                break;
            }
            // Single PTX `setp.ge.u32` live check (replaces `and.b32` + `setp.eq.u32`)
            const uint32_t live_m = (__ballot_sync(hw_mask, slot_kg >= tbl.gen_hi) >> hw_shift) & 0xFFFFu;
            if (live_m != 0xFFFFu) {
                if (hw_lane == 0u) {
                    out_vals[batch_base + k] = __ldg(&root_pages_flat[rk]);
                }
                break;
            }
            bkt_idx = (bkt_idx + 1u) & tbl.bucket_mask;
        }
    }
}

// Unique-key compacted checkpoint replay kernel (`num_segs == 1 && dense_cnt == 0`):
// Every key in ckpt_keys[0..num_recs-1] is guaranteed unique by compaction.
// Uses single PTX `setp.ge.u32` (`slot_kg >= tbl.gen_hi`) to find first free lane and atomicCAS.
__global__ void gno_v67_unique_rec_replay_kernel(
    GnoCmpge16DeviceView tbl,
    const uint32_t * __restrict__ ckpt_keys,
    const uint64_t * __restrict__ ckpt_vals,
    uint32_t num_recs
) {
    const uint32_t hw_id    = (blockIdx.x * blockDim.x + threadIdx.x) >> 4u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t hw_lane  = lane & 15u;
    const uint32_t hw_shift = lane & 16u;
    const uint32_t hw_mask  = 0xFFFFu << hw_shift;

    const uint32_t batch_base = hw_id << 4u;
    if (batch_base >= num_recs) return;

    const uint32_t my_idx  = batch_base + hw_lane;
    const uint32_t my_rk   = (my_idx < num_recs) ? ckpt_keys[my_idx] : 0u;
    const uint64_t my_val  = (my_idx < num_recs) ? ckpt_vals[my_idx] : 0ULL;
    const uint32_t my_bidx = gno_v67_fib_high(my_rk, tbl.bucket_shift);

    const uint32_t batch_len = (num_recs - batch_base < 16u) ? (num_recs - batch_base) : 16u;
    for (uint32_t k = 0u; k < batch_len; k++) {
        const uint32_t src_lane  = hw_shift + k;
        const uint32_t rk        = __shfl_sync(hw_mask, my_rk, src_lane);
        const uint64_t val       = __shfl_sync(hw_mask, my_val, src_lane);
        uint32_t bkt_idx         = __shfl_sync(hw_mask, my_bidx, src_lane);
        const uint32_t target_kg = tbl.gen_hi | (rk & GNO_V67_KEY_MASK);

        while (true) {
            const uint32_t base    = bkt_idx << 4u;
            const uint32_t slot_kg = tbl.key_gen[base + hw_lane];
            const uint32_t live_m  = (__ballot_sync(hw_mask, slot_kg >= tbl.gen_hi) >> hw_shift) & 0xFFFFu;
            uint32_t free_m        = (~live_m) & 0xFFFFu;
            if (free_m != 0u) {
                uint32_t inserted = 0u;
                while (free_m != 0u && !inserted) {
                    const uint32_t flane = static_cast<uint32_t>(__ffs(free_m) - 1);
                    if (hw_lane == flane) {
                        uint32_t old_kg = atomicCAS(&tbl.key_gen[base + flane], slot_kg, target_kg);
                        if (old_kg == slot_kg) {
                            tbl.val[base + flane] = val;
                            inserted = 1u;
                        }
                    }
                    inserted = __shfl_sync(hw_mask, inserted, hw_shift + flane);
                    free_m &= ~(1u << flane);
                }
                if (inserted) break;
            }
            bkt_idx = (bkt_idx + 1u) & tbl.bucket_mask;
        }
    }
}
"""


def emit_v67_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_V67_MEGAKERNEL_SRC)
    return hashlib.sha256(CUDA_V67_MEGAKERNEL_SRC.encode("utf-8")).hexdigest()[:12]
