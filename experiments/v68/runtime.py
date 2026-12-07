"""GPU-Native OS v6.8 (`GNO-PACK16`) Native Kernel Wrapper, Reference Oracle & SM80+/SM90+ CUDA Emitter."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

from experiments.v61.runtime import eval_pf_python_oracle

_DIR = os.path.dirname(os.path.abspath(__file__))

MODE_MAP: Dict[str, int] = {
    "v68_posix": 0,
    "v68_gt_b4": 1,
    "v68_gt_b8": 2,
    "v68_gt_b16": 3,
    "v68_gt_adapt": 4,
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
    "pipe_mode": 0,            # CPU default: OFF
    "unique_rec_fastpath": 1,  # 1=enable unique-key compacted ckpt replay
    "cmpge_live_mode": 1,      # 0=mask+eq, 1=unsigned cmpge (single instruction)
    "flat_root_mode": 1,       # 0=root_pages[pg][off], 1=root_slab[rk]
    "parent_df_spec_mode": 1,  # 0=runtime parent dense_cnt, 1=specialized parent_no_dense
    "rec_batch16_mode": 1,     # 0=v6.7 replay, 1=all-seg rev-order batch16 + m4 fast-skip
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
        ("parent_df_spec_mode", ctypes.c_uint32),
        ("rec_batch16_mode", ctypes.c_uint32),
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
        ("parent_df_spec_asids", ctypes.c_uint64),
        ("rec_batch16_multiseg_batches", ctypes.c_uint64),
        ("rec_rev_hit_skips", ctypes.c_uint64),
        ("rec_ver_m4_fast_skips", ctypes.c_uint64),
    ]


def eval_pack16_python_oracle(n_ops: int = 9_600, regime: int = 0, seed: int = 3101) -> Dict[str, Any]:
    """Bit-identical pure-Python reference oracle (shared workload semantics with v6.0-v6.7)."""
    return eval_pf_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


class GnoV68NativeKernel:
    def __init__(self, so_override: Optional[str] = None, extra_cflags: Optional[list] = None) -> None:
        c_src = os.path.join(_DIR, "v68_kernel.c")
        headers = [
            os.path.join(_DIR, f)
            for f in ("kernel_abi_v68.h", "v68_workload_posix.h", "v68_arena_slab.h", "v68_exec_rec.h")
        ]
        so_path = so_override or os.path.join(_DIR, "libgno_v68_kernel.so")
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
        self._lib.gno_v68_run_gt_bench.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(GnoGtConfigC),
            ctypes.POINTER(GnoGtBenchResultC),
        ]
        self._lib.gno_v68_run_gt_bench.restype = ctypes.c_int
        self._lib.gno_v68_pool_shutdown.argtypes = []
        self._lib.gno_v68_pool_shutdown.restype = None

    def run_gt_bench(
        self,
        mode: str = "v68_gt_b16",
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
        rc = self._lib.gno_v68_run_gt_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(res_c),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v68_run_gt_bench returned {rc}")
        return {name: getattr(res_c, name) for name, _ in GnoGtBenchResultC._fields_}

    def close(self) -> None:
        if getattr(self, "_lib", None) is not None:
            self._lib.gno_v68_pool_shutdown()
            self._lib = None


CUDA_V68_MEGAKERNEL_SRC = r"""// GPU-Native OS v6.8 (`GNO-PACK16`): SM80+/SM90+ Compact 16B Vectorized TX Undo (`VecUndo68`),
// `parent_dense_free` Phase-1 Specialization, and Cooperative Multi-Segment Reverse-Order
// Skip-on-Hit Recovery Replay (`setp.ge.u32` + `cg::this_grid().sync()`)
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired ABBA vs v6.7 GNO-CMPGE16):
//   ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,
//                 l1tex__t_requests_pipe_lsu_mem_global_op_st.sum,
//                 l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,
//                 dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,
//                 smsp__thread_inst_executed_per_inst_executed.ratio
//   plus NVML clock/power/throttle validation (lock clocks; reject if throttle_reasons != 0).

#include <stdint.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define GNO_V68_KEY_BITS        19u
#define GNO_V68_KEY_MASK        ((1u << GNO_V68_KEY_BITS) - 1u)
#define GNO_V68_CAP             32768u
#define GNO_V68_FIB_MUL         2654435761u
#define GNO_V68_UNDO_EXIST_BIT  (1u << 31)
#define GNO_V68_UNDO_SLOT_MASK  0x7FFFFFFFu

struct __align__(16) VecUndo68Device {
    uint32_t raw_key;   // [0..3]
    uint32_t slot_ex;   // [4..7]  bit 31 = existed, bits [30:0] = slab slot (< 32768)
    uint64_t old_val;   // [8..15]
};

struct __align__(64) GnoPack16DeviceView {
    uint32_t * __restrict__ key_gen;     // 64B-aligned, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;         // 64B-aligned, cap * 8B (256 KiB max)
    uint32_t * __restrict__ epoch_stamp; // 64B-aligned, cap * 4B (128 KiB max)
    uint64_t * __restrict__ sector_bm;   // 1024 * 8B (8 KiB)
    uint16_t * __restrict__ dense_slot;  // 1024 * 2B (2 KiB)
    uint64_t * __restrict__ dense_vals;  // dense_pool[idx].vals flattened
    uint32_t gen_hi;                     // gen << 19 (monotonic between zeroing events)
    uint32_t bucket_mask;                // (cap >> 4) - 1
    uint32_t bucket_shift;               // in [21, 28] for B16
    uint32_t promote_thresh;
};

__device__ __forceinline__ uint32_t gno_v68_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V68_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ void gno_v68_store_undo16(
    VecUndo68Device * __restrict__ dst, uint32_t rk, uint32_t slot_ex, uint64_t old_val
) {
    // Emits a single 128-bit coalesced `st.global.v4.u32` (16B aligned)
    uint4 packed;
    packed.x = rk;
    packed.y = slot_ex;
    packed.z = static_cast<uint32_t>(old_val & 0xFFFFFFFFULL);
    packed.w = static_cast<uint32_t>(old_val >> 32u);
    *reinterpret_cast<uint4 *>(dst) = packed;
}

// Phase-1 Half-Warp B16 Read Kernel with compile-time `PARENT_DENSE_FREE` specialization:
// When `PARENT_DENSE_FREE == true`, strips all parent dense-slot global loads and branches.
template <bool PARENT_DENSE_FREE>
__global__ void gno_v68_exec_phase1_df_read_kernel(
    GnoPack16DeviceView child_tbl,
    GnoPack16DeviceView parent_tbl,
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

    const uint32_t my_op   = batch_base + hw_lane;
    const uint32_t my_rk   = (my_op < num_ops) ? req_keys[my_op] : 0u;
    const uint32_t my_bidx = gno_v68_fib_high(my_rk, child_tbl.bucket_shift);

    const uint32_t batch_len = (num_ops - batch_base < 16u) ? (num_ops - batch_base) : 16u;
    for (uint32_t k = 0u; k < batch_len; k++) {
        const uint32_t src_lane = hw_shift + k;
        const uint32_t rk       = __shfl_sync(hw_mask, my_rk, src_lane);
        uint32_t bkt_idx        = __shfl_sync(hw_mask, my_bidx, src_lane);
        const uint32_t pg       = rk >> 9u;
        const uint32_t off      = rk & 511u;
        const uint64_t sbit     = 1ULL << (off >> 3u);
        uint32_t found          = 0u;

        // 1. Child sparse probe (sector64 filtered, single PTX `setp.ge.u32`)
        if (__ldg(&child_tbl.sector_bm[pg]) & sbit) {
            const uint32_t target_kg = child_tbl.gen_hi | (rk & GNO_V68_KEY_MASK);
            while (true) {
                const uint32_t base    = bkt_idx << 4u;
                const uint32_t slot_kg = __ldg(&child_tbl.key_gen[base + hw_lane]);
                const uint32_t hit_m   = (__ballot_sync(hw_mask, slot_kg == target_kg) >> hw_shift) & 0xFFFFu;
                if (hit_m != 0u) {
                    if (hw_lane == 0u) {
                        out_vals[batch_base + k] = __ldg(&child_tbl.val[base + static_cast<uint32_t>(__ffs(hit_m) - 1)]);
                    }
                    found = 1u;
                    break;
                }
                const uint32_t live_m = (__ballot_sync(hw_mask, slot_kg >= child_tbl.gen_hi) >> hw_shift) & 0xFFFFu;
                if (live_m != 0xFFFFu) break;
                bkt_idx = (bkt_idx + 1u) & child_tbl.bucket_mask;
            }
        }
        if (found) continue;

        // 2. Parent lookup (compile-time parent_dense_free eliminates dense_slot load)
        if constexpr (!PARENT_DENSE_FREE) {
            const uint16_t pds = __ldg(&parent_tbl.dense_slot[pg]);
            if (pds != 0u) {
                if (hw_lane == 0u) {
                    out_vals[batch_base + k] = __ldg(&parent_tbl.dense_vals[(static_cast<size_t>(pds - 1u) << 9u) | off]);
                }
                continue;
            }
        }
        if (__ldg(&parent_tbl.sector_bm[pg]) & sbit) {
            uint32_t pbkt = gno_v68_fib_high(rk, parent_tbl.bucket_shift);
            const uint32_t ptarget = parent_tbl.gen_hi | (rk & GNO_V68_KEY_MASK);
            while (true) {
                const uint32_t base    = pbkt << 4u;
                const uint32_t slot_kg = __ldg(&parent_tbl.key_gen[base + hw_lane]);
                const uint32_t hit_m   = (__ballot_sync(hw_mask, slot_kg == ptarget) >> hw_shift) & 0xFFFFu;
                if (hit_m != 0u) {
                    if (hw_lane == 0u) {
                        out_vals[batch_base + k] = __ldg(&parent_tbl.val[base + static_cast<uint32_t>(__ffs(hit_m) - 1)]);
                    }
                    found = 1u;
                    break;
                }
                const uint32_t live_m = (__ballot_sync(hw_mask, slot_kg >= parent_tbl.gen_hi) >> hw_shift) & 0xFFFFu;
                if (live_m != 0xFFFFu) break;
                pbkt = (pbkt + 1u) & parent_tbl.bucket_mask;
            }
        }
        if (!found && hw_lane == 0u) {
            out_vals[batch_base + k] = __ldg(&root_pages_flat[rk]);
        }
    }
}

// Multi-Segment Reverse-Order Batch-16 Recovery Replay Kernel (`cudaLaunchCooperativeKernel`):
// Replays segments `s = num_segs - 1` down to `0` with `cg::this_grid().sync()` between segments:
//   - Segment `num_segs - 1` (newest): unique-key `setp.ge.u32` + `atomicCAS` insert.
//   - Segments `num_segs - 2 .. 0`: `__ballot_sync` hit check -> skip-on-hit (zero `atomicCAS`,
//     zero `val[]` global store), else `setp.ge.u32` + `atomicCAS` insert.
__global__ void gno_v68_rec_multiseg_rev_kernel(
    GnoPack16DeviceView tbl,
    const uint32_t * __restrict__ ckpt_keys,
    const uint64_t * __restrict__ ckpt_vals,
    const uint32_t * __restrict__ seg_off,
    const uint32_t * __restrict__ seg_len,
    uint32_t num_segs
) {
    cg::grid_group grid     = cg::this_grid();
    const uint32_t hw_id    = (blockIdx.x * blockDim.x + threadIdx.x) >> 4u;
    const uint32_t total_hw = (gridDim.x * blockDim.x) >> 4u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t hw_lane  = lane & 15u;
    const uint32_t hw_shift = lane & 16u;
    const uint32_t hw_mask  = 0xFFFFu << hw_shift;

    for (int s = static_cast<int>(num_segs) - 1; s >= 0; s--) {
        const uint32_t base_off  = seg_off[s];
        const uint32_t len       = seg_len[s];
        const bool is_newest     = (s == static_cast<int>(num_segs) - 1);

        for (uint32_t batch_base = hw_id << 4u; batch_base < len; batch_base += (total_hw << 4u)) {
            const uint32_t my_idx  = batch_base + hw_lane;
            const uint32_t my_rk   = (my_idx < len) ? ckpt_keys[base_off + my_idx] : 0u;
            const uint64_t my_val  = (my_idx < len) ? ckpt_vals[base_off + my_idx] : 0ULL;
            const uint32_t my_bidx = gno_v68_fib_high(my_rk, tbl.bucket_shift);

            const uint32_t batch_len = (len - batch_base < 16u) ? (len - batch_base) : 16u;
            for (uint32_t k = 0u; k < batch_len; k++) {
                const uint32_t src_lane  = hw_shift + k;
                const uint32_t rk        = __shfl_sync(hw_mask, my_rk, src_lane);
                const uint64_t val       = __shfl_sync(hw_mask, my_val, src_lane);
                uint32_t bkt_idx         = __shfl_sync(hw_mask, my_bidx, src_lane);
                const uint32_t target_kg = tbl.gen_hi | (rk & GNO_V68_KEY_MASK);

                while (true) {
                    const uint32_t base    = bkt_idx << 4u;
                    const uint32_t slot_kg = tbl.key_gen[base + hw_lane];
                    if (!is_newest) {
                        const uint32_t hit_m = (__ballot_sync(hw_mask, slot_kg == target_kg) >> hw_shift) & 0xFFFFu;
                        if (hit_m != 0u) break; // skip-on-hit: zero atomicCAS, zero val[] store
                    }
                    const uint32_t live_m = (__ballot_sync(hw_mask, slot_kg >= tbl.gen_hi) >> hw_shift) & 0xFFFFu;
                    uint32_t free_m       = (~live_m) & 0xFFFFu;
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
        // Global grid barrier ensures all keys from segment `s` are visible before `s - 1` checks hits.
        grid.sync();
    }
}
"""


def emit_v68_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_V68_MEGAKERNEL_SRC)
    return hashlib.sha256(CUDA_V68_MEGAKERNEL_SRC.encode("utf-8")).hexdigest()[:12]
