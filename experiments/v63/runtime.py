"""GPU-Native OS v6.3 (`GNO-HASH`) Native Kernel Wrapper, Reference Oracle & SM80+/SM90+ CUDA Emitter."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

from experiments.v61.runtime import eval_pf_python_oracle

_DIR = os.path.dirname(os.path.abspath(__file__))

MODE_MAP: Dict[str, int] = {
    "posix_pipe_criu": 0,
    "v63_gt_b4": 1,
    "v63_gt_b8": 2,
    "v63_gt_adapt": 3,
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
    "adaptive_b8_mode": 2,
    "prefetch_mode": 2,
    "pf_gate_pages": 64,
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
        ("adaptive_b8_mode", ctypes.c_uint32),
        ("prefetch_mode", ctypes.c_uint32),
        ("pf_gate_pages", ctypes.c_uint32),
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
        ("adaptive_b8_selected", ctypes.c_uint64),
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
    ]


def eval_hash_python_oracle(n_ops: int = 9_600, regime: int = 0, seed: int = 3101) -> Dict[str, Any]:
    """Bit-identical pure-Python reference oracle (shared workload semantics with v6.0-v6.2)."""
    return eval_pf_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


class GnoV63NativeKernel:
    def __init__(self, extra_cflags: Optional[list] = None) -> None:
        c_src = os.path.join(_DIR, "v63_kernel.c")
        headers = [
            os.path.join(_DIR, f)
            for f in ("kernel_abi_v63.h", "v63_workload_posix.h", "v63_arena_slab.h", "v63_exec_rec.h")
        ]
        so_path = os.path.join(_DIR, "libgno_v63_kernel.so")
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
        self._lib.gno_v63_run_gt_bench.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(GnoGtConfigC),
            ctypes.POINTER(GnoGtBenchResultC),
        ]
        self._lib.gno_v63_run_gt_bench.restype = ctypes.c_int
        self._lib.gno_v63_pool_shutdown.argtypes = []
        self._lib.gno_v63_pool_shutdown.restype = None

    def run_gt_bench(
        self,
        mode: str = "v63_gt_adapt",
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
        rc = self._lib.gno_v63_run_gt_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(res_c),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v63_run_gt_bench returned {rc}")
        return {name: getattr(res_c, name) for name, _ in GnoGtBenchResultC._fields_}

    def close(self) -> None:
        if getattr(self, "_lib", None) is not None:
            self._lib.gno_v63_pool_shutdown()
            self._lib = None


CUDA_V63_MEGAKERNEL_SRC = r"""// GPU-Native OS v6.3 (`GNO-HASH`): SM80+/SM90+ Top-Bit Fibonacci Hash + Templated B4/B8 + Gated cp.async.cg + REDUX.SYNC.XOR
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only):
//   ncu --metrics dram__bytes.sum,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,
//                 smsp__inst_executed_op_ldgsts.sum,
//                 smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
//   plus NVML mJ/op energy integration.

#include <cuda_pipeline.h>
#include <stdint.h>

#define GNO_V63_KEY_BITS 19u
#define GNO_V63_KEY_MASK ((1u << GNO_V63_KEY_BITS) - 1u)
#define GNO_V63_CAP      32768u
#define GNO_V63_FIB_MUL  2654435761u

#define GNO_V63_PF_OFF   0u
#define GNO_V63_PF_FORCE 1u
#define GNO_V63_PF_ADAPT 2u

struct __align__(64) Bucket4_63_GPU {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
};

struct __align__(128) Bucket8_63_GPU {
    uint32_t key_gen[8];
    uint32_t epoch_stamp[8];
    uint64_t val[8];
};

union __align__(128) BucketSlab63_GPU {
    Bucket4_63_GPU b4[GNO_V63_CAP >> 2u];
    Bucket8_63_GPU b8[GNO_V63_CAP >> 3u];
};

struct TxOp63_GPU {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
};

__device__ __forceinline__ uint32_t gno_v63_fib_high(uint32_t rk, uint32_t bucket_shift) {
    // Top-bit Knuth Fibonacci hashing: 1 IMUL + 1 SHR, zero runtime mask, bijective on 32-bit ring
    return (rk * GNO_V63_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v63_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v63_warp_reduce_xor64(uint64_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t lo = __reduce_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(val));
    uint32_t hi = __reduce_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(val >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val ^= __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    return val;
#endif
}

template <bool IsB8>
__device__ __forceinline__ uint64_t gno_v63_probe_l1_direct(
    const BucketSlab63_GPU* __restrict__ slab,
    const uint64_t*         __restrict__ root_pages_flat,
    uint32_t rk,
    uint32_t target,
    uint32_t bucket_shift
) {
    const uint32_t b_idx = gno_v63_fib_high(rk, bucket_shift);
    uint64_t v = __ldg(&root_pages_flat[rk]);
    if constexpr (IsB8) {
        const Bucket8_63_GPU* b = &slab->b8[b_idx];
        const uint4 kg0 = __ldg(reinterpret_cast<const uint4*>(&b->key_gen[0]));
        const uint4 kg1 = __ldg(reinterpret_cast<const uint4*>(&b->key_gen[4]));
        if      (kg0.x == target) v = __ldg(&b->val[0]);
        else if (kg0.y == target) v = __ldg(&b->val[1]);
        else if (kg0.z == target) v = __ldg(&b->val[2]);
        else if (kg0.w == target) v = __ldg(&b->val[3]);
        else if (kg1.x == target) v = __ldg(&b->val[4]);
        else if (kg1.y == target) v = __ldg(&b->val[5]);
        else if (kg1.z == target) v = __ldg(&b->val[6]);
        else if (kg1.w == target) v = __ldg(&b->val[7]);
    } else {
        const Bucket4_63_GPU* b = &slab->b4[b_idx];
        const uint4 kg0 = __ldg(reinterpret_cast<const uint4*>(&b->key_gen[0]));
        if      (kg0.x == target) v = __ldg(&b->val[0]);
        else if (kg0.y == target) v = __ldg(&b->val[1]);
        else if (kg0.z == target) v = __ldg(&b->val[2]);
        else if (kg0.w == target) v = __ldg(&b->val[3]);
    }
    return v;
}

template <bool IsB8>
__global__ void gno_v63_hash_read_batch_kernel(
    const BucketSlab63_GPU* __restrict__ slab,
    const TxOp63_GPU*       __restrict__ ops,
    const uint64_t*         __restrict__ root_pages_flat,
    uint32_t actor_id,
    uint32_t gen_hi,
    uint32_t bucket_shift,
    uint32_t active_pages,
    uint32_t dense_cnt,
    uint32_t prefetch_mode,
    uint32_t pf_gate_pages,
    uint64_t*               __restrict__ out_read_xor,
    uint32_t*               __restrict__ out_cp_async_used
) {
    extern __shared__ __align__(128) uint8_t smem_stage[]; // [2][32][128] = 8 KiB
    const uint32_t lane = threadIdx.x & 31u;
    if (threadIdx.x >= 32u) return;

    const bool use_cp_async =
        (dense_cnt == 0u) &&
        ((prefetch_mode == GNO_V63_PF_FORCE) ||
         (prefetch_mode == GNO_V63_PF_ADAPT && active_pages >= pf_gate_pages));

    uint64_t lane_xor = 0ULL;

    if (!use_cp_async) {
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const TxOp63_GPU op = ops[tile * 32 + lane];
            const uint32_t target = gen_hi | op.raw_key;
            const uint64_t v = gno_v63_probe_l1_direct<IsB8>(
                slab, root_pages_flat, op.raw_key, target, bucket_shift);
            lane_xor ^= gno_v63_mix64((static_cast<uint64_t>(actor_id) << 32) | op.raw_key) ^ v;
        }
    } else {
        constexpr uint32_t kBucketBytes = IsB8 ? 128u : 64u;

        auto issue_tile = [&](int tile, int stage) {
            const uint32_t rk = ops[tile * 32 + lane].raw_key;
            const uint32_t b_idx = gno_v63_fib_high(rk, bucket_shift);
            const uint8_t* g_src = IsB8
                ? reinterpret_cast<const uint8_t*>(&slab->b8[b_idx])
                : reinterpret_cast<const uint8_t*>(&slab->b4[b_idx]);
            uint8_t* s_dst = smem_stage + ((stage * 32u + lane) * 128u);
            #pragma unroll
            for (uint32_t off = 0u; off < kBucketBytes; off += 16u) {
                __pipeline_memcpy_async(s_dst + off, g_src + off, 16u);
            }
            __pipeline_commit();
        };

        issue_tile(0, 0);
        issue_tile(1, 1);

        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            __pipeline_wait_prior(1 - tile);
            const TxOp63_GPU op = ops[tile * 32 + lane];
            const uint32_t target = gen_hi | op.raw_key;
            const uint8_t* s_bkt = smem_stage + ((tile * 32u + lane) * 128u);
            uint64_t v = __ldg(&root_pages_flat[op.raw_key]);
            if constexpr (IsB8) {
                const Bucket8_63_GPU* b = reinterpret_cast<const Bucket8_63_GPU*>(s_bkt);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (b->key_gen[w] == target) { v = b->val[w]; break; }
                }
            } else {
                const Bucket4_63_GPU* b = reinterpret_cast<const Bucket4_63_GPU*>(s_bkt);
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (b->key_gen[w] == target) { v = b->val[w]; break; }
                }
            }
            lane_xor ^= gno_v63_mix64((static_cast<uint64_t>(actor_id) << 32) | op.raw_key) ^ v;
        }
    }

    const uint64_t warp_xor = gno_v63_warp_reduce_xor64(lane_xor);
    if (lane == 0u) {
        *out_read_xor ^= warp_xor;
        if (out_cp_async_used) *out_cp_async_used = use_cp_async ? 1u : 0u;
    }
}
"""


def emit_v63_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(CUDA_V63_MEGAKERNEL_SRC)
    return hashlib.sha256(CUDA_V63_MEGAKERNEL_SRC.encode("utf-8")).hexdigest()[:12]
