"""GPU-Native OS v3.4 Runtime:
  - Arbitrary N-Stage Multi-Process Pipeline + Collective Reductions (`SUM`, `XOR`, `MIN`, `MAX`, `COUNT_NZ`).
  - Independent pure-Python N-Stage AST oracle (`eval_nstage_ast_reference`).
  - Three native C11 N-Stage pipeline backends:
    1. `staged_copy`:      POSIX-style copy-through-pipe across all N stages + full output buffer
                           (for 3 stages @ 65,536 tasks: 2,097,152 B DRAM traffic)
    2. `zero_copy_soa`:    Constant 2 KB L1d ping-pong ring across arbitrary N stages + 256-lane
                           Flat-SoA SIMD + inline collective reduction (no output array!)
    3. `fused_reduce_jit`: Decoupled 256-lane AVX-512 vertical register-fused N-Stage map +
                           vectorized collective reduction (ZERO intermediate pipe AND ZERO DRAM output!)
  - Unified SM70+ CUDA Warp-Shuffle Collective Megakernel (`emit_v34_cuda_megakernel`).
"""
import ctypes
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np

from experiments.v31.runtime import (
    GNO_OP_ADD,
    GNO_OP_HALT,
    GNO_OP_MOVI,
    GNO_OP_MUL,
    GNO_OP_SHL,
    GNO_OP_SHR,
    GNO_OP_SUB,
    GNO_OP_TID,
    GNO_OP_XOR,
    _CInst,
)
from experiments.v32.gnoc_compiler import (
    GNO_OP_AND,
    GNO_OP_CMPEQ,
    GNO_OP_CMPLT,
    GNO_OP_OR,
    GNO_OP_SEL,
    _eval_stmts,
    decode_gnb2,
    parse_gnoc,
)
from experiments.v33.runtime import GNO_OP_IN0, _emit_stage_lines, emit_v33_cuda_megakernel


def eval_nstage_ast_reference(sources, n_tasks: int = 4096):
    """Independent scalar Python AST oracle for arbitrary N-stage pipeline + all 5 reductions."""
    asts = [parse_gnoc(s) for s in sources]
    r0_sum = 0
    r0_xor = 0
    r0_min = 0xFFFFFFFF
    r0_max = 0
    r0_count_nz = 0
    for tid in range(n_tasks):
        val = tid & 0xFFFFFFFF
        for ast in asts:
            env = {'tid': tid & 0xFFFFFFFF, 'in0': val, '__ret__': val}
            _eval_stmts(ast, env)
            val = env['__ret__'] & 0xFFFFFFFF
        r0_sum = (r0_sum + val) & 0xFFFFFFFF
        r0_xor = (r0_xor ^ val) & 0xFFFFFFFF
        if val < r0_min:
            r0_min = val
        if val > r0_max:
            r0_max = val
        if val != 0:
            r0_count_nz += 1
    return {
        'n_tasks': n_tasks,
        'n_stages': len(sources),
        'r0_sum': r0_sum,
        'r0_xor': r0_xor,
        'r0_min': r0_min if n_tasks > 0 else 0,
        'r0_max': r0_max,
        'r0_count_nz': r0_count_nz,
    }


def _emit_v34_c(abi_v34_path: Path) -> str:
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v34_path}"
#include <string.h>
#include <time.h>

static inline double _now_us(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

static void _exec_stage_aos(const GnoInst * __restrict__ insts, uint32_t n_insts,
                            uint32_t n_tasks, const uint32_t * __restrict__ in_buf,
                            uint32_t * __restrict__ out_buf) {{
    for (uint32_t tid = 0; tid < n_tasks; tid++) {{
        uint32_t regs[GNO_V32_REGS] = {{0}};
        uint32_t in_val = in_buf ? in_buf[tid] : tid;
        regs[0] = in_val;
        for (uint32_t pc = 0; pc < n_insts; pc++) {{
            const GnoInst ins = insts[pc];
            switch (ins.op) {{
                case GNO_OP_HALT:  pc = n_insts; break;
                case GNO_OP_MOVI:  regs[ins.rd] = ins.imm; break;
                case GNO_OP_TID:   regs[ins.rd] = tid; break;
                case GNO_OP_IN0:   regs[ins.rd] = in_val; break;
                case GNO_OP_ADD:   regs[ins.rd] = regs[ins.ra] + regs[ins.rb]; break;
                case GNO_OP_SUB:   regs[ins.rd] = regs[ins.ra] - regs[ins.rb]; break;
                case GNO_OP_MUL:   regs[ins.rd] = regs[ins.ra] * regs[ins.rb]; break;
                case GNO_OP_XOR:   regs[ins.rd] = regs[ins.ra] ^ regs[ins.rb]; break;
                case GNO_OP_SHL:   regs[ins.rd] = regs[ins.ra] << (ins.imm & 31u); break;
                case GNO_OP_SHR:   regs[ins.rd] = regs[ins.ra] >> (ins.imm & 31u); break;
                case GNO_OP_AND:   regs[ins.rd] = regs[ins.ra] & regs[ins.rb]; break;
                case GNO_OP_OR:    regs[ins.rd] = regs[ins.ra] | regs[ins.rb]; break;
                case GNO_OP_CMPLT: regs[ins.rd] = (regs[ins.ra] < regs[ins.rb]) ? 1u : 0u; break;
                case GNO_OP_CMPEQ: regs[ins.rd] = (regs[ins.ra] == regs[ins.rb]) ? 1u : 0u; break;
                case GNO_OP_SEL:   regs[ins.rd] = regs[ins.imm & 15u] ? regs[ins.ra] : regs[ins.rb]; break;
                default: break;
            }}
        }}
        out_buf[tid] = regs[0];
    }}
}}

/* 1. POSIX-Style N-Stage Staged Copy + Final Reduction Pass */
void gno_dag_nstage_staged_copy(const GnoStageDesc *stages, uint32_t n_stages,
                                uint32_t n_tasks,
                                uint32_t * __restrict__ buf_a,
                                uint32_t * __restrict__ buf_b,
                                uint32_t * __restrict__ pipe_copy,
                                GnoCollectiveResult * __restrict__ res) {{
    double t0 = _now_us();
    uint32_t *cur_in = NULL;
    uint32_t *cur_out = buf_a;
    uint32_t dram_bytes = 0;
    for (uint32_t s = 0; s < n_stages; s++) {{
        _exec_stage_aos(stages[s].insts, stages[s].n_insts, n_tasks, cur_in, cur_out);
        dram_bytes += n_tasks * 4u;
        if (s + 1 < n_stages) {{
            memcpy(pipe_copy, cur_out, (size_t)n_tasks * sizeof(uint32_t));
            dram_bytes += n_tasks * 4u * 2u;
            cur_in = pipe_copy;
            cur_out = (cur_out == buf_a) ? buf_b : buf_a;
        }}
    }}
    uint32_t sum = 0, xr = 0, mn = 0xFFFFFFFFu, mx = 0, cnz = 0;
    for (uint32_t i = 0; i < n_tasks; i++) {{
        uint32_t v = cur_out[i];
        sum += v; xr ^= v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        if (v != 0u) cnz++;
    }}
    dram_bytes += n_tasks * 4u;
    double dt = _now_us() - t0;
    res->n_tasks = n_tasks;
    res->n_stages = n_stages;
    res->r0_sum = sum;
    res->r0_xor = xr;
    res->r0_min = n_tasks ? mn : 0u;
    res->r0_max = mx;
    res->r0_count_nz = cnz;
    res->dram_bytes_moved = dram_bytes;
    res->elapsed_us = dt;
}}

static void _exec_soa_tile(const GnoInst * __restrict__ insts, uint32_t n_insts,
                           uint32_t base, uint32_t len,
                           const uint32_t * __restrict__ in_tile,
                           uint32_t * __restrict__ out_tile) {{
    uint32_t regs[GNO_V32_REGS][GNO_EXEC_TILE] __attribute__((aligned(64)));
    if (in_tile) memcpy(regs[0], in_tile, len * sizeof(uint32_t));
    else for (uint32_t i = 0; i < len; i++) regs[0][i] = base + i;
    for (int r = 1; r < GNO_V32_REGS; r++) memset(regs[r], 0, len * sizeof(uint32_t));

    for (uint32_t pc = 0; pc < n_insts; pc++) {{
        const GnoInst ins = insts[pc];
        if (ins.op == GNO_OP_HALT) break;
        uint32_t * __restrict__ d = regs[ins.rd];
        const uint32_t * __restrict__ a = regs[ins.ra];
        const uint32_t * __restrict__ b = regs[ins.rb];
        const uint32_t imm = ins.imm;
        switch (ins.op) {{
            case GNO_OP_MOVI:  for (uint32_t i = 0; i < len; i++) d[i] = imm; break;
            case GNO_OP_TID:   for (uint32_t i = 0; i < len; i++) d[i] = base + i; break;
            case GNO_OP_IN0:
                if (in_tile) for (uint32_t i = 0; i < len; i++) d[i] = in_tile[i];
                else for (uint32_t i = 0; i < len; i++) d[i] = base + i;
                break;
            case GNO_OP_ADD:   for (uint32_t i = 0; i < len; i++) d[i] = a[i] + b[i]; break;
            case GNO_OP_SUB:   for (uint32_t i = 0; i < len; i++) d[i] = a[i] - b[i]; break;
            case GNO_OP_MUL:   for (uint32_t i = 0; i < len; i++) d[i] = a[i] * b[i]; break;
            case GNO_OP_XOR:   for (uint32_t i = 0; i < len; i++) d[i] = a[i] ^ b[i]; break;
            case GNO_OP_AND:   for (uint32_t i = 0; i < len; i++) d[i] = a[i] & b[i]; break;
            case GNO_OP_OR:    for (uint32_t i = 0; i < len; i++) d[i] = a[i] | b[i]; break;
            case GNO_OP_SHL: {{ uint32_t sh = imm & 31u; for (uint32_t i = 0; i < len; i++) d[i] = a[i] << sh; break; }}
            case GNO_OP_SHR: {{ uint32_t sh = imm & 31u; for (uint32_t i = 0; i < len; i++) d[i] = a[i] >> sh; break; }}
            case GNO_OP_CMPLT: for (uint32_t i = 0; i < len; i++) d[i] = (a[i] < b[i]) ? 1u : 0u; break;
            case GNO_OP_CMPEQ: for (uint32_t i = 0; i < len; i++) d[i] = (a[i] == b[i]) ? 1u : 0u; break;
            case GNO_OP_SEL: {{
                const uint32_t * __restrict__ p = regs[imm & 15u];
                for (uint32_t i = 0; i < len; i++) d[i] = p[i] ? a[i] : b[i];
                break;
            }}
            default: break;
        }}
    }}
    memcpy(out_tile, regs[0], len * sizeof(uint32_t));
}}

/* 2. Constant 2 KB L1d Ping-Pong Ring across Arbitrary N Stages + Inline Reduction */
void gno_dag_nstage_zero_copy_soa(const GnoStageDesc *stages, uint32_t n_stages,
                                  uint32_t n_tasks,
                                  GnoCollectiveResult * __restrict__ res) {{
    double t0 = _now_us();
    uint32_t sum = 0, xr = 0, mn = 0xFFFFFFFFu, mx = 0, cnz = 0;
    uint32_t l1_a[GNO_EXEC_TILE] __attribute__((aligned(64)));
    uint32_t l1_b[GNO_EXEC_TILE] __attribute__((aligned(64)));

    for (uint32_t base = 0; base < n_tasks; base += GNO_EXEC_TILE) {{
        uint32_t len = n_tasks - base;
        if (len > GNO_EXEC_TILE) len = GNO_EXEC_TILE;
        const uint32_t *in_t = NULL;
        uint32_t *out_t = l1_a;
        for (uint32_t s = 0; s < n_stages; s++) {{
            _exec_soa_tile(stages[s].insts, stages[s].n_insts, base, len, in_t, out_t);
            in_t = out_t;
            out_t = (out_t == l1_a) ? l1_b : l1_a;
        }}
        for (uint32_t i = 0; i < len; i++) {{
            uint32_t v = in_t[i];
            sum += v; xr ^= v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            if (v != 0u) cnz++;
        }}
    }}
    double dt = _now_us() - t0;
    res->n_tasks = n_tasks;
    res->n_stages = n_stages;
    res->r0_sum = sum;
    res->r0_xor = xr;
    res->r0_min = n_tasks ? mn : 0u;
    res->r0_max = mx;
    res->r0_count_nz = cnz;
    res->dram_bytes_moved = GNO_EXEC_TILE * 4u * 2u;
    res->elapsed_us = dt;
}}
"""


def _emit_nstage_fused_reduce_jit_c(abi_v34_path: Path, stage_insts_list) -> str:
    """Vertically fuse ALL N stages into a 256-lane SIMD tile + separate vectorized reduction.
    Decoupling the pure map loop from the 5-way collective reduction enables GCC AVX-512
    auto-vectorization across all N stages while keeping DRAM traffic at 0 bytes!
    """
    lines = ['        uint32_t tid = base + i;']
    prev_expr = 'tid'
    for idx, insts in enumerate(stage_insts_list):
        pref = f's{idx}_'
        lines.extend(_emit_stage_lines(insts, pref, prev_expr))
        prev_expr = f'{pref}0'
    lines.append(f'        tile_out[i] = {prev_expr};')
    body = '\n'.join(lines)
    n_stages = len(stage_insts_list)
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v34_path}"
#include <time.h>

static inline double _now_us(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

void gno_dag_nstage_fused_reduce_jit(uint32_t n_tasks,
                                     GnoCollectiveResult * __restrict__ res) {{
    double t0 = _now_us();
    uint32_t sum = 0, xr = 0, mn = 0xFFFFFFFFu, mx = 0, cnz = 0;
    uint32_t tile_out[GNO_EXEC_TILE] __attribute__((aligned(64)));

    for (uint32_t base = 0; base < n_tasks; base += GNO_EXEC_TILE) {{
        uint32_t len = n_tasks - base;
        if (len > GNO_EXEC_TILE) len = GNO_EXEC_TILE;
        for (uint32_t i = 0; i < len; i++) {{
{body}
        }}
        for (uint32_t i = 0; i < len; i++) {{
            uint32_t v = tile_out[i];
            sum += v;
            xr ^= v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            cnz += (v != 0u);
        }}
    }}
    double dt = _now_us() - t0;
    res->n_tasks = n_tasks;
    res->n_stages = {n_stages}u;
    res->r0_sum = sum;
    res->r0_xor = xr;
    res->r0_min = n_tasks ? mn : 0u;
    res->r0_max = mx;
    res->r0_count_nz = cnz;
    res->dram_bytes_moved = 0u;
    res->elapsed_us = dt;
}}
"""


class _CStageDesc(ctypes.Structure):
    _fields_ = [
        ('insts', ctypes.POINTER(_CInst)),
        ('n_insts', ctypes.c_uint32),
    ]


class _CCollectiveResult(ctypes.Structure):
    _fields_ = [
        ('n_tasks', ctypes.c_uint32),
        ('n_stages', ctypes.c_uint32),
        ('r0_sum', ctypes.c_uint32),
        ('r0_xor', ctypes.c_uint32),
        ('r0_min', ctypes.c_uint32),
        ('r0_max', ctypes.c_uint32),
        ('r0_count_nz', ctypes.c_uint32),
        ('dram_bytes_moved', ctypes.c_uint32),
        ('elapsed_us', ctypes.c_double),
    ]


_V34_LIB = None
_V34_TMP = None
_V34_JIT_CACHE = {}


def _get_v34_lib():
    global _V34_LIB, _V34_TMP
    if _V34_LIB is not None:
        return _V34_LIB
    gcc = shutil.which('gcc')
    if not gcc:
        return None
    abi_h = Path(__file__).resolve().parent / 'kernel_abi_v34.h'
    _V34_TMP = tempfile.TemporaryDirectory(prefix='.gno_v34_build_', dir=str(Path(__file__).resolve().parent))
    c_path = Path(_V34_TMP.name) / 'gno_v34_nstage.c'
    so_path = Path(_V34_TMP.name) / 'libgno_v34_nstage.so'
    c_path.write_text(_emit_v34_c(abi_h), encoding='utf-8')
    subprocess.run([gcc, '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)],
                   check=True, capture_output=True)
    lib = ctypes.CDLL(str(so_path))
    lib.gno_dag_nstage_staged_copy.argtypes = [
        ctypes.POINTER(_CStageDesc), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(_CCollectiveResult),
    ]
    lib.gno_dag_nstage_zero_copy_soa.argtypes = [
        ctypes.POINTER(_CStageDesc), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_CCollectiveResult),
    ]
    _V34_LIB = lib
    return lib


def _get_nstage_jit_fn(blobs):
    key = hashlib.sha256(b'|'.join(blobs)).hexdigest()
    if key in _V34_JIT_CACHE:
        return _V34_JIT_CACHE[key]
    _get_v34_lib()
    gcc = shutil.which('gcc')
    abi_h = Path(__file__).resolve().parent / 'kernel_abi_v34.h'
    c_path = Path(_V34_TMP.name) / f'nstage_jit_{key[:12]}.c'
    so_path = Path(_V34_TMP.name) / f'nstage_jit_{key[:12]}.so'
    c_path.write_text(_emit_nstage_fused_reduce_jit_c(abi_h, [decode_gnb2(b) for b in blobs]), encoding='utf-8')
    subprocess.run([gcc, '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)],
                   check=True, capture_output=True)
    lib = ctypes.CDLL(str(so_path))
    lib.gno_dag_nstage_fused_reduce_jit.argtypes = [ctypes.c_uint32, ctypes.POINTER(_CCollectiveResult)]
    _V34_JIT_CACHE[key] = lib.gno_dag_nstage_fused_reduce_jit
    return lib.gno_dag_nstage_fused_reduce_jit


def execute_nstage_native(blobs, n_tasks: int = 65536, mode: str = 'fused_reduce_jit'):
    lib = _get_v34_lib()
    res = _CCollectiveResult()
    if mode == 'fused_reduce_jit':
        _get_nstage_jit_fn(blobs)(n_tasks, ctypes.byref(res))
    else:
        c_arrays = []
        descs = (_CStageDesc * len(blobs))()
        for idx, b in enumerate(blobs):
            insts = decode_gnb2(b)
            arr = (_CInst * len(insts))(*[_CInst(*x) for x in insts])
            c_arrays.append(arr)
            descs[idx] = _CStageDesc(arr, len(insts))
        if mode == 'zero_copy_soa':
            lib.gno_dag_nstage_zero_copy_soa(descs, len(blobs), n_tasks, ctypes.byref(res))
        else:
            ba = np.zeros(n_tasks, dtype=np.uint32)
            bb = np.zeros(n_tasks, dtype=np.uint32)
            pc = np.zeros(n_tasks, dtype=np.uint32)
            lib.gno_dag_nstage_staged_copy(
                descs, len(blobs), n_tasks, ba.ctypes.data, bb.ctypes.data, pc.ctypes.data, ctypes.byref(res))
    return {
        'n_tasks': int(res.n_tasks),
        'n_stages': int(res.n_stages),
        'r0_sum': int(res.r0_sum),
        'r0_xor': int(res.r0_xor),
        'r0_min': int(res.r0_min),
        'r0_max': int(res.r0_max),
        'r0_count_nz': int(res.r0_count_nz),
        'dram_bytes_moved': int(res.dram_bytes_moved),
        'elapsed_us': float(res.elapsed_us),
        'mode': mode,
    }


def emit_v34_cuda_megakernel() -> str:
    """Emit unified SM70+ CUDA Megakernel with N-Stage Fused DAG + Warp-Shuffle Collective Reduce."""
    base = emit_v33_cuda_megakernel().replace('#include "kernel_abi_v33.h"', '#include "kernel_abi_v34.h"')
    extra = """
/* 9. Zero-Materialization N-Stage Register-Fused DAG + Warp-Shuffle Collective Reduction
 *    - Executes arbitrary N stages in registers per thread (0 B intermediate HBM traffic).
 *    - Reduces SUM / XOR / MIN / MAX / COUNT_NZ across each 32-lane warp via __shfl_down_sync
 *      before 1 atomic per warp (0 B output array materialization!).
 */
extern "C" __global__ void gno_dag_nstage_reduce_cuda(
    const GnoStageDesc* __restrict__ stages,
    uint32_t            n_stages,
    uint32_t            n_tasks,
    uint32_t*           __restrict__ out_stats) /* [0]=sum, [1]=xor, [2]=min, [3]=max, [4]=count_nz */
{
    const uint32_t tid  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const unsigned mask = __activemask();

    uint32_t v = 0u;
    uint32_t active = (tid < n_tasks) ? 1u : 0u;
    if (active) {
        v = tid;
        for (uint32_t s = 0; s < n_stages; s++) {
            v = _gno_eval_stage_dev(stages[s].insts, stages[s].n_insts, tid, v);
        }
    }

    uint32_t w_sum = active ? v : 0u;
    uint32_t w_xor = active ? v : 0u;
    uint32_t w_min = active ? v : 0xFFFFFFFFu;
    uint32_t w_max = active ? v : 0u;
    uint32_t w_cnz = (active && v != 0u) ? 1u : 0u;

    for (int offset = 16; offset > 0; offset >>= 1) {
        w_sum += __shfl_down_sync(mask, w_sum, offset);
        w_xor ^= __shfl_down_sync(mask, w_xor, offset);
        uint32_t o_min = __shfl_down_sync(mask, w_min, offset);
        if (o_min < w_min) w_min = o_min;
        uint32_t o_max = __shfl_down_sync(mask, w_max, offset);
        if (o_max > w_max) w_max = o_max;
        w_cnz += __shfl_down_sync(mask, w_cnz, offset);
    }
    if (lane == 0u && active) {
        atomicAdd(&out_stats[0], w_sum);
        atomicXor(&out_stats[1], w_xor);
        atomicMin(&out_stats[2], w_min);
        atomicMax(&out_stats[3], w_max);
        atomicAdd(&out_stats[4], w_cnz);
    }
}
"""
    return base + extra
