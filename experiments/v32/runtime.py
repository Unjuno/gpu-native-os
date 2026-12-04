"""GPU-Native OS v3.2 Predicated SIMD/JIT Runtime & SM70+ CUDA Megakernel Emitter.

Executes `GNB2` predicated bytecode compiled from high-level `GNO-C` (`*.gnoc`) via:
  - `interp`:   C11 AoS per-task interpreter (baseline)
  - `soa`:      C11 256-lane L1d-tiled Flat-SoA SIMD executor (divergence-free `SEL`)
  - `jit`:      On-the-fly C11 fused predicated SIMD JIT (zero decode overhead, AVX-512 masked blend)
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
    _CExecResult,
    _CInst,
    emit_v31_cuda_megakernel,
)
from experiments.v32.gnoc_compiler import (
    GNO_OP_AND,
    GNO_OP_CMPEQ,
    GNO_OP_CMPLT,
    GNO_OP_OR,
    GNO_OP_SEL,
    decode_gnb2,
)


def _emit_v32_exec_c(abi_v32_path: Path) -> str:
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v32_path}"
#include <string.h>
#include <time.h>

static inline double _now_us(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

void gno_exec_gnb2_interp(const GnoInst * __restrict__ insts,
                          uint32_t n_insts,
                          uint32_t n_tasks,
                          uint32_t * __restrict__ out_r0,
                          GnoExecResult * __restrict__ res) {{
    double t0 = _now_us();
    uint32_t sum = 0, xr = 0;
    for (uint32_t tid = 0; tid < n_tasks; tid++) {{
        uint32_t regs[GNO_V32_REGS] = {{0}};
        regs[0] = tid;
        for (uint32_t pc = 0; pc < n_insts; pc++) {{
            const GnoInst ins = insts[pc];
            switch (ins.op) {{
                case GNO_OP_HALT:  pc = n_insts; break;
                case GNO_OP_MOVI:  regs[ins.rd] = ins.imm; break;
                case GNO_OP_TID:   regs[ins.rd] = tid; break;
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
        uint32_t v = regs[0];
        out_r0[tid] = v;
        sum += v;
        xr ^= v;
    }}
    double dt = _now_us() - t0;
    res->n_tasks = n_tasks;
    res->r0_sum = sum;
    res->r0_xor = xr;
    for (uint32_t i = 0; i < 4; i++) res->sample_r0[i] = (i < n_tasks) ? out_r0[i] : 0u;
    res->elapsed_us = dt;
}}

void gno_exec_gnb2_soa(const GnoInst * __restrict__ insts,
                       uint32_t n_insts,
                       uint32_t n_tasks,
                       uint32_t * __restrict__ out_r0,
                       GnoExecResult * __restrict__ res) {{
    double t0 = _now_us();
    uint32_t sum = 0, xr = 0;
    uint32_t regs[GNO_V32_REGS][GNO_EXEC_TILE] __attribute__((aligned(64)));

    for (uint32_t base = 0; base < n_tasks; base += GNO_EXEC_TILE) {{
        uint32_t len = n_tasks - base;
        if (len > GNO_EXEC_TILE) len = GNO_EXEC_TILE;
        for (uint32_t i = 0; i < len; i++) regs[0][i] = base + i;
        for (int r = 1; r < GNO_V32_REGS; r++) memset(regs[r], 0, len * sizeof(uint32_t));

        for (uint32_t pc = 0; pc < n_insts; pc++) {{
            const GnoInst ins = insts[pc];
            if (ins.op == GNO_OP_HALT) break;
            uint32_t * __restrict__ d = regs[ins.rd];
            const uint32_t * __restrict__ a = regs[ins.ra];
            const uint32_t * __restrict__ b = regs[ins.rb];
            const uint32_t imm = ins.imm;
            switch (ins.op) {{
                case GNO_OP_MOVI:
                    for (uint32_t i = 0; i < len; i++) d[i] = imm;
                    break;
                case GNO_OP_TID:
                    for (uint32_t i = 0; i < len; i++) d[i] = base + i;
                    break;
                case GNO_OP_ADD:
                    for (uint32_t i = 0; i < len; i++) d[i] = a[i] + b[i];
                    break;
                case GNO_OP_SUB:
                    for (uint32_t i = 0; i < len; i++) d[i] = a[i] - b[i];
                    break;
                case GNO_OP_MUL:
                    for (uint32_t i = 0; i < len; i++) d[i] = a[i] * b[i];
                    break;
                case GNO_OP_XOR:
                    for (uint32_t i = 0; i < len; i++) d[i] = a[i] ^ b[i];
                    break;
                case GNO_OP_AND:
                    for (uint32_t i = 0; i < len; i++) d[i] = a[i] & b[i];
                    break;
                case GNO_OP_OR:
                    for (uint32_t i = 0; i < len; i++) d[i] = a[i] | b[i];
                    break;
                case GNO_OP_SHL: {{
                    uint32_t sh = imm & 31u;
                    for (uint32_t i = 0; i < len; i++) d[i] = a[i] << sh;
                    break;
                }}
                case GNO_OP_SHR: {{
                    uint32_t sh = imm & 31u;
                    for (uint32_t i = 0; i < len; i++) d[i] = a[i] >> sh;
                    break;
                }}
                case GNO_OP_CMPLT:
                    for (uint32_t i = 0; i < len; i++) d[i] = (a[i] < b[i]) ? 1u : 0u;
                    break;
                case GNO_OP_CMPEQ:
                    for (uint32_t i = 0; i < len; i++) d[i] = (a[i] == b[i]) ? 1u : 0u;
                    break;
                case GNO_OP_SEL: {{
                    const uint32_t * __restrict__ p = regs[imm & 15u];
                    for (uint32_t i = 0; i < len; i++) d[i] = p[i] ? a[i] : b[i];
                    break;
                }}
                default: break;
            }}
        }}
        uint32_t * __restrict__ dst = out_r0 + base;
        for (uint32_t i = 0; i < len; i++) {{
            uint32_t v = regs[0][i];
            dst[i] = v;
            sum += v;
            xr ^= v;
        }}
    }}
    double dt = _now_us() - t0;
    res->n_tasks = n_tasks;
    res->r0_sum = sum;
    res->r0_xor = xr;
    for (uint32_t i = 0; i < 4; i++) res->sample_r0[i] = (i < n_tasks) ? out_r0[i] : 0u;
    res->elapsed_us = dt;
}}
"""


def _emit_jit_c_for_gnb2(abi_v32_path: Path, insts) -> str:
    decl = ', '.join(f'r{i}=0' for i in range(1, 16))
    lines = [f'        uint32_t r0 = tid, {decl};']
    for op, rd, ra, rb, imm in insts:
        if op == GNO_OP_HALT:
            break
        elif op == GNO_OP_MOVI:  lines.append(f'        r{rd} = {imm}u;')
        elif op == GNO_OP_TID:   lines.append(f'        r{rd} = tid;')
        elif op == GNO_OP_ADD:   lines.append(f'        r{rd} = r{ra} + r{rb};')
        elif op == GNO_OP_SUB:   lines.append(f'        r{rd} = r{ra} - r{rb};')
        elif op == GNO_OP_MUL:   lines.append(f'        r{rd} = r{ra} * r{rb};')
        elif op == GNO_OP_XOR:   lines.append(f'        r{rd} = r{ra} ^ r{rb};')
        elif op == GNO_OP_AND:   lines.append(f'        r{rd} = r{ra} & r{rb};')
        elif op == GNO_OP_OR:    lines.append(f'        r{rd} = r{ra} | r{rb};')
        elif op == GNO_OP_SHL:   lines.append(f'        r{rd} = r{ra} << {imm & 31}u;')
        elif op == GNO_OP_SHR:   lines.append(f'        r{rd} = r{ra} >> {imm & 31}u;')
        elif op == GNO_OP_CMPLT: lines.append(f'        r{rd} = (r{ra} < r{rb}) ? 1u : 0u;')
        elif op == GNO_OP_CMPEQ: lines.append(f'        r{rd} = (r{ra} == r{rb}) ? 1u : 0u;')
        elif op == GNO_OP_SEL:   lines.append(f'        r{rd} = r{imm & 15} ? r{ra} : r{rb};')
    lines.append('        ' + ''.join(f'(void)r{i};' for i in range(1, 16)))
    lines.append('        out_r0[tid] = r0; sum += r0; xr ^= r0;')
    body = '\n'.join(lines)
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v32_path}"
#include <time.h>

static inline double _now_us(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

void gno_exec_gnb2_jit(uint32_t n_tasks,
                       uint32_t * __restrict__ out_r0,
                       GnoExecResult * __restrict__ res) {{
    double t0 = _now_us();
    uint32_t sum = 0, xr = 0;
    for (uint32_t tid = 0; tid < n_tasks; tid++) {{
{body}
    }}
    double dt = _now_us() - t0;
    res->n_tasks = n_tasks;
    res->r0_sum = sum;
    res->r0_xor = xr;
    for (uint32_t i = 0; i < 4; i++) res->sample_r0[i] = (i < n_tasks) ? out_r0[i] : 0u;
    res->elapsed_us = dt;
}}
"""


_V32_LIB = None
_V32_TMP = None
_V32_JIT_CACHE = {}


def _get_v32_exec_lib():
    global _V32_LIB, _V32_TMP
    if _V32_LIB is not None:
        return _V32_LIB
    gcc = shutil.which('gcc')
    if not gcc:
        return None
    abi_h = Path(__file__).resolve().parent / 'kernel_abi_v32.h'
    _V32_TMP = tempfile.TemporaryDirectory(prefix='.gno_v32_build_', dir=str(Path(__file__).resolve().parent))
    c_path = Path(_V32_TMP.name) / 'gno_v32_exec.c'
    so_path = Path(_V32_TMP.name) / 'libgno_v32_exec.so'
    c_path.write_text(_emit_v32_exec_c(abi_h), encoding='utf-8')
    subprocess.run([gcc, '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)],
                   check=True, capture_output=True)
    lib = ctypes.CDLL(str(so_path))
    for fn in (lib.gno_exec_gnb2_interp, lib.gno_exec_gnb2_soa):
        fn.argtypes = [ctypes.POINTER(_CInst), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(_CExecResult)]
    _V32_LIB = lib
    return lib


def _get_v32_jit_fn(bytecode: bytes):
    key = hashlib.sha256(bytecode).hexdigest()
    if key in _V32_JIT_CACHE:
        return _V32_JIT_CACHE[key]
    _get_v32_exec_lib()
    gcc = shutil.which('gcc')
    abi_h = Path(__file__).resolve().parent / 'kernel_abi_v32.h'
    insts = decode_gnb2(bytecode)
    c_path = Path(_V32_TMP.name) / f'jit32_{key[:12]}.c'
    so_path = Path(_V32_TMP.name) / f'jit32_{key[:12]}.so'
    c_path.write_text(_emit_jit_c_for_gnb2(abi_h, insts), encoding='utf-8')
    subprocess.run([gcc, '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)],
                   check=True, capture_output=True)
    lib = ctypes.CDLL(str(so_path))
    lib.gno_exec_gnb2_jit.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(_CExecResult)]
    _V32_JIT_CACHE[key] = lib.gno_exec_gnb2_jit
    return lib.gno_exec_gnb2_jit


def execute_gnb2_native(bytecode: bytes, n_tasks: int = 65536, backend: str = 'jit'):
    lib = _get_v32_exec_lib()
    out_r0 = np.zeros(n_tasks, dtype=np.uint32)
    res = _CExecResult()
    if backend == 'jit':
        _get_v32_jit_fn(bytecode)(n_tasks, out_r0.ctypes.data, ctypes.byref(res))
    else:
        insts = decode_gnb2(bytecode)
        arr = (_CInst * len(insts))(*[_CInst(op, rd, ra, rb, imm) for (op, rd, ra, rb, imm) in insts])
        fn = lib.gno_exec_gnb2_soa if backend == 'soa' else lib.gno_exec_gnb2_interp
        fn(arr, len(insts), n_tasks, out_r0.ctypes.data, ctypes.byref(res))
    return {
        'n_tasks': int(res.n_tasks),
        'r0_sum': int(res.r0_sum),
        'r0_xor': int(res.r0_xor),
        'sample_r0': [int(res.sample_r0[i]) for i in range(min(4, n_tasks))],
        'r0_sha256': hashlib.sha256(out_r0.tobytes()).hexdigest(),
        'elapsed_us': float(res.elapsed_us),
        'backend': backend,
    }


def emit_v32_cuda_megakernel() -> str:
    """Emit unified SM70+ CUDA Megakernel with 16-reg divergence-free predicated GNB2 executor."""
    base = emit_v31_cuda_megakernel().replace('#include "kernel_abi_v31.h"', '#include "kernel_abi_v32.h"')
    extra = """
/* 6. Warp-Divergence-Free Predicated GNO-C (`GNB2`) Executor (16 regs, zero branch divergence) */
extern "C" __global__ void gno_exec_gnb2_predicated_cuda(
    const GnoInst* __restrict__ insts,
    uint32_t       n_insts,
    uint32_t       n_tasks,
    uint32_t*      __restrict__ out_r0)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tasks) return;

    uint32_t regs[GNO_V32_REGS] = {tid};
    for (uint32_t pc = 0; pc < n_insts; pc++) {
        const GnoInst ins = insts[pc];
        if (ins.op == GNO_OP_HALT) break;
        switch (ins.op) {
            case GNO_OP_MOVI:  regs[ins.rd] = ins.imm; break;
            case GNO_OP_TID:   regs[ins.rd] = tid; break;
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
        }
    }
    out_r0[tid] = regs[0];
}
"""
    return base + extra
