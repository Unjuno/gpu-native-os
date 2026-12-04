"""v07: GPU-native CUDA/OpenCL code generation, persistent wave kernel, and C11 warp-coalescing simulator."""
import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v03'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v04'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v06'))

from machine import REGS
from transactions import READ, WRITE
from compiler import (
    CompilePlan,
    validate_plan,
    partition_code,
    affine_to_sparse_terms,
    verify_affine_basis,
    _used_and_written_regs,
    _is_single_xadd,
    _emit_ir_reg_ops,
    _c_type,
    _c_lit,
)


def check_gpu_environment():
    """Probe physical GPU availability without fabricating device results."""
    nvcc = shutil.which('nvcc')
    nvidia_smi = shutil.which('nvidia-smi')
    gpu_name = None
    if nvidia_smi:
        try:
            out = subprocess.check_output(
                [nvidia_smi, '--query-gpu=name', '--format=csv,noheader'],
                text=True,
                timeout=5,
            ).strip()
            gpu_name = out.splitlines()[0] if out else None
        except (OSError, subprocess.SubprocessError):
            gpu_name = None
    return dict(
        nvcc_available=bool(nvcc),
        nvidia_smi_available=bool(nvidia_smi),
        gpu_name=gpu_name,
        physical_gpu_ready=bool(nvcc and gpu_name),
    )


def _cuda_atomic_type(bits):
    return 'unsigned int' if bits == 32 else 'unsigned long long'


def emit_cuda_kernel(func_name, code, bits, plan, persistent=False):
    """Emit a self-contained CUDA C++ kernel (SM70+ warp-coalesced XADD or general rollback tx).

    When persistent=True, emits a GPU-resident persistent wave scheduler loop that pulls
    32-lane waves from a shared device work_head without per-wave host CPU dispatch.
    """
    validate_plan(plan)
    ctype = _cuda_atomic_type(bits)
    is_xadd, xadd_pos = _is_single_xadd(code)
    use_warp_coalesce = plan.split_scan and is_xadd
    load_regs, store_regs = _used_and_written_regs(code) if plan.live_io else (list(range(REGS)), list(range(REGS)))

    lines = [
        '#include <stdint.h>',
        '#include <stddef.h>',
    ]
    if persistent:
        sig = (
            f'extern "C" __global__ void {func_name}({ctype}* __restrict__ regs, '
            f'const uint32_t* __restrict__ owners, uint8_t* __restrict__ ok_out, '
            f'{ctype}* __restrict__ mem, size_t mem_len, const uint8_t* __restrict__ acl, '
            f'size_t n, unsigned int* __restrict__ work_head)'
        )
    else:
        sig = (
            f'extern "C" __global__ void {func_name}({ctype}* __restrict__ regs, '
            f'const uint32_t* __restrict__ owners, uint8_t* __restrict__ ok_out, '
            f'{ctype}* __restrict__ mem, size_t mem_len, const uint8_t* __restrict__ acl, size_t n)'
        )

    lines.append(sig + ' {')
    lines.append('  const unsigned int lane = threadIdx.x & 31u;')
    if persistent:
        lines.append('  while (true) {')
        lines.append('    unsigned int base = 0u;')
        lines.append('    if (lane == 0u) base = atomicAdd(work_head, 32u);')
        lines.append('    base = __shfl_sync(0xffffffffu, base, 0);')
        lines.append('    if ((size_t)base >= n) break;')
        lines.append('    size_t i = (size_t)base + (size_t)lane;')
    else:
        lines.append('  size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;')

    lines.append('  unsigned int active_mask = __ballot_sync(0xffffffffu, i < n);')
    lines.append('  if (i >= n) return;' if not persistent else '  if (i >= n) continue;')

    if plan.layout == 'aos':
        for j in load_regs:
            lines.append(f'  {ctype} r{j} = regs[i * {REGS} + {j}];')
    else:
        for j in load_regs:
            lines.append(f'  {ctype} r{j} = regs[{j} * n + i];')

    if use_warp_coalesce:
        _, addr_reg, val_reg, _ = code[xadd_pos]
        pre_ir = partition_code(code[:xadd_pos], plan.fusion)
        post_ir = partition_code(code[xadd_pos + 1:], plan.fusion)
        for ln in _emit_ir_reg_ops(pre_ir, bits):
            lines.append(ln.replace('uint32_t', ctype).replace('uint64_t', ctype))
        lines.append(f'  {ctype} addr = r{addr_reg};')
        lines.append('  uint32_t own = owners[i];')
        lines.append('  uint8_t good = (addr < mem_len && (acl[(size_t)own * mem_len + (size_t)addr] & 3u) == 3u) ? 1u : 0u;')
        lines.append('  unsigned int valid_mask = __ballot_sync(active_mask, good != 0u);')
        lines.append('  if (good) {')
        lines.append('    // Warp-level atomic coalescing (SM70+): 1 global atomicAdd per unique address per 32-lane warp.')
        lines.append('    unsigned int peer_mask = __match_any_sync(valid_mask, addr);')
        lines.append('    int leader = __ffs(peer_mask) - 1;')
        lines.append(f'    {ctype} my_delta = r{val_reg};')
        lines.append(f'    {ctype} prefix = 0;')
        lines.append(f'    {ctype} total = 0;')
        lines.append('    unsigned int m = peer_mask;')
        lines.append('    while (m) {')
        lines.append('      int src_lane = __ffs(m) - 1;')
        lines.append('      m &= (m - 1u);')
        lines.append(f'      {ctype} d = __shfl_sync(peer_mask, my_delta, src_lane);')
        lines.append('      if ((unsigned int)src_lane < lane) prefix = (' + ctype + ')(prefix + d);')
        lines.append('      total = (' + ctype + ')(total + d);')
        lines.append('    }')
        lines.append(f'    {ctype} base_old = 0;')
        lines.append('    if ((int)lane == leader) base_old = atomicAdd(&mem[(size_t)addr], total);')
        lines.append('    base_old = __shfl_sync(peer_mask, base_old, leader);')
        lines.append(f'    r{val_reg} = ({ctype})(base_old + prefix);')
        for ln in _emit_ir_reg_ops(post_ir, bits):
            lines.append('  ' + ln.replace('uint32_t', ctype).replace('uint64_t', ctype))
        if plan.layout == 'aos':
            for j in store_regs:
                lines.append(f'    regs[i * {REGS} + {j}] = r{j};')
        else:
            for j in store_regs:
                lines.append(f'    regs[{j} * n + i] = r{j};')
        lines.append('  }')
        lines.append('  ok_out[i] = good;')
    else:
        # General single-thread transaction with ACL check and rollback (note: cross-thread ordering requires warp/block lock or dependency level)
        ir = partition_code(code, plan.fusion)
        lines.append('  uint32_t own = owners[i];')
        lines.append('  const uint8_t* own_acl = acl + (size_t)own * mem_len;')
        lines.append('  uint8_t good = 1u;')
        for kind, payload in ir:
            if kind == 'affine':
                for ln in _emit_ir_reg_ops([(kind, payload)], bits):
                    lines.append(ln.replace('uint32_t', ctype).replace('uint64_t', ctype))
            else:
                op, a, b, c = payload
                if op in ('SET', 'MOV', 'ADD', 'SUB', 'ADDI', 'MULI', 'XOR', 'ANDI'):
                    for ln in _emit_ir_reg_ops([('op', payload)], bits):
                        lines.append(ln.replace('uint32_t', ctype).replace('uint64_t', ctype))
                else:
                    addr_expr = f'r{b}' if op == 'LOAD' else f'r{a}'
                    need = READ if op == 'LOAD' else WRITE if op == 'STORE' else (READ | WRITE)
                    lines.append(f'  {{ {ctype} addr = {addr_expr};')
                    lines.append(f'    if (addr >= mem_len || (own_acl[(size_t)addr] & {need}u) != {need}u) {{ good = 0u; goto tx_done; }}')
                    if op == 'LOAD':
                        lines.append(f'    r{a} = mem[(size_t)addr];')
                    elif op == 'STORE':
                        lines.append(f'    mem[(size_t)addr] = r{b};')
                    elif op == 'XADD':
                        lines.append(f'    r{b} = atomicAdd(&mem[(size_t)addr], r{b});')
                    elif op == 'CAS':
                        lines.append(f'    r{b} = atomicCAS(&mem[(size_t)addr], r{b}, r{c});')
                    lines.append('  }')
        lines.append('tx_done:')
        lines.append('  ok_out[i] = good;')
        lines.append('  if (good) {')
        if plan.layout == 'aos':
            for j in store_regs:
                lines.append(f'    regs[i * {REGS} + {j}] = r{j};')
        else:
            for j in store_regs:
                lines.append(f'    regs[{j} * n + i] = r{j};')
        lines.append('  }')

    if persistent:
        lines.append('  }')
    lines.append('}')
    return '\n'.join(lines)


def emit_opencl_kernel(func_name, code, bits, plan):
    """Emit a portable OpenCL C kernel implementing sparse affine fusion + live_io."""
    validate_plan(plan)
    ctype = 'uint' if bits == 32 else 'ulong'
    load_regs, store_regs = _used_and_written_regs(code) if plan.live_io else (list(range(REGS)), list(range(REGS)))
    ir = partition_code(code, plan.fusion)

    lines = []
    if bits == 64:
        lines.append('#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable')
    lines.append(
        f'__kernel void {func_name}(__global {ctype}* regs, __global const uint* owners, '
        f'__global uchar* ok_out, __global {ctype}* mem, ulong mem_len, __global const uchar* acl, ulong n) {{'
    )
    lines.append('  ulong i = (ulong)get_global_id(0);')
    lines.append('  if (i >= n) return;')
    if plan.layout == 'aos':
        for j in load_regs:
            lines.append(f'  {ctype} r{j} = regs[i * {REGS}UL + {j}UL];')
    else:
        for j in load_regs:
            lines.append(f'  {ctype} r{j} = regs[{j}UL * n + i];')
    lines.append('  ulong own = (ulong)owners[i];')
    lines.append('  uchar good = 1;')

    for kind, payload in ir:
        if kind == 'affine':
            for ln in _emit_ir_reg_ops([(kind, payload)], bits):
                lines.append(ln.replace('uint32_t', ctype).replace('uint64_t', ctype).replace('ULL', 'UL'))
        else:
            op, a, b, c = payload
            if op in ('SET', 'MOV', 'ADD', 'SUB', 'ADDI', 'MULI', 'XOR', 'ANDI'):
                for ln in _emit_ir_reg_ops([('op', payload)], bits):
                    lines.append(ln.replace('uint32_t', ctype).replace('uint64_t', ctype).replace('ULL', 'UL'))
            else:
                addr_expr = f'r{b}' if op == 'LOAD' else f'r{a}'
                need = READ if op == 'LOAD' else WRITE if op == 'STORE' else (READ | WRITE)
                lines.append(f'  {{ {ctype} addr = {addr_expr};')
                lines.append(f'    if ((ulong)addr >= mem_len || (acl[own * mem_len + (ulong)addr] & {need}u) != {need}u) {{ good = 0; goto tx_done; }}')
                if op == 'LOAD':
                    lines.append(f'    r{a} = mem[(ulong)addr];')
                elif op == 'STORE':
                    lines.append(f'    mem[(ulong)addr] = r{b};')
                elif op == 'XADD':
                    lines.append(f'    r{b} = atom_add(&mem[(ulong)addr], r{b});')
                elif op == 'CAS':
                    lines.append(f'    r{b} = atom_cmpxchg(&mem[(ulong)addr], r{b}, r{c});')
                lines.append('  }')

    lines.append('tx_done:')
    lines.append('  ok_out[i] = good;')
    lines.append('  if (good) {')
    if plan.layout == 'aos':
        for j in store_regs:
            lines.append(f'    regs[i * {REGS}UL + {j}UL] = r{j};')
    else:
        for j in store_regs:
            lines.append(f'    regs[{j}UL * n + i] = r{j};')
    lines.append('  }')
    lines.append('}')
    return '\n'.join(lines)


def emit_warp_coalesced_c(func_name, code, bits, plan, warp_size=32):
    """CPU-executable C11 exact 32-lane warp-coalescing kernel + architectural counter instrumentation.

    Simulates the exact CUDA warp-level __match_any_sync + exclusive prefix sum + 1 atomic per unique address
    per warp, preserving exact bit-for-bit v04.transactions.reference semantics and counting:
      stats[0] = global_atomics (after warp coalescing)
      stats[1] = naive_atomics (without coalescing)
      stats[2] = reg_bytes_io (actual register bytes loaded + stored)
      stats[3] = faults
    """
    validate_plan(plan)
    ctype = _c_type(bits)
    wbytes = bits // 8
    is_xadd, xadd_pos = _is_single_xadd(code)
    if not is_xadd:
        raise ValueError('warp coalesced kernel requires single-XADD program')
    _, addr_reg, val_reg, _ = code[xadd_pos]
    pre_ir = partition_code(code[:xadd_pos], plan.fusion)
    post_ir = partition_code(code[xadd_pos + 1:], plan.fusion)
    load_regs, store_regs = _used_and_written_regs(code) if plan.live_io else (list(range(REGS)), list(range(REGS)))

    lines = [
        f'void {func_name}({ctype} * restrict regs, const uint32_t * restrict owners, '
        f'uint8_t * restrict ok_out, {ctype} * restrict mem, size_t mem_len, '
        f'const uint8_t * restrict acl, size_t n, uint64_t * restrict stats) {{',
        '  uint64_t g_atomics = 0, n_atomics = 0, faults = 0;',
        f'  {ctype} w_r[{REGS}][{warp_size}];',
        f'  uint8_t w_ok[{warp_size}];',
        f'  uint8_t w_done[{warp_size}];',
        f'  for (size_t base = 0; base < n; base += {warp_size}) {{',
        f'    size_t len = (n - base < {warp_size}) ? (n - base) : {warp_size};',
        '    // Phase 1: SIMD-friendly prefix across warp lanes',
        '    for (size_t lane = 0; lane < len; lane++) {',
        '      size_t i = base + lane;',
    ]
    if plan.layout == 'aos':
        for j in load_regs:
            lines.append(f'      {ctype} r{j} = regs[i * {REGS} + {j}];')
    else:
        for j in load_regs:
            lines.append(f'      {ctype} r{j} = regs[{j} * n + i];')
    for ln in _emit_ir_reg_ops(pre_ir, bits):
        lines.append('  ' + ln)
    for j in load_regs:
        lines.append(f'      w_r[{j}][lane] = r{j};')
    lines.append('      w_done[lane] = 0;')
    lines.append('    }')

    lines.extend([
        '    // Phase 2: ACL check + exact warp-level atomic coalescing (1 atomic per unique addr per warp)',
        '    for (size_t lane = 0; lane < len; lane++) {',
        '      size_t i = base + lane;',
        f'      {ctype} addr = w_r[{addr_reg}][lane];',
        '      uint32_t own = owners[i];',
        '      if (addr >= mem_len || (acl[(size_t)own * mem_len + (size_t)addr] & 3u) != 3u) {',
        '        w_ok[lane] = 0; w_done[lane] = 1; faults++;',
        '      } else {',
        '        w_ok[lane] = 1; n_atomics++;',
        '      }',
        '    }',
        '    for (size_t leader = 0; leader < len; leader++) {',
        '      if (w_done[leader]) continue;',
        f'      {ctype} target = w_r[{addr_reg}][leader];',
        f'      {ctype} total = 0;',
        f'      {ctype} prefixes[{warp_size}];',
        '      for (size_t lane = leader; lane < len; lane++) {',
        f'        if (!w_done[lane] && w_r[{addr_reg}][lane] == target) {{',
        '          prefixes[lane] = total;',
        f'          total = ({ctype})(total + w_r[{val_reg}][lane]);',
        '        }',
        '      }',
        '      // Single coalesced global atomic update for all matching lanes in this warp',
        f'      {ctype} base_old = mem[(size_t)target];',
        f'      mem[(size_t)target] = ({ctype})(base_old + total);',
        '      g_atomics++;',
        '      for (size_t lane = leader; lane < len; lane++) {',
        f'        if (!w_done[lane] && w_r[{addr_reg}][lane] == target) {{',
        f'          w_r[{val_reg}][lane] = ({ctype})(base_old + prefixes[lane]);',
        '          w_done[lane] = 1;',
        '        }',
        '      }',
        '    }',
        '    // Phase 3: suffix register ops & commit only authorized lanes',
        '    for (size_t lane = 0; lane < len; lane++) {',
        '      size_t i = base + lane;',
        '      uint8_t good = w_ok[lane];',
        '      ok_out[i] = good;',
        '      if (!good) continue;',
    ])
    for j in load_regs:
        lines.append(f'      {ctype} r{j} = w_r[{j}][lane];')
    for ln in _emit_ir_reg_ops(post_ir, bits):
        lines.append('  ' + ln)
    if plan.layout == 'aos':
        for j in store_regs:
            lines.append(f'      regs[i * {REGS} + {j}] = r{j};')
    else:
        for j in store_regs:
            lines.append(f'      regs[{j} * n + i] = r{j};')
    lines.extend([
        '    }',
        '  }',
        '  if (stats) {',
        '    stats[0] = g_atomics;',
        '    stats[1] = n_atomics;',
        f'    stats[2] = (uint64_t)n * (uint64_t)({len(load_regs)} * {wbytes}) + (uint64_t)(n - faults) * (uint64_t)({len(store_regs)} * {wbytes});',
        '    stats[3] = faults;',
        '  }',
        '}',
    ])
    return '\n'.join(lines)


class WarpSimLibrary:
    """Compiles warp-coalesced C11 kernels for exact CPU verification and architectural counter measurement."""

    def __init__(self, specs):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v07_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        src = ['#include <stdint.h>', '#include <stddef.h>']
        self.names = []
        for name, code, bits, plan in specs:
            src.append(emit_warp_coalesced_c(name, code, bits, plan))
            self.names.append(name)
        c_path = tmp / 'warp_sim.c'
        so_path = tmp / 'warp_sim.so'
        c_path.write_text('\n\n'.join(src) + '\n')
        subprocess.run(['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)], check=True)
        self.lib = ctypes.CDLL(str(so_path))
        self.funcs = {}
        for name in self.names:
            fn = getattr(self.lib, name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            fn.restype = None
            self.funcs[name] = fn

    def run(self, name, regs_buf, owners_buf, ok_buf, mem_buf, acl_buf, stats_buf):
        self.funcs[name](
            regs_buf.ctypes.data,
            owners_buf.ctypes.data,
            ok_buf.ctypes.data,
            mem_buf.ctypes.data,
            len(mem_buf),
            acl_buf.ctypes.data,
            len(owners_buf),
            stats_buf.ctypes.data,
        )

    def close(self):
        self._tmpdir.cleanup()
