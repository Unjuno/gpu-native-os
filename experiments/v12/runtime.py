"""v1.2: Transactional Epoch-Fused Hostless OS (`hostless_v3`)."""
import ctypes
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v03'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v06'))

from machine import REGS
from compiler import _c_type, _c_lit

_v11_spec = importlib.util.spec_from_file_location('v11_runtime', str(Path(__file__).resolve().parents[1] / 'v11' / 'runtime.py'))
_v11_mod = importlib.util.module_from_spec(_v11_spec)
_v11_spec.loader.exec_module(_v11_mod)

HostlessPolicy = _v11_mod.HostlessPolicy
emit_v11_arch_c = _v11_mod.emit_v11_arch_c
pack_v11_buffers = _v11_mod.pack_v11_buffers
os_reference = _v11_mod.os_reference
build_os_apps = _v11_mod.build_os_apps
_emit_sparse_c = _v11_mod._emit_sparse_c


def emit_hostless_v3_c(func_name, bits, checkpoint_waves=4, wave_size=32, max_owners=16):
    ctype = _c_type(bits)
    apps = build_os_apps()

    def load_r(j, idx='i'):
        return f'regs_in[{j} * n + {idx}]'

    def store_r(j, idx='i'):
        return f'regs_out[{j} * n + {idx}]'

    lines = [
        f'void {func_name}(const {ctype} * restrict regs_in, {ctype} * restrict regs_out, const uint32_t * restrict owners, '
        f'const uint8_t * restrict app_ids, uint8_t * restrict ok_out, '
        f'{ctype} * restrict mem, {ctype} * restrict nv_mem, size_t mem_len, '
        f'const uint8_t * restrict acl, size_t n, '
        f'uint32_t * restrict io_tid, {ctype} * restrict io_val, '
        f'uint32_t * restrict child_owner, {ctype} * restrict child_addr, {ctype} * restrict child_tid_mod, '
        f'int crash_after_wave, uint64_t * restrict stats) {{',
        '  size_t io_len = 0, child_cnt = 0;',
        '  uint64_t faults = 0, host_syncs = 1, g_atomics = 0, wal_ckpts = 0, recovered = 0, wal_words = 0;',
        '  size_t nv_io_len = 0, nv_child_cnt = 0, nv_wave = 0;',
        f'  uint64_t rw_mask[{max_owners}], rd_mask[{max_owners}];',
        '  int fast_cap = (mem_len <= 64);',
        '  if (fast_cap) {',
        f'    for (size_t o = 0; o < {max_owners}; o++) {{ rw_mask[o] = 0ULL; rd_mask[o] = 0ULL; }}',
        '    uint32_t max_o = 0;',
        '    for (size_t i = 0; i < n; i++) { if (owners[i] > max_o) max_o = owners[i]; }',
        f'    if (max_o >= {max_owners}) fast_cap = 0;',
        '    else {',
        '      for (uint32_t o = 0; o <= max_o; o++) {',
        '        uint64_t rw = 0ULL, rd = 0ULL;',
        '        const uint8_t *oa = acl + (size_t)o * mem_len;',
        '        for (size_t m = 0; m < mem_len; m++) {',
        '          if ((oa[m] & 3u) == 3u) rw |= (1ULL << m);',
        '          if ((oa[m] & 1u) == 1u) rd |= (1ULL << m);',
        '        }',
        '        rw_mask[o] = rw; rd_mask[o] = rd;',
        '      }',
        '    }',
        '  }',
        f'  {ctype} e_mem[64];',
        '  uint64_t e_dirty = 0ULL, e_atomic_dirty = 0ULL;',
        '  for (size_t m = 0; m < mem_len; m++) { nv_mem[m] = mem[m]; if (m < 64) e_mem[m] = mem[m]; }',
        '  wal_words += mem_len;',
        f'  size_t total_waves = (n + {wave_size - 1}) / {wave_size};',
        '  int crashed_once = 0;',
        '  size_t w = 0;',
        '  while (w < total_waves) {',
        f'    size_t start = w * {wave_size};',
        f'    size_t end = (start + {wave_size} < n) ? (start + {wave_size}) : n;',
        '    if (fast_cap) {',
        '      uint8_t first_app = app_ids[start];',
        '      int homo = 1;',
        '      for (size_t i = start + 1; i < end; i++) { if (app_ids[i] != first_app) { homo = 0; break; } }',
        '      if (homo && first_app == 0) {',
        '        for (size_t i = start; i < end; i++) {',
        f'          {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r3 = {load_r(3)};',
    ]
    lines.extend(_emit_sparse_c(apps['app0_pre'], bits, '          '))
    lines.extend([
        '          r1 ^= r3;',
        '          uint32_t own = owners[i];',
        '          if (r0 >= mem_len || !((rw_mask[own] >> (unsigned)r0) & 1ULL)) { ok_out[i] = 0; faults++; continue; }',
        '          size_t a = (size_t)r0;',
        f'          {ctype} old = e_mem[a];',
        f'          e_mem[a] = ({ctype})(old + r1);',
        '          uint64_t bit = 1ULL << a;',
        '          e_dirty |= bit; e_atomic_dirty |= bit;',
        '          r1 = old;',
    ])
    lines.extend(_emit_sparse_c(apps['app0_post'], bits, '          '))
    lines.extend([
        f'          {store_r(1)} = r1; {store_r(2)} = r2; {store_r(3)} = r3;',
        '          ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        '        }',
        '      } else if (homo && first_app == 1) {',
        '        for (size_t i = start; i < end; i++) {',
        f'          {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r5 = {load_r(5)};',
    ])
    lines.extend(_emit_sparse_c(apps['app1_pre'], bits, '          '))
    lines.extend([
        '          uint32_t own = owners[i];',
        '          if (r0 >= mem_len || !((rw_mask[own] >> (unsigned)r0) & 1ULL)) { ok_out[i] = 0; faults++; continue; }',
        '          size_t a = (size_t)r0;',
        f'          {ctype} old = e_mem[a];',
        f'          {ctype} v = ({ctype})(old + r2 + {_c_lit(5, bits)});',
        f'          e_mem[a] = ({ctype})(r5 + {_c_lit(1, bits)});',
        '          uint64_t bit = 1ULL << a;',
        '          e_dirty |= bit; e_atomic_dirty |= bit;',
        f'          {ctype} r4 = v; r2 ^= r4;',
        f'          {store_r(1)} = r1; {store_r(2)} = r2; {store_r(4)} = r4;',
        '          ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        '        }',
        '      } else if (homo && first_app == 2) {',
        '        for (size_t i = start; i < end; i++) {',
        f'          {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)};',
    ])
    lines.extend(_emit_sparse_c(apps['app2_pre'], bits, '          '))
    lines.extend([
        '          uint32_t own = owners[i];',
        '          if (r0 >= mem_len || !((rw_mask[own] >> (unsigned)r0) & 1ULL)) { ok_out[i] = 0; faults++; continue; }',
        '          size_t a = (size_t)r0;',
        '          e_mem[a] = r1;',
        '          e_dirty |= (1ULL << a);',
        f'          {store_r(1)} = r1;',
        '          ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r1; io_len++;',
        f'          child_owner[child_cnt] = own; child_addr[child_cnt] = r0; child_tid_mod[child_cnt] = ({ctype})i; child_cnt++;',
        '        }',
        '      } else {',
        '        for (size_t i = start; i < end; i++) {',
        '          uint8_t app = app_ids[i]; uint32_t own = owners[i];',
        '          if (app == 0) {',
        f'            {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r3 = {load_r(3)};',
    ])
    lines.extend(_emit_sparse_c(apps['app0_pre'], bits, '            '))
    lines.extend([
        '            r1 ^= r3;',
        '            if (r0 >= mem_len || !((rw_mask[own] >> (unsigned)r0) & 1ULL)) { ok_out[i] = 0; faults++; continue; }',
        '            size_t a = (size_t)r0;',
        f'            {ctype} old = e_mem[a]; e_mem[a] = ({ctype})(old + r1);',
        '            uint64_t bit = 1ULL << a; e_dirty |= bit; e_atomic_dirty |= bit; r1 = old;',
    ])
    lines.extend(_emit_sparse_c(apps['app0_post'], bits, '            '))
    lines.extend([
        f'            {store_r(1)} = r1; {store_r(2)} = r2; {store_r(3)} = r3;',
        '            ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        '          } else if (app == 1) {',
        f'            {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r5 = {load_r(5)};',
    ])
    lines.extend(_emit_sparse_c(apps['app1_pre'], bits, '            '))
    lines.extend([
        '            if (r0 >= mem_len || !((rw_mask[own] >> (unsigned)r0) & 1ULL)) { ok_out[i] = 0; faults++; continue; }',
        '            size_t a = (size_t)r0;',
        f'            {ctype} old = e_mem[a]; {ctype} v = ({ctype})(old + r2 + {_c_lit(5, bits)});',
        f'            e_mem[a] = ({ctype})(r5 + {_c_lit(1, bits)});',
        '            uint64_t bit = 1ULL << a; e_dirty |= bit; e_atomic_dirty |= bit;',
        f'            {ctype} r4 = v; r2 ^= r4;',
        f'            {store_r(1)} = r1; {store_r(2)} = r2; {store_r(4)} = r4;',
        '            ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        '          } else {',
        f'            {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)};',
    ])
    lines.extend(_emit_sparse_c(apps['app2_pre'], bits, '            '))
    lines.extend([
        '            if (r0 >= mem_len || !((rw_mask[own] >> (unsigned)r0) & 1ULL)) { ok_out[i] = 0; faults++; continue; }',
        '            size_t a = (size_t)r0; e_mem[a] = r1; e_dirty |= (1ULL << a);',
        f'            {store_r(1)} = r1; ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r1; io_len++;',
        f'            child_owner[child_cnt] = own; child_addr[child_cnt] = r0; child_tid_mod[child_cnt] = ({ctype})i; child_cnt++;',
        '          }',
        '        }',
        '      }',
        '    } else {',
        '      for (size_t i = start; i < end; i++) {',
        '        uint8_t app = app_ids[i]; uint32_t own = owners[i];',
        '        const uint8_t *own_acl = acl + (size_t)own * mem_len;',
        '        if (app == 0) {',
        f'          {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r3 = {load_r(3)};',
    ])
    lines.extend(_emit_sparse_c(apps['app0_pre'], bits, '          '))
    lines.extend([
        '          r1 ^= r3;',
        '          if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) { ok_out[i] = 0; faults++; continue; }',
        f'          {ctype} old = mem[(size_t)r0]; mem[(size_t)r0] = ({ctype})(old + r1); g_atomics++; r1 = old;',
    ])
    lines.extend(_emit_sparse_c(apps['app0_post'], bits, '          '))
    lines.extend([
        f'          {store_r(1)} = r1; {store_r(2)} = r2; {store_r(3)} = r3;',
        '          ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        '        } else if (app == 1) {',
        f'          {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r5 = {load_r(5)};',
    ])
    lines.extend(_emit_sparse_c(apps['app1_pre'], bits, '          '))
    lines.extend([
        '          if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) { ok_out[i] = 0; faults++; continue; }',
        f'          {ctype} old = mem[(size_t)r0]; {ctype} v = ({ctype})(old + r2 + {_c_lit(5, bits)});',
        f'          mem[(size_t)r0] = ({ctype})(r5 + {_c_lit(1, bits)}); g_atomics++; {ctype} r4 = v; r2 ^= r4;',
        f'          {store_r(1)} = r1; {store_r(2)} = r2; {store_r(4)} = r4;',
        '          ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        '        } else {',
        f'          {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)};',
    ])
    lines.extend(_emit_sparse_c(apps['app2_pre'], bits, '          '))
    lines.extend([
        '          if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) { ok_out[i] = 0; faults++; continue; }',
        '          mem[(size_t)r0] = r1;',
        f'          {store_r(1)} = r1; ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r1; io_len++;',
        f'          child_owner[child_cnt] = own; child_addr[child_cnt] = r0; child_tid_mod[child_cnt] = ({ctype})i; child_cnt++;',
        '        }',
        '      }',
        '    }',
        '    w++;',
        f'    if ((w % {checkpoint_waves} == 0) || (w == total_waves)) {{',
        '      if (fast_cap) {',
        '        uint64_t dm = e_dirty;',
        '        while (dm) {',
        '          int bit = __builtin_ctzll(dm);',
        f'          {ctype} val = e_mem[bit];',
        '          mem[bit] = val; nv_mem[bit] = val;',
        '          dm &= (dm - 1ULL); wal_words++;',
        '        }',
        '        g_atomics += (uint64_t)__builtin_popcountll(e_atomic_dirty);',
        '        e_dirty = 0ULL; e_atomic_dirty = 0ULL;',
        '      } else {',
        '        for (size_t m = 0; m < mem_len; m++) nv_mem[m] = mem[m];',
        '        wal_words += mem_len;',
        '      }',
        '      nv_io_len = io_len; nv_child_cnt = child_cnt; nv_wave = w; wal_ckpts++;',
        '    }',
        '    if (crash_after_wave > 0 && !crashed_once && w == (size_t)crash_after_wave && w < total_waves) {',
        '      crashed_once = 1;',
        '      if (fast_cap) {',
        '        uint64_t dm = e_dirty;',
        '        while (dm) {',
        '          int bit = __builtin_ctzll(dm);',
        '          e_mem[bit] = nv_mem[bit];',
        '          dm &= (dm - 1ULL);',
        '        }',
        '        e_dirty = 0ULL; e_atomic_dirty = 0ULL;',
        '      } else {',
        '        for (size_t m = 0; m < mem_len; m++) mem[m] = nv_mem[m];',
        '      }',
        '      io_len = nv_io_len; child_cnt = nv_child_cnt;',
        f'      recovered = (w - nv_wave) * {wave_size};',
        '      w = nv_wave;',
        '      faults = 0;',
        f'      for (size_t fi = 0; fi < nv_wave * {wave_size}; fi++) {{ if (!ok_out[fi]) faults++; }}',
        '    }',
        '  }',
        '  if (fast_cap) {',
        '    for (size_t c = 0; c < child_cnt; c++) {',
        '      uint32_t own = child_owner[c];',
        f'      {ctype} addr = child_addr[c];',
        '      if (addr >= mem_len || !((rd_mask[own] >> (unsigned)addr) & 1ULL)) { faults++; continue; }',
        f'      {ctype} out_w = ({ctype})(e_mem[(size_t)addr] * {_c_lit(3, bits)} + child_tid_mod[c]);',
        '      io_tid[io_len] = (uint32_t)(n + c); io_val[io_len] = out_w; io_len++;',
        '    }',
        '    wal_ckpts++;',
        '  } else {',
        '    for (size_t c = 0; c < child_cnt; c++) {',
        '      uint32_t own = child_owner[c];',
        f'      {ctype} addr = child_addr[c];',
        '      if (addr >= mem_len || (acl[(size_t)own * mem_len + (size_t)addr] & 1u) != 1u) { faults++; continue; }',
        f'      {ctype} out_w = ({ctype})(mem[(size_t)addr] * {_c_lit(3, bits)} + child_tid_mod[c]);',
        '      io_tid[io_len] = (uint32_t)(n + c); io_val[io_len] = out_w; io_len++;',
        '    }',
        '    for (size_t m = 0; m < mem_len; m++) nv_mem[m] = mem[m];',
        '    wal_words += mem_len; wal_ckpts++;',
        '  }',
        '  if (stats) {',
        '    stats[0] = io_len; stats[1] = child_cnt; stats[2] = faults;',
        '    stats[3] = host_syncs; stats[4] = g_atomics; stats[5] = wal_ckpts;',
        '    stats[6] = recovered; stats[7] = wal_words;',
        '  }',
        '}',
    ])
    return '\n'.join(lines)


def emit_hostless_os_v3_cuda(bits=64):
    ctype = 'unsigned int' if bits == 32 else 'unsigned long long'
    return f'''#include <stdint.h>
#include <stddef.h>

extern "C" __global__ void gpu_native_os_v12(
    const {ctype}* __restrict__ regs_in_soa,
    {ctype}* __restrict__ regs_out_soa,
    const uint32_t* __restrict__ owners,
    const uint8_t* __restrict__ app_ids,
    uint8_t* __restrict__ ok_out,
    {ctype}* __restrict__ mem,
    {ctype}* __restrict__ nv_mem,
    size_t mem_len,
    const uint64_t* __restrict__ rw_masks,
    size_t n,
    unsigned int* __restrict__ os_ctrl,
    uint32_t* __restrict__ io_tid,
    {ctype}* __restrict__ io_val) {{
  __shared__ {ctype} s_mem[64];
  __shared__ unsigned long long s_dirty;
  __shared__ uint64_t s_rw[16];
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;

  if (tid < 64u && tid < mem_len) s_mem[tid] = mem[tid];
  if (tid < 16u) s_rw[tid] = rw_masks[tid];
  if (tid == 0u) s_dirty = 0ULL;
  __syncthreads();

  if (blockIdx.x == 0u && tid == 0u) {{
    os_ctrl[1] = 0u;
    os_ctrl[2] = 0u;
    __threadfence();
    atomicExch(&os_ctrl[0], 1u);
  }}
  while (atomicAdd(&os_ctrl[0], 0u) == 0u) {{}}

  unsigned int base = 0u;
  if (lane == 0u) base = atomicAdd(&os_ctrl[1], 32u);
  base = __shfl_sync(0xffffffffu, base, 0);
  size_t i = (size_t)base + (size_t)lane;
  if (i < n) {{
    {ctype} addr = regs_in_soa[0 * n + i];
    uint32_t own = owners[i];
    uint8_t good = (addr < mem_len && ((s_rw[own] >> (unsigned int)addr) & 1ULL)) ? 1u : 0u;
    if (good && app_ids[i] == 0u) {{
      {ctype} delta = regs_in_soa[1 * n + i];
      {ctype} old = atomicAdd(&s_mem[(size_t)addr], delta);
      atomicOr(&s_dirty, 1ULL << (unsigned int)addr);
      regs_out_soa[1 * n + i] = old;
      unsigned int slot = atomicAdd(&os_ctrl[2], 1u);
      io_tid[slot] = (uint32_t)i;
      io_val[slot] = old;
    }}
    ok_out[i] = good;
  }}
  __syncthreads();
  if (tid < 64u && ((s_dirty >> tid) & 1ULL)) {{
    {ctype} v = s_mem[tid];
    mem[tid] = v;
    nv_mem[tid] = v;
  }}
}}
'''


class V12Library:
    def __init__(self, bits, checkpoint_waves=4, wave_size=32):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self.bits = bits
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v12_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        src = [
            '#include <stdint.h>',
            '#include <stddef.h>',
            emit_v11_arch_c('fn_cpu_centric', 'cpu_centric', bits, HostlessPolicy(wave_size, 'none', 'full', False, checkpoint_waves)),
            emit_v11_arch_c('fn_minimal_cpu', 'minimal_cpu', bits, HostlessPolicy(wave_size, 'none', 'full', False, checkpoint_waves)),
            emit_v11_arch_c('fn_hostless_v1', 'hostless_v1', bits, HostlessPolicy(wave_size, 'xadd_only', 'full', False, checkpoint_waves)),
            emit_v11_arch_c('fn_hostless_v2', 'hostless_v2', bits, HostlessPolicy(wave_size, 'xadd_and_cas', 'dirty_bitmap', True, checkpoint_waves)),
            emit_hostless_v3_c('fn_hostless_v3', bits, checkpoint_waves, wave_size),
        ]
        c_path = tmp / 'os_v12.c'
        so_path = tmp / 'os_v12.so'
        c_path.write_text('\n\n'.join(src) + '\n')
        subprocess.run(['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)], check=True)
        self.lib = ctypes.CDLL(str(so_path))
        self.archs = ('cpu_centric', 'minimal_cpu', 'hostless_v1', 'hostless_v2', 'hostless_v3')
        self.funcs = {}
        for name in self.archs:
            fn = getattr(self.lib, f'fn_{name}')
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_void_p,
            ]
            fn.restype = None
            self.funcs[name] = fn

    def run(self, name, bufs, crash_after_wave=0):
        regs_in, regs_out, owners, apps, ok, mem, nv_mem, acl, io_tid, io_val, c_own, c_addr, c_tid, stats = bufs
        self.funcs[name](
            regs_in.ctypes.data, regs_out.ctypes.data, owners.ctypes.data, apps.ctypes.data, ok.ctypes.data,
            mem.ctypes.data, nv_mem.ctypes.data, len(mem), acl.ctypes.data, len(owners),
            io_tid.ctypes.data, io_val.ctypes.data,
            c_own.ctypes.data, c_addr.ctypes.data, c_tid.ctypes.data,
            crash_after_wave, stats.ctypes.data,
        )

    def close(self):
        self._tmpdir.cleanup()
