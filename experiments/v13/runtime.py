"""v1.3: AVX-512 Wave-Vectorized + Capability-Subsumption Transactional Epoch Hostless OS (`hostless_v4`)."""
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
from compiler import _c_type, _c_lit, affine_to_sparse_terms, verify_affine_basis

_v12_spec = importlib.util.spec_from_file_location('v12_runtime', str(Path(__file__).resolve().parents[1] / 'v12' / 'runtime.py'))
_v12_mod = importlib.util.module_from_spec(_v12_spec)
_v12_spec.loader.exec_module(_v12_mod)

HostlessPolicy = _v12_mod.HostlessPolicy
emit_v11_arch_c = _v12_mod.emit_v11_arch_c
emit_hostless_v3_c = _v12_mod.emit_hostless_v3_c
pack_v11_buffers = _v12_mod.pack_v11_buffers
os_reference = _v12_mod.os_reference
build_os_apps = _v12_mod.build_os_apps
_emit_sparse_c = _v12_mod._emit_sparse_c


def emit_hostless_v4_c(func_name, bits, checkpoint_waves=4, wave_size=32, max_owners=16):
    ctype = _c_type(bits)
    apps = build_os_apps()

    for k, ops in apps.items():
        ok, ce = verify_affine_basis(ops, bits)
        if not ok:
            raise AssertionError(f'v13 basis proof failed on {k}: {ce}')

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
        f'  _Alignas(64) {ctype} s_r1[{wave_size}], s_r2[{wave_size}], s_r3[{wave_size}];',
        f'  _Alignas(64) {ctype} o_r1[{wave_size}], o_r2[{wave_size}], o_r3[{wave_size}];',
        f'  _Alignas(64) uint8_t s_ok[{wave_size}];',
        f'  const {ctype} * restrict R0 = regs_in;',
        f'  const {ctype} * restrict R1 = regs_in + n;',
        f'  const {ctype} * restrict R2 = regs_in + 2 * n;',
        f'  const {ctype} * restrict R3 = regs_in + 3 * n;',
        f'  const {ctype} * restrict R5 = regs_in + 5 * n;',
        f'  {ctype} * restrict W1 = regs_out + n;',
        f'  {ctype} * restrict W2 = regs_out + 2 * n;',
        f'  {ctype} * restrict W3 = regs_out + 3 * n;',
        f'  {ctype} * restrict W4 = regs_out + 4 * n;',
        f'  size_t total_waves = (n + {wave_size - 1}) / {wave_size};',
        '  int crashed_once = 0;',
        '  size_t w = 0;',
        '  while (w < total_waves) {',
        f'    size_t start = w * {wave_size};',
        f'    size_t end = (start + {wave_size} < n) ? (start + {wave_size}) : n;',
        '    size_t len = end - start;',
        '    if (fast_cap) {',
        '      uint8_t first_app = app_ids[start];',
        '      int homo = 1;',
        '      for (size_t i = start + 1; i < end; i++) { if (app_ids[i] != first_app) { homo = 0; break; } }',
        '      if (homo && first_app == 0) {',
        '        for (size_t lane = 0; lane < len; lane++) {',
        '          size_t i = start + lane;',
        f'          {ctype} r1 = R1[i], r2 = R2[i], r3 = R3[i];',
    ]
    lines.extend(_emit_sparse_c(apps['app0_pre'], bits, '          '))
    lines.extend([
        '          s_r1[lane] = r1 ^ r3; s_r2[lane] = r2; s_r3[lane] = r3;',
        '        }',
        f'        {ctype} u_addr = R0[start];',
        '        int fast_u = (u_addr < mem_len);',
        '        if (fast_u) {',
        '          uint64_t u_bit = 1ULL << (unsigned)u_addr;',
        '          for (size_t lane = 0; lane < len; lane++) {',
        '            size_t i = start + lane;',
        '            if (R0[i] != u_addr || !(rw_mask[owners[i]] & u_bit)) { fast_u = 0; break; }',
        '          }',
        '        }',
        '        if (fast_u) {',
        '          size_t a = (size_t)u_addr;',
        f'          {ctype} cur = e_mem[a];',
        '          for (size_t lane = 0; lane < len; lane++) {',
        f'            {ctype} d = s_r1[lane];',
        '            s_r1[lane] = cur;',
        f'            cur = ({ctype})(cur + d);',
        '          }',
        '          e_mem[a] = cur;',
        '          uint64_t bit = 1ULL << a;',
        '          e_dirty |= bit; e_atomic_dirty |= bit;',
        '          for (size_t lane = 0; lane < len; lane++) {',
        f'            {ctype} r1 = s_r1[lane], r2 = s_r2[lane], r3 = s_r3[lane];',
    ])
    lines.extend(_emit_sparse_c(apps['app0_post'], bits, '            '))
    lines.extend([
        '            size_t i = start + lane;',
        '            W1[i] = r1; W2[i] = r2; W3[i] = r3;',
        '            ok_out[i] = 1;',
        '            io_tid[io_len + lane] = (uint32_t)i;',
        '            io_val[io_len + lane] = r2;',
        '          }',
        '          io_len += len;',
        '        } else {',
        '          uint64_t w_dirty = 0ULL;',
        '          for (size_t lane = 0; lane < len; lane++) {',
        '            size_t i = start + lane;',
        f'            {ctype} r0 = R0[i];',
        '            if (r0 >= mem_len || !((rw_mask[owners[i]] >> (unsigned)r0) & 1ULL)) {',
        '              s_ok[lane] = 0; faults++; continue;',
        '            }',
        '            size_t a = (size_t)r0;',
        f'            {ctype} old = e_mem[a];',
        f'            e_mem[a] = ({ctype})(old + s_r1[lane]);',
        '            s_r1[lane] = old; s_ok[lane] = 1;',
        '            w_dirty |= (1ULL << a);',
        '          }',
        '          e_dirty |= w_dirty; e_atomic_dirty |= w_dirty;',
        '          for (size_t lane = 0; lane < len; lane++) {',
        f'            {ctype} r1 = s_r1[lane], r2 = s_r2[lane], r3 = s_r3[lane];',
    ])
    lines.extend(_emit_sparse_c(apps['app0_post'], bits, '            '))
    lines.extend([
        '            o_r1[lane] = r1; o_r2[lane] = r2; o_r3[lane] = r3;',
        '          }',
        '          for (size_t lane = 0; lane < len; lane++) {',
        '            size_t i = start + lane;',
        '            uint8_t okv = s_ok[lane];',
        '            ok_out[i] = okv;',
        '            if (!okv) continue;',
        '            W1[i] = o_r1[lane]; W2[i] = o_r2[lane]; W3[i] = o_r3[lane];',
        '            io_tid[io_len] = (uint32_t)i; io_val[io_len] = o_r2[lane]; io_len++;',
        '          }',
        '        }',
        '      } else if (homo && first_app == 1) {',
        '        for (size_t lane = 0; lane < len; lane++) {',
        '          size_t i = start + lane;',
        f'          {ctype} r1 = R1[i], r2 = R2[i];',
    ])
    lines.extend(_emit_sparse_c(apps['app1_pre'], bits, '          '))
    lines.extend([
        '          s_r1[lane] = r1; s_r2[lane] = r2;',
        '        }',
        '        uint64_t w_dirty = 0ULL;',
        '        for (size_t lane = 0; lane < len; lane++) {',
        '          size_t i = start + lane;',
        f'          {ctype} r0 = R0[i];',
        '          if (r0 >= mem_len || !((rw_mask[owners[i]] >> (unsigned)r0) & 1ULL)) { ok_out[i] = 0; faults++; continue; }',
        '          size_t a = (size_t)r0;',
        f'          {ctype} old = e_mem[a];',
        f'          {ctype} v = ({ctype})(old + s_r2[lane] + {_c_lit(5, bits)});',
        f'          e_mem[a] = ({ctype})(R5[i] + {_c_lit(1, bits)});',
        '          w_dirty |= (1ULL << a);',
        f'          {ctype} out2 = s_r2[lane] ^ v;',
        '          W1[i] = s_r1[lane]; W2[i] = out2; W4[i] = v;',
        '          ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = out2; io_len++;',
        '        }',
        '        e_dirty |= w_dirty; e_atomic_dirty |= w_dirty;',
        '      } else if (homo && first_app == 2) {',
        '        for (size_t lane = 0; lane < len; lane++) {',
        '          size_t i = start + lane;',
        f'          {ctype} r1 = R1[i], r2 = R2[i];',
    ])
    lines.extend(_emit_sparse_c(apps['app2_pre'], bits, '          '))
    lines.extend([
        '          s_r1[lane] = r1;',
        '        }',
        '        uint64_t w_dirty = 0ULL;',
        '        for (size_t lane = 0; lane < len; lane++) {',
        '          size_t i = start + lane;',
        f'          {ctype} r0 = R0[i]; uint32_t own = owners[i];',
        '          if (r0 >= mem_len || !((rw_mask[own] >> (unsigned)r0) & 1ULL)) { ok_out[i] = 0; faults++; continue; }',
        '          size_t a = (size_t)r0;',
        f'          {ctype} r1 = s_r1[lane];',
        '          e_mem[a] = r1; w_dirty |= (1ULL << a);',
        '          W1[i] = r1; ok_out[i] = 1;',
        '          io_tid[io_len] = (uint32_t)i; io_val[io_len] = r1; io_len++;',
        f'          child_owner[child_cnt] = own; child_addr[child_cnt] = r0; child_tid_mod[child_cnt] = ({ctype})i; child_cnt++;',
        '        }',
        '        e_dirty |= w_dirty;',
        '      } else {',
        '        for (size_t i = start; i < end; i++) {',
        '          uint8_t app = app_ids[i]; uint32_t own = owners[i];',
        '          if (app == 0) {',
        f'            {ctype} r0 = R0[i], r1 = R1[i], r2 = R2[i], r3 = R3[i];',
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
        '            W1[i] = r1; W2[i] = r2; W3[i] = r3;',
        '            ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        '          } else if (app == 1) {',
        f'            {ctype} r0 = R0[i], r1 = R1[i], r2 = R2[i], r5 = R5[i];',
    ])
    lines.extend(_emit_sparse_c(apps['app1_pre'], bits, '            '))
    lines.extend([
        '            if (r0 >= mem_len || !((rw_mask[own] >> (unsigned)r0) & 1ULL)) { ok_out[i] = 0; faults++; continue; }',
        '            size_t a = (size_t)r0;',
        f'            {ctype} old = e_mem[a]; {ctype} v = ({ctype})(old + r2 + {_c_lit(5, bits)});',
        f'            e_mem[a] = ({ctype})(r5 + {_c_lit(1, bits)});',
        '            uint64_t bit = 1ULL << a; e_dirty |= bit; e_atomic_dirty |= bit;',
        f'            {ctype} r4 = v; r2 ^= r4;',
        '            W1[i] = r1; W2[i] = r2; W4[i] = r4;',
        '            ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        '          } else {',
        f'            {ctype} r0 = R0[i], r1 = R1[i], r2 = R2[i];',
    ])
    lines.extend(_emit_sparse_c(apps['app2_pre'], bits, '            '))
    lines.extend([
        '            if (r0 >= mem_len || !((rw_mask[own] >> (unsigned)r0) & 1ULL)) { ok_out[i] = 0; faults++; continue; }',
        '            size_t a = (size_t)r0; e_mem[a] = r1; e_dirty |= (1ULL << a);',
        '            W1[i] = r1; ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r1; io_len++;',
        f'            child_owner[child_cnt] = own; child_addr[child_cnt] = r0; child_tid_mod[child_cnt] = ({ctype})i; child_cnt++;',
        '          }',
        '        }',
        '      }',
        '    } else {',
        '      for (size_t i = start; i < end; i++) {',
        '        uint8_t app = app_ids[i]; uint32_t own = owners[i];',
        '        const uint8_t *own_acl = acl + (size_t)own * mem_len;',
        '        if (app == 0) {',
        f'          {ctype} r0 = R0[i], r1 = R1[i], r2 = R2[i], r3 = R3[i];',
    ])
    lines.extend(_emit_sparse_c(apps['app0_pre'], bits, '          '))
    lines.extend([
        '          r1 ^= r3;',
        '          if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) { ok_out[i] = 0; faults++; continue; }',
        f'          {ctype} old = mem[(size_t)r0]; mem[(size_t)r0] = ({ctype})(old + r1); g_atomics++; r1 = old;',
    ])
    lines.extend(_emit_sparse_c(apps['app0_post'], bits, '          '))
    lines.extend([
        '          W1[i] = r1; W2[i] = r2; W3[i] = r3;',
        '          ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        '        } else if (app == 1) {',
        f'          {ctype} r0 = R0[i], r1 = R1[i], r2 = R2[i], r5 = R5[i];',
    ])
    lines.extend(_emit_sparse_c(apps['app1_pre'], bits, '          '))
    lines.extend([
        '          if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) { ok_out[i] = 0; faults++; continue; }',
        f'          {ctype} old = mem[(size_t)r0]; {ctype} v = ({ctype})(old + r2 + {_c_lit(5, bits)});',
        f'          mem[(size_t)r0] = ({ctype})(r5 + {_c_lit(1, bits)}); g_atomics++; {ctype} r4 = v; r2 ^= r4;',
        '          W1[i] = r1; W2[i] = r2; W4[i] = r4;',
        '          ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        '        } else {',
        f'          {ctype} r0 = R0[i], r1 = R1[i], r2 = R2[i];',
    ])
    lines.extend(_emit_sparse_c(apps['app2_pre'], bits, '          '))
    lines.extend([
        '          if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) { ok_out[i] = 0; faults++; continue; }',
        '          mem[(size_t)r0] = r1;',
        '          W1[i] = r1; ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r1; io_len++;',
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
        f'      {ctype} out_w = ({ctype})(e_mem[(size_t)child_addr[c]] * {_c_lit(3, bits)} + child_tid_mod[c]);',
        '      io_tid[io_len + c] = (uint32_t)(n + c);',
        '      io_val[io_len + c] = out_w;',
        '    }',
        '    io_len += child_cnt;',
        '    wal_ckpts++;',
        '  } else {',
        '    for (size_t c = 0; c < child_cnt; c++) {',
        f'      {ctype} out_w = ({ctype})(mem[(size_t)child_addr[c]] * {_c_lit(3, bits)} + child_tid_mod[c]);',
        '      io_tid[io_len + c] = (uint32_t)(n + c);',
        '      io_val[io_len + c] = out_w;',
        '    }',
        '    io_len += child_cnt;',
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


class V13Library:
    def __init__(self, bits, checkpoint_waves=4, wave_size=32):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self.bits = bits
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v13_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        src = [
            '#include <stdint.h>',
            '#include <stddef.h>',
            emit_v11_arch_c('fn_cpu_centric', 'cpu_centric', bits, HostlessPolicy(wave_size, 'none', 'full', False, checkpoint_waves)),
            emit_v11_arch_c('fn_minimal_cpu', 'minimal_cpu', bits, HostlessPolicy(wave_size, 'none', 'full', False, checkpoint_waves)),
            emit_v11_arch_c('fn_hostless_v1', 'hostless_v1', bits, HostlessPolicy(wave_size, 'xadd_only', 'full', False, checkpoint_waves)),
            emit_v11_arch_c('fn_hostless_v2', 'hostless_v2', bits, HostlessPolicy(wave_size, 'xadd_and_cas', 'dirty_bitmap', True, checkpoint_waves)),
            emit_hostless_v3_c('fn_hostless_v3', bits, checkpoint_waves, wave_size),
            emit_hostless_v4_c('fn_hostless_v4', bits, checkpoint_waves, wave_size),
        ]
        c_path = tmp / 'os_v13.c'
        so_path = tmp / 'os_v13.so'
        c_path.write_text('\n\n'.join(src) + '\n')
        res = subprocess.run(
            ['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', '-fopt-info-vec-optimized', str(c_path), '-o', str(so_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        self.vec_notes = [line for line in res.stderr.splitlines() if 'vectorized' in line]
        self.lib = ctypes.CDLL(str(so_path))
        self.archs = ('cpu_centric', 'minimal_cpu', 'hostless_v1', 'hostless_v2', 'hostless_v3', 'hostless_v4')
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
