"""v1.1: Hostless GPU-Native OS Deep Optimization.

Addresses the three measured bottlenecks in v1.0 `hostless`:
1. O(W) Uniform-Address Fast-Path + Direct-Bucket Warp Coalescing for APP_XADD (replaces O(W^2) peer scan).
2. O(W) Intra-Warp Store-Forwarding Coalescing for APP_TX_CAS (coalesces stateful RMW+CAS per unique address).
3. Dirty-Bitmap Incremental WAL Checkpointing (persists only mutated memory words via __builtin_ctzll).
4. Autotunable execution policy space (wave_size, coalesce_mode, wal_mode, checkpoint_waves) evaluated
   under equal-budget Random vs. Evolution vs. UCB-Surrogate search.
"""
import ctypes
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

import importlib.util

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v03'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v06'))

from machine import REGS
from compiler import _c_type, _c_lit

_v10_spec = importlib.util.spec_from_file_location('v10_runtime', str(Path(__file__).resolve().parents[1] / 'v10' / 'runtime.py'))
_v10_mod = importlib.util.module_from_spec(_v10_spec)
_v10_spec.loader.exec_module(_v10_mod)
OSTask = _v10_mod.OSTask
APP_XADD = _v10_mod.APP_XADD
APP_TX_CAS = _v10_mod.APP_TX_CAS
APP_SPAWN = _v10_mod.APP_SPAWN
APP_CHILD = _v10_mod.APP_CHILD
build_os_apps = _v10_mod.build_os_apps
os_reference = _v10_mod.os_reference
_emit_sparse_c = _v10_mod._emit_sparse_c
_emit_direct_c = _v10_mod._emit_direct_c


@dataclass(frozen=True)
class HostlessPolicy:
    wave_size: int = 32
    coalesce_mode: str = 'xadd_and_cas'  # 'none' | 'xadd_only' | 'xadd_and_cas'
    wal_mode: str = 'dirty_bitmap'       # 'full' | 'dirty_bitmap'
    uniform_fastpath: bool = True
    checkpoint_waves: int = 4

    def key(self):
        return (self.wave_size, self.coalesce_mode, self.wal_mode, self.uniform_fastpath, self.checkpoint_waves)


def emit_v11_arch_c(func_name, arch, bits, policy=None):
    """Emit C11 kernel with 8-element stats:
    stats[0]=io_len, [1]=spawned_children, [2]=faults, [3]=host_syncs,
    [4]=global_atomics, [5]=wal_checkpoints, [6]=recovered_tasks, [7]=wal_words_copied
    """
    if policy is None:
        policy = HostlessPolicy()
    ctype = _c_type(bits)
    apps = build_os_apps()
    wave_size = policy.wave_size
    checkpoint_waves = policy.checkpoint_waves
    use_soa = arch in ('minimal_cpu', 'hostless_v1', 'hostless_v2')
    use_fused = arch in ('minimal_cpu', 'hostless_v1', 'hostless_v2')
    emit_aff = _emit_sparse_c if use_fused else _emit_direct_c

    def load_r(j, idx='i'):
        return f'regs_in[{j} * n + {idx}]' if use_soa else f'regs_in[{idx} * {REGS} + {j}]'

    def store_r(j, idx='i'):
        return f'regs_out[{j} * n + {idx}]' if use_soa else f'regs_out[{idx} * {REGS} + {j}]'

    use_dirty_wal = (arch == 'hostless_v2' and policy.wal_mode == 'dirty_bitmap')

    def mark_dirty(addr_expr):
        if use_dirty_wal:
            return f'if ({addr_expr} < 64u) dirty_mask |= (1ULL << ({addr_expr})); else dirty_hi = 1;'
        return ''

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
        '  for (size_t m = 0; m < mem_len; m++) nv_mem[m] = mem[m];',
        '  wal_words += mem_len;',
    ]
    if use_dirty_wal:
        lines.append('  uint64_t dirty_mask = 0ULL; int dirty_hi = 0;')
    if arch == 'hostless_v2':
        lines.extend([
            f'  {ctype} b_sum[64], b_base[64], b_cur[64];',
            '  uint8_t b_seen[64];',
            '  for (int bi = 0; bi < 64; bi++) b_seen[bi] = 0;',
            '  uint8_t touched[64];',
        ])

    lines.extend([
        f'  size_t total_waves = (n + {wave_size - 1}) / {wave_size};',
        '  int crashed_once = 0;',
        '  size_t w = 0;',
        '  while (w < total_waves) {',
        f'    size_t start = w * {wave_size};',
        f'    size_t end = (start + {wave_size} < n) ? (start + {wave_size}) : n;',
    ])

    if arch == 'cpu_centric':
        lines.append('    host_syncs++;')
    elif arch == 'minimal_cpu':
        lines.append('    int has_irregular = 0;')
        lines.append('    for (size_t i = start; i < end; i++) { if (app_ids[i] == 1) { has_irregular = 1; break; } }')
        lines.append('    if (has_irregular) host_syncs++;')

    if arch == 'hostless_v1':
        lines.extend([
            '    int all_xadd = 1;',
            '    for (size_t i = start; i < end; i++) { if (app_ids[i] != 0) { all_xadd = 0; break; } }',
            '    if (all_xadd) {',
            f'      {ctype} w_addr[{wave_size}], w_delta[{wave_size}], w_r2[{wave_size}], w_r3[{wave_size}];',
            f'      uint8_t w_ok[{wave_size}], w_done[{wave_size}];',
            '      size_t len = end - start;',
            '      for (size_t lane = 0; lane < len; lane++) {',
            '        size_t i = start + lane;',
            f'        {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r3 = {load_r(3)};',
        ])
        lines.extend(emit_aff(apps['app0_pre'], bits, '        '))
        lines.extend([
            '        r1 ^= r3;',
            '        w_addr[lane] = r0; w_delta[lane] = r1; w_r2[lane] = r2; w_r3[lane] = r3; w_done[lane] = 0;',
            '        uint32_t own = owners[i];',
            '        if (r0 >= mem_len || (acl[(size_t)own * mem_len + (size_t)r0] & 3u) != 3u) {',
            '          w_ok[lane] = 0; w_done[lane] = 1; faults++;',
            '        } else { w_ok[lane] = 1; }',
            '      }',
            '      for (size_t leader = 0; leader < len; leader++) {',
            '        if (w_done[leader]) continue;',
            f'        {ctype} target = w_addr[leader], total = 0;',
            f'        {ctype} pref[{wave_size}];',
            '        for (size_t lane = leader; lane < len; lane++) {',
            f'          if (!w_done[lane] && w_addr[lane] == target) {{ pref[lane] = total; total = ({ctype})(total + w_delta[lane]); }}',
            '        }',
            f'        {ctype} base_old = mem[(size_t)target];',
            f'        mem[(size_t)target] = ({ctype})(base_old + total);',
            '        g_atomics++;',
            '        for (size_t lane = leader; lane < len; lane++) {',
            f'          if (!w_done[lane] && w_addr[lane] == target) {{ w_delta[lane] = ({ctype})(base_old + pref[lane]); w_done[lane] = 1; }}',
            '        }',
            '      }',
            '      for (size_t lane = 0; lane < len; lane++) {',
            '        size_t i = start + lane;',
            '        ok_out[i] = w_ok[lane];',
            '        if (!w_ok[lane]) continue;',
            f'        {ctype} r1 = w_delta[lane], r2 = w_r2[lane], r3 = w_r3[lane];',
        ])
        lines.extend(emit_aff(apps['app0_post'], bits, '        '))
        lines.extend([
            f'        {store_r(1)} = r1; {store_r(2)} = r2; {store_r(3)} = r3;',
            '        io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
            '      }',
            '    } else {',
        ])
        ind = '      '
    elif arch == 'hostless_v2':
        lines.extend([
            '    uint8_t first_app = app_ids[start];',
            '    int homo = 1;',
            '    for (size_t i = start + 1; i < end; i++) { if (app_ids[i] != first_app) { homo = 0; break; } }',
            '    size_t len = end - start;',
        ])
        if policy.coalesce_mode in ('xadd_only', 'xadd_and_cas'):
            lines.extend([
                '    if (homo && first_app == 0 && mem_len <= 64) {',
                f'      {ctype} w_addr[{wave_size}], w_pref[{wave_size}], w_r2[{wave_size}], w_r3[{wave_size}];',
                f'      uint8_t w_ok[{wave_size}];',
            ])
            if policy.uniform_fastpath:
                lines.extend([
                    f'      {ctype} u_addr = {load_r(0, "start")};',
                    '      int all_same = 1;',
                    f'      {ctype} u_total = 0;',
                    '      size_t n_touched = 0;',
                    '      for (size_t lane = 0; lane < len; lane++) {',
                    '        size_t i = start + lane;',
                    f'        {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r3 = {load_r(3)};',
                ])
                lines.extend(emit_aff(apps['app0_pre'], bits, '        '))
                lines.extend([
                    '        r1 ^= r3;',
                    '        uint32_t own = owners[i];',
                    '        if (r0 >= mem_len || (acl[(size_t)own * mem_len + (size_t)r0] & 3u) != 3u) {',
                    '          w_ok[lane] = 0; faults++; continue;',
                    '        }',
                    '        w_ok[lane] = 1; w_addr[lane] = r0; w_r2[lane] = r2; w_r3[lane] = r3;',
                    '        if (all_same && r0 == u_addr) {',
                    f'          w_pref[lane] = u_total; u_total = ({ctype})(u_total + r1);',
                    '        } else {',
                    '          if (all_same) {',
                    '            all_same = 0;',
                    '            if (u_addr < mem_len && u_total != 0) {',
                    '              b_seen[(size_t)u_addr] = 1; b_sum[(size_t)u_addr] = u_total; touched[n_touched++] = (uint8_t)u_addr;',
                    '            } else if (lane > 0) {',
                    '              for (size_t pl = 0; pl < lane; pl++) {',
                    '                if (w_ok[pl]) { b_seen[(size_t)u_addr] = 1; b_sum[(size_t)u_addr] = 0; touched[n_touched++] = (uint8_t)u_addr; break; }',
                    '              }',
                    '            }',
                    '          }',
                    '          size_t a = (size_t)r0;',
                    '          if (!b_seen[a]) { b_seen[a] = 1; b_sum[a] = 0; touched[n_touched++] = (uint8_t)a; }',
                    f'          w_pref[lane] = b_sum[a]; b_sum[a] = ({ctype})(b_sum[a] + r1);',
                    '        }',
                    '      }',
                    '      if (all_same) {',
                    '        int any_valid = 0;',
                    '        for (size_t lane = 0; lane < len; lane++) { if (w_ok[lane]) { any_valid = 1; break; } }',
                    '        if (any_valid) {',
                    '          size_t a = (size_t)u_addr;',
                    f'          {ctype} base_old = mem[a];',
                    f'          mem[a] = ({ctype})(base_old + u_total);',
                    '          g_atomics++;',
                    f'          {mark_dirty("a")}',
                    '          for (size_t lane = 0; lane < len; lane++) {',
                    '            size_t i = start + lane;',
                    '            ok_out[i] = w_ok[lane];',
                    '            if (!w_ok[lane]) continue;',
                    f'            {ctype} r1 = ({ctype})(base_old + w_pref[lane]), r2 = w_r2[lane], r3 = w_r3[lane];',
                ])
                lines.extend(emit_aff(apps['app0_post'], bits, '            '))
                lines.extend([
                    f'            {store_r(1)} = r1; {store_r(2)} = r2; {store_r(3)} = r3;',
                    '            io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
                    '          }',
                    '        } else {',
                    '          for (size_t lane = 0; lane < len; lane++) ok_out[start + lane] = 0;',
                    '        }',
                    '      } else {',
                    '        for (size_t k = 0; k < n_touched; k++) {',
                    '          size_t a = touched[k];',
                    f'          b_base[a] = mem[a]; mem[a] = ({ctype})(b_base[a] + b_sum[a]);',
                    '          g_atomics++; b_seen[a] = 0;',
                    f'          {mark_dirty("a")}',
                    '        }',
                    '        for (size_t lane = 0; lane < len; lane++) {',
                    '          size_t i = start + lane;',
                    '          ok_out[i] = w_ok[lane];',
                    '          if (!w_ok[lane]) continue;',
                    f'          {ctype} r1 = ({ctype})(b_base[(size_t)w_addr[lane]] + w_pref[lane]), r2 = w_r2[lane], r3 = w_r3[lane];',
                ])
                lines.extend(emit_aff(apps['app0_post'], bits, '          '))
                lines.extend([
                    f'          {store_r(1)} = r1; {store_r(2)} = r2; {store_r(3)} = r3;',
                    '          io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
                    '        }',
                    '      }',
                ])
            else:
                lines.extend([
                    '      size_t n_touched = 0;',
                    '      for (size_t lane = 0; lane < len; lane++) {',
                    '        size_t i = start + lane;',
                    f'        {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r3 = {load_r(3)};',
                ])
                lines.extend(emit_aff(apps['app0_pre'], bits, '        '))
                lines.extend([
                    '        r1 ^= r3;',
                    '        uint32_t own = owners[i];',
                    '        if (r0 >= mem_len || (acl[(size_t)own * mem_len + (size_t)r0] & 3u) != 3u) {',
                    '          w_ok[lane] = 0; faults++; continue;',
                    '        }',
                    '        size_t a = (size_t)r0;',
                    '        if (!b_seen[a]) { b_seen[a] = 1; b_sum[a] = 0; touched[n_touched++] = (uint8_t)a; }',
                    f'        w_ok[lane] = 1; w_addr[lane] = r0; w_pref[lane] = b_sum[a]; b_sum[a] = ({ctype})(b_sum[a] + r1);',
                    '        w_r2[lane] = r2; w_r3[lane] = r3;',
                    '      }',
                    '      for (size_t k = 0; k < n_touched; k++) {',
                    '        size_t a = touched[k];',
                    f'        b_base[a] = mem[a]; mem[a] = ({ctype})(b_base[a] + b_sum[a]);',
                    '        g_atomics++; b_seen[a] = 0;',
                    f'        {mark_dirty("a")}',
                    '      }',
                    '      for (size_t lane = 0; lane < len; lane++) {',
                    '        size_t i = start + lane;',
                    '        ok_out[i] = w_ok[lane];',
                    '        if (!w_ok[lane]) continue;',
                    f'        {ctype} r1 = ({ctype})(b_base[(size_t)w_addr[lane]] + w_pref[lane]), r2 = w_r2[lane], r3 = w_r3[lane];',
                ])
                lines.extend(emit_aff(apps['app0_post'], bits, '        '))
                lines.extend([
                    f'        {store_r(1)} = r1; {store_r(2)} = r2; {store_r(3)} = r3;',
                    '        io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
                    '      }',
                ])
            if policy.coalesce_mode == 'xadd_and_cas':
                lines.extend([
                    '    } else if (homo && first_app == 1 && mem_len <= 64) {',
                    '      size_t n_touched = 0;',
                    '      for (size_t i = start; i < end; i++) {',
                    f'        {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r5 = {load_r(5)};',
                ])
                lines.extend(emit_aff(apps['app1_pre'], bits, '        '))
                lines.extend([
                    '        uint32_t own = owners[i];',
                    '        if (r0 >= mem_len || (acl[(size_t)own * mem_len + (size_t)r0] & 3u) != 3u) { ok_out[i] = 0; faults++; continue; }',
                    '        size_t a = (size_t)r0;',
                    '        if (!b_seen[a]) { b_seen[a] = 1; b_cur[a] = mem[a]; touched[n_touched++] = (uint8_t)a; }',
                    f'        {ctype} old = b_cur[a];',
                    f'        {ctype} v = ({ctype})(old + r2 + {_c_lit(5, bits)});',
                    f'        b_cur[a] = ({ctype})(r5 + {_c_lit(1, bits)});',
                    f'        {ctype} r4 = v; r2 ^= r4;',
                    f'        {store_r(1)} = r1; {store_r(2)} = r2; {store_r(4)} = r4;',
                    '        ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
                    '      }',
                    '      for (size_t k = 0; k < n_touched; k++) {',
                    '        size_t a = touched[k];',
                    '        mem[a] = b_cur[a]; g_atomics++; b_seen[a] = 0;',
                    f'        {mark_dirty("a")}',
                    '      }',
                ])
            lines.extend([
                '    } else if (homo && first_app == 2) {',
                '      for (size_t i = start; i < end; i++) {',
                f'        {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)};',
            ])
            lines.extend(emit_aff(apps['app2_pre'], bits, '        '))
            lines.extend([
                '        uint32_t own = owners[i];',
                '        if (r0 >= mem_len || (acl[(size_t)own * mem_len + (size_t)r0] & 3u) != 3u) { ok_out[i] = 0; faults++; continue; }',
                '        mem[(size_t)r0] = r1;',
                f'        {mark_dirty("(size_t)r0")}',
                f'        {store_r(1)} = r1;',
                '        ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r1; io_len++;',
                f'        child_owner[child_cnt] = own; child_addr[child_cnt] = r0; child_tid_mod[child_cnt] = ({ctype})i; child_cnt++;',
                '      }',
                '    } else {',
            ])
            ind = '      '
        else:
            lines.append('    {')
            ind = '      '
    else:
        ind = '    '

    lines.extend([
        f'{ind}for (size_t i = start; i < end; i++) {{',
        f'{ind}  uint8_t app = app_ids[i];',
        f'{ind}  uint32_t own = owners[i];',
        f'{ind}  const uint8_t *own_acl = acl + (size_t)own * mem_len;',
        f'{ind}  if (app == 0) {{',
        f'{ind}    {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r3 = {load_r(3)};',
    ])
    lines.extend(emit_aff(apps['app0_pre'], bits, ind + '    '))
    lines.extend([
        f'{ind}    r1 ^= r3;',
        f'{ind}    if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) {{ ok_out[i] = 0; faults++; continue; }}',
        f'{ind}    {ctype} old = mem[(size_t)r0];',
        f'{ind}    mem[(size_t)r0] = ({ctype})(old + r1);',
        f'{ind}    {mark_dirty("(size_t)r0")}',
        f'{ind}    g_atomics++; r1 = old;',
    ])
    lines.extend(emit_aff(apps['app0_post'], bits, ind + '    '))
    lines.extend([
        f'{ind}    {store_r(1)} = r1; {store_r(2)} = r2; {store_r(3)} = r3;',
        f'{ind}    ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        f'{ind}  }} else if (app == 1) {{',
        f'{ind}    {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r5 = {load_r(5)};',
    ])
    lines.extend(emit_aff(apps['app1_pre'], bits, ind + '    '))
    lines.extend([
        f'{ind}    if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) {{ ok_out[i] = 0; faults++; continue; }}',
        f'{ind}    {ctype} old = mem[(size_t)r0];',
        f'{ind}    {ctype} v = ({ctype})(old + r2 + {_c_lit(5, bits)});',
        f'{ind}    mem[(size_t)r0] = ({ctype})(r5 + {_c_lit(1, bits)});',
        f'{ind}    {mark_dirty("(size_t)r0")}',
        f'{ind}    g_atomics++; {ctype} r4 = v; r2 ^= r4;',
        f'{ind}    {store_r(1)} = r1; {store_r(2)} = r2; {store_r(4)} = r4;',
        f'{ind}    ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;',
        f'{ind}  }} else {{',
        f'{ind}    {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)};',
    ])
    lines.extend(emit_aff(apps['app2_pre'], bits, ind + '    '))
    lines.extend([
        f'{ind}    if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) {{ ok_out[i] = 0; faults++; continue; }}',
        f'{ind}    mem[(size_t)r0] = r1;',
        f'{ind}    {mark_dirty("(size_t)r0")}',
        f'{ind}    {store_r(1)} = r1;',
        f'{ind}    ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r1; io_len++;',
        f'{ind}    child_owner[child_cnt] = own; child_addr[child_cnt] = r0; child_tid_mod[child_cnt] = ({ctype})i; child_cnt++;',
        f'{ind}  }}',
        f'{ind}}}',
    ])

    if arch in ('hostless_v1', 'hostless_v2'):
        lines.append('    }')

    lines.append('    w++;')
    lines.append(f'    if ((w % {checkpoint_waves} == 0) || (w == total_waves)) {{')
    if use_dirty_wal:
        lines.extend([
            '      if (!dirty_hi) {',
            '        uint64_t dm = dirty_mask;',
            '        while (dm) {',
            '          int bit = __builtin_ctzll(dm);',
            '          nv_mem[bit] = mem[bit];',
            '          dm &= (dm - 1ULL);',
            '          wal_words++;',
            '        }',
            '      } else {',
            '        for (size_t m = 0; m < mem_len; m++) nv_mem[m] = mem[m];',
            '        wal_words += mem_len;',
            '      }',
            '      dirty_mask = 0ULL; dirty_hi = 0;',
        ])
    else:
        lines.extend([
            '      for (size_t m = 0; m < mem_len; m++) nv_mem[m] = mem[m];',
            '      wal_words += mem_len;',
        ])
    lines.extend([
        '      nv_io_len = io_len; nv_child_cnt = child_cnt; nv_wave = w; wal_ckpts++;',
        '    }',
        '    if (crash_after_wave > 0 && !crashed_once && w == (size_t)crash_after_wave && w < total_waves) {',
        '      crashed_once = 1;',
        '      for (size_t m = 0; m < mem_len; m++) mem[m] = nv_mem[m];',
        '      io_len = nv_io_len; child_cnt = nv_child_cnt;',
        f'      recovered = (w - nv_wave) * {wave_size};',
        '      w = nv_wave;',
        '      faults = 0;',
        f'      for (size_t fi = 0; fi < nv_wave * {wave_size}; fi++) {{ if (!ok_out[fi]) faults++; }}',
    ])
    if use_dirty_wal:
        lines.append('      dirty_mask = 0ULL; dirty_hi = 0;')
    lines.extend([
        '    }',
        '  }',
    ])

    if arch == 'cpu_centric':
        lines.append(f'  host_syncs += (child_cnt + {wave_size - 1}) / {wave_size};')
    elif arch == 'minimal_cpu':
        lines.append('  if (child_cnt > 0) host_syncs++;')

    lines.extend([
        '  for (size_t c = 0; c < child_cnt; c++) {',
        '    uint32_t own = child_owner[c];',
        f'    {ctype} addr = child_addr[c];',
        '    if (addr >= mem_len || (acl[(size_t)own * mem_len + (size_t)addr] & 1u) != 1u) { faults++; continue; }',
        f'    {ctype} val = mem[(size_t)addr];',
        f'    {ctype} out_w = ({ctype})(val * {_c_lit(3, bits)} + child_tid_mod[c]);',
        '    io_tid[io_len] = (uint32_t)(n + c); io_val[io_len] = out_w; io_len++;',
        '  }',
    ])
    if use_dirty_wal:
        lines.append('  wal_ckpts++;')
    else:
        lines.extend([
            '  for (size_t m = 0; m < mem_len; m++) nv_mem[m] = mem[m];',
            '  wal_words += mem_len;',
            '  wal_ckpts++;',
        ])
    lines.extend([
        '  if (stats) {',
        '    stats[0] = io_len; stats[1] = child_cnt; stats[2] = faults;',
        '    stats[3] = host_syncs; stats[4] = g_atomics; stats[5] = wal_ckpts;',
        '    stats[6] = recovered; stats[7] = wal_words;',
        '  }',
        '}',
    ])
    return '\n'.join(lines)


def emit_hostless_os_v2_cuda(bits=64):
    """Emit CUDA C++ v1.1 Hostless OS kernel with warp-coalesced XADD, intra-warp store-forwarding CAS, and dirty-bitmask WAL."""
    ctype = 'unsigned int' if bits == 32 else 'unsigned long long'
    return f'''#include <stdint.h>
#include <stddef.h>

extern "C" __global__ void gpu_native_os_v11(
    const {ctype}* __restrict__ regs_in_soa,
    {ctype}* __restrict__ regs_out_soa,
    const uint32_t* __restrict__ owners,
    const uint8_t* __restrict__ app_ids,
    uint8_t* __restrict__ ok_out,
    {ctype}* __restrict__ mem,
    {ctype}* __restrict__ nv_mem,
    size_t mem_len,
    const uint8_t* __restrict__ acl,
    size_t n,
    unsigned int* __restrict__ os_ctrl,
    unsigned long long* __restrict__ dirty_bitmap,
    uint32_t* __restrict__ io_tid,
    {ctype}* __restrict__ io_val) {{
  const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int lane = threadIdx.x & 31u;
  if (gid == 0u) {{
    os_ctrl[1] = 0u;
    os_ctrl[2] = 0u;
    os_ctrl[3] = (unsigned int)n;
    *dirty_bitmap = 0ULL;
    __threadfence();
    atomicExch(&os_ctrl[0], 1u);
  }}
  while (atomicAdd(&os_ctrl[0], 0u) == 0u) {{}}

  while (true) {{
    unsigned int base = 0u;
    if (lane == 0u) base = atomicAdd(&os_ctrl[1], 32u);
    base = __shfl_sync(0xffffffffu, base, 0);
    if ((size_t)base >= n) break;
    size_t i = (size_t)base + (size_t)lane;
    unsigned int active = __ballot_sync(0xffffffffu, i < n);
    if (i >= n) continue;

    uint8_t app = app_ids[i];
    {ctype} addr = regs_in_soa[0 * n + i];
    uint32_t own = owners[i];
    uint8_t good = (addr < mem_len && (acl[(size_t)own * mem_len + (size_t)addr] & 3u) == 3u) ? 1u : 0u;
    unsigned int valid_mask = __ballot_sync(active, good != 0u);

    if (good && app == 0u) {{
      {ctype} delta = regs_in_soa[1 * n + i];
      unsigned int peers = __match_any_sync(valid_mask, addr);
      int leader = __ffs(peers) - 1;
      {ctype} prefix = 0, total = 0;
      unsigned int m = peers;
      while (m) {{
        int s = __ffs(m) - 1;
        m &= (m - 1u);
        {ctype} d = __shfl_sync(peers, delta, s);
        if ((unsigned int)s < lane) prefix = ({ctype})(prefix + d);
        total = ({ctype})(total + d);
      }}
      {ctype} base_old = 0;
      if ((int)lane == leader) {{
        base_old = atomicAdd(&mem[(size_t)addr], total);
        if (addr < 64u) atomicOr(dirty_bitmap, 1ULL << (unsigned int)addr);
      }}
      base_old = __shfl_sync(peers, base_old, leader);
      {ctype} res = ({ctype})(base_old + prefix);
      regs_out_soa[1 * n + i] = res;
      unsigned int io_slot = atomicAdd(&os_ctrl[2], 1u);
      io_tid[io_slot] = (uint32_t)i;
      io_val[io_slot] = res;
    }} else if (good && app == 1u) {{
      {ctype} r2 = regs_in_soa[2 * n + i];
      {ctype} r5 = regs_in_soa[5 * n + i];
      {ctype} next_val = ({ctype})(r5 + 1u);
      unsigned int peers = __match_any_sync(valid_mask, addr);
      int leader = __ffs(peers) - 1;
      int tail = 31 - __clz(peers);
      unsigned int lower_peers = peers & ((1u << lane) - 1u);
      int prev_lane = lower_peers ? (31 - __clz(lower_peers)) : leader;
      {ctype} global_old = 0;
      if ((int)lane == leader) global_old = mem[(size_t)addr];
      global_old = __shfl_sync(peers, global_old, leader);
      {ctype} prev_written = __shfl_sync(peers, next_val, prev_lane);
      {ctype} old = lower_peers ? prev_written : global_old;
      {ctype} v = ({ctype})(old + r2 + 5u);
      {ctype} out_r2 = r2 ^ v;
      if ((int)lane == tail) {{
        atomicExch(&mem[(size_t)addr], next_val);
        if (addr < 64u) atomicOr(dirty_bitmap, 1ULL << (unsigned int)addr);
      }}
      regs_out_soa[2 * n + i] = out_r2;
      regs_out_soa[4 * n + i] = v;
      unsigned int io_slot = atomicAdd(&os_ctrl[2], 1u);
      io_tid[io_slot] = (uint32_t)i;
      io_val[io_slot] = out_r2;
    }}
    ok_out[i] = good;
    atomicSub(&os_ctrl[3], 1u);
  }}
}}
'''


class V11Library:
    """Compiles v1.1 benchmark architectures and arbitrary HostlessPolicy variants into a temporary shared library."""

    def __init__(self, bits, variants):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self.bits = bits
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v11_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        src = ['#include <stdint.h>', '#include <stddef.h>']
        for name, (arch, pol) in variants.items():
            src.append(emit_v11_arch_c(f'fn_{name}', arch, bits, pol))
        c_path = tmp / 'os_v11.c'
        so_path = tmp / 'os_v11.so'
        c_path.write_text('\n\n'.join(src) + '\n')
        subprocess.run(['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)], check=True)
        self.lib = ctypes.CDLL(str(so_path))
        self.funcs = {}
        for name in variants:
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


def pack_v11_buffers(bits, memory, rights, tasks, layout):
    dtype = np.dtype('uint' + str(bits))
    n = len(tasks)
    regs_aos = np.array([t.regs for t in tasks], dtype=dtype, order='C')
    regs = regs_aos if layout == 'aos' else np.ascontiguousarray(regs_aos.T)
    owners = np.array([t.owner for t in tasks], dtype=np.uint32)
    apps = np.array([t.app_id for t in tasks], dtype=np.uint8)
    ok = np.zeros(n, dtype=np.uint8)
    mem = np.array(memory, dtype=dtype)
    nv_mem = np.zeros(len(memory), dtype=dtype)
    acl = np.ascontiguousarray(np.array(rights, dtype=np.uint8))
    io_tid = np.zeros(2 * n, dtype=np.uint32)
    io_val = np.zeros(2 * n, dtype=dtype)
    c_own = np.zeros(n, dtype=np.uint32)
    c_addr = np.zeros(n, dtype=dtype)
    c_tid = np.zeros(n, dtype=dtype)
    stats = np.zeros(8, dtype=np.uint64)
    regs_out = regs.copy()
    return (regs, regs_out, owners, apps, ok, mem, nv_mem, acl, io_tid, io_val, c_own, c_addr, c_tid, stats)
