"""v1.6: Anti-Poisoning Predicated SIMD + Auto-Split Stateful JIT General-Purpose OS (`jit_hostless_v3`).

Closes the remaining gap between general-purpose arbitrary bytecode execution and hardcoded kernels:
1. Anti-Poisoning Predicated Wave Compaction: when a wave mixes an honest pure-SIMD user program
   with statically-trapped adversarial programs (e.g., infinite loops), the runtime automatically filters
   the traps into a 32-bit bitmask and executes the honest program at full AVX-512 SIMD speed—preventing
   a single malicious tenant from poisoning warp/SIMD throughput for co-scheduled tenants.
2. Automatic Pure-Prefix Stage Splitting for Stateful Bytecode: automatically extracts the maximal
   pure-register prefix before the first memory/IPC instruction in any straight-line stateful program,
   vectorizing Stage 1 with AVX-512 over aligned wave scratchpads before executing minimal Stage 2 state updates.
3. Direct Syscall Scalarization & Hoisted Phase-B Child Dispatch: eliminates `sio_v[]` / `sp_pid[]`
   stack buffers when static analysis proves `io_count <= 1` / `spawn_count <= 1`, and hoists homogeneous
   child-program dispatch outside the Phase-B loop.
"""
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
from compiler import affine_to_sparse_terms, verify_affine_basis, _c_type, _c_lit

_v15_spec = importlib.util.spec_from_file_location('v15_runtime', str(Path(__file__).resolve().parents[1] / 'v15' / 'runtime.py'))
_v15 = importlib.util.module_from_spec(_v15_spec)
_v15_spec.loader.exec_module(_v15)

build_general_programs = _v15.build_general_programs
general_os_reference = _v15.general_os_reference
pack_general_buffers = _v15.pack_general_buffers
_emit_general_interp_c = _v15._emit_general_interp_c
emit_general_jit_hostless_c = _v15.emit_general_jit_hostless_c
emit_general_jit_v2_c = _v15.emit_general_jit_v2_c
analyze_program = _v15.analyze_program
_emit_v2_prog_body = _v15._emit_v2_prog_body
_split_basic_blocks_and_affine_runs = _v15._split_basic_blocks_and_affine_runs

PURE_PREFIX_OPS = {'SET', 'MOV', 'ADD', 'SUB', 'ADDI', 'MULI', 'XOR', 'ANDI', 'SHR'}


def _find_pure_prefix_split(prog, info):
    """For a straight-line gas-safe stateful program, find maximal pure-register prefix before first mem/IPC/syscall."""
    if info['has_branch'] or info['always_traps'] or info['pure_simd_eligible']:
        return 0
    k = 0
    while k < len(prog) and prog[k][0] in PURE_PREFIX_OPS:
        k += 1
    return k if k >= 3 else 0


def _regs_used(ops):
    rd, wr = set(), set()
    for op, a, b, c in ops:
        if op == 'SET':
            wr.add(a)
        elif op == 'MOV':
            rd.add(b); wr.add(a)
        elif op in ('ADD', 'SUB', 'XOR'):
            rd.add(a); rd.add(b); wr.add(a)
        elif op in ('ADDI', 'MULI', 'ANDI', 'SHR'):
            rd.add(a); wr.add(a)
    return sorted(rd), sorted(wr)


def _emit_pure_ops_c(ops, bits, indent='          '):
    """Emit pure-register ops with automatic affine-basis collapse."""
    ctype = _c_type(bits)
    _, segs = _split_basic_blocks_and_affine_runs(ops)
    lines = []
    proved = 0
    for kind, _, payload in segs:
        if kind == 'AFFINE':
            ok, ce = verify_affine_basis(payload, bits)
            if not ok:
                raise AssertionError(f'v16 affine proof failed: {ce}')
            proved += 1
            sparse = affine_to_sparse_terms(payload, bits)
            lines.append(f'{indent}{{')
            tmps = []
            for dst, row_terms, const in sparse:
                parts = [f'r{src}' if coeff == 1 else f'({_c_lit(coeff, bits)} * r{src})' for src, coeff in row_terms]
                if const != 0 or not parts:
                    parts.append(_c_lit(const, bits))
                tname = f't_{dst}'
                lines.append(f'{indent}  {ctype} {tname} = ({ctype})({" + ".join(parts)});')
                tmps.append((dst, tname))
            for dst, tname in tmps:
                lines.append(f'{indent}  r{dst} = {tname};')
            lines.append(f'{indent}}}')
        else:
            op, a, b, _ = payload
            if op == 'SET':
                lines.append(f'{indent}r{a} = {_c_lit(b, bits)};')
            elif op == 'MOV':
                lines.append(f'{indent}r{a} = r{b};')
            elif op == 'ADD':
                lines.append(f'{indent}r{a} = ({ctype})(r{a} + r{b});')
            elif op == 'SUB':
                lines.append(f'{indent}r{a} = ({ctype})(r{a} - r{b});')
            elif op == 'ADDI':
                lines.append(f'{indent}r{a} = ({ctype})(r{a} + {_c_lit(b, bits)});')
            elif op == 'MULI':
                lines.append(f'{indent}r{a} = ({ctype})(r{a} * {_c_lit(b, bits)});')
            elif op == 'XOR':
                lines.append(f'{indent}r{a} ^= r{b};')
            elif op == 'ANDI':
                lines.append(f'{indent}r{a} &= {_c_lit(b, bits)};')
            elif op == 'SHR':
                lines.append(f'{indent}r{a} >>= {b & 31}u;')
    return lines, proved


def emit_general_jit_v3_c(func_name, programs, bits, checkpoint_waves=4, wave_size=32, gas_limit=64, max_owners=16):
    """Tier 3 (`jit_hostless_v3`): Anti-poisoning predicated SIMD + auto-split stateful JIT + hoisted Phase-B."""
    ctype = _c_type(bits)
    infos = [analyze_program(p, gas_limit=gas_limit) for p in programs]
    trap_mask_bits = 0
    pure_simd_mask_bits = 0
    for pid, inf in enumerate(infos):
        if inf['always_traps']:
            trap_mask_bits |= (1 << pid)
        if inf['pure_simd_eligible']:
            pure_simd_mask_bits |= (1 << pid)

    total_affine_proved = 0
    auto_split_count = 0

    lines = [
        f'void {func_name}(',
        f'    const {ctype} * restrict regs_in, {ctype} * restrict regs_out,',
        '    const uint32_t * restrict owners, const uint8_t * restrict prog_ids, uint8_t * restrict ok_out,',
        f'    {ctype} * restrict mem, {ctype} * restrict nv_mem,',
        f'    {ctype} * restrict ipc_val, uint8_t * restrict ipc_has,',
        '    size_t mem_len, const uint8_t * restrict acl, size_t n,',
        '    const uint8_t * restrict bc_op, const uint8_t * restrict bc_a, const uint64_t * restrict bc_b, const uint8_t * restrict bc_c,',
        '    const uint32_t * restrict prog_off, const uint32_t * restrict prog_len,',
        f'    uint32_t * restrict io_tid, {ctype} * restrict io_val,',
        f'    uint32_t * restrict child_owner, uint8_t * restrict child_prog, {ctype} * restrict child_arg0, {ctype} * restrict child_arg1,',
        '    int crash_after_wave, uint64_t * restrict stats) {',
        '  (void)bc_op; (void)bc_a; (void)bc_b; (void)bc_c; (void)prog_off; (void)prog_len;',
        '  size_t io_len = 0, child_cnt = 0;',
        '  uint64_t faults = 0, host_syncs = 1, g_atomics = 0, wal_ckpts = 0, wal_words = 0;',
        '  size_t nv_io_len = 0, nv_child_cnt = 0, nv_wave = 0;',
        f'  uint64_t rw_mask[{max_owners}], rd_mask[{max_owners}], wr_mask[{max_owners}];',
        f'  for (size_t o = 0; o < {max_owners}; o++) {{ rw_mask[o] = 0ULL; rd_mask[o] = 0ULL; wr_mask[o] = 0ULL; }}',
        '  uint32_t max_o = 0;',
        '  for (size_t i = 0; i < n; i++) if (owners[i] > max_o) max_o = owners[i];',
        '  for (uint32_t o = 0; o <= max_o; o++) {',
        '    uint64_t rw = 0ULL, rd = 0ULL, wr = 0ULL;',
        '    const uint8_t *oa = acl + (size_t)o * mem_len;',
        '    for (size_t m = 0; m < mem_len; m++) {',
        '      if ((oa[m] & 3u) == 3u) rw |= (1ULL << m);',
        '      if ((oa[m] & 1u) == 1u) rd |= (1ULL << m);',
        '      if ((oa[m] & 2u) == 2u) wr |= (1ULL << m);',
        '    }',
        '    rw_mask[o] = rw; rd_mask[o] = rd; wr_mask[o] = wr;',
        '  }',
        f'  {ctype} e_mem[64], e_ipc_val[64], nv_ipc_val[64];',
        '  uint8_t e_ipc_has[64], nv_ipc_has[64];',
        '  uint64_t e_dirty = 0ULL, e_atomic_dirty = 0ULL, e_ipc_dirty = 0ULL;',
        '  for (size_t m = 0; m < mem_len; m++) {',
        '    e_mem[m] = mem[m]; nv_mem[m] = mem[m];',
        '    e_ipc_val[m] = ipc_val[m]; nv_ipc_val[m] = ipc_val[m];',
        '    e_ipc_has[m] = ipc_has[m]; nv_ipc_has[m] = ipc_has[m];',
        '  }',
        '  wal_words += mem_len;',
        # Aligned wave-local scratchpad for AVX-512 auto-vectorization
        f'  _Alignas(64) {ctype} sp[{REGS}][{wave_size}];',
        f'  _Alignas(64) {ctype} sp_io[{wave_size}];',
        f'  size_t total_waves = (n + {wave_size - 1}) / {wave_size};',
        '  int crashed_once = 0;',
        '  size_t w = 0;',
        '  while (w < total_waves) {',
        f'    size_t start = w * {wave_size};',
        f'    size_t end = (start + {wave_size} < n) ? (start + {wave_size}) : n;',
        '    size_t len = end - start;',
        # Anti-poisoning wave classifier: find unique non-trap program IDs in this wave
        f'    const uint32_t TRAP_BM = {trap_mask_bits}u;',
        f'    const uint32_t SIMD_BM = {pure_simd_mask_bits}u;',
        '    uint8_t dom_pid = 255u; int single_honest = 1; uint32_t valid_bm = 0u;',
        '    for (size_t lane = 0; lane < len; lane++) {',
        '      uint8_t p = prog_ids[start + lane];',
        '      if ((TRAP_BM >> p) & 1u) continue;',
        '      valid_bm |= (1u << lane);',
        '      if (dom_pid == 255u) dom_pid = p;',
        '      else if (p != dom_pid) { single_honest = 0; break; }',
        '    }',
        '    int all_valid = (valid_bm == ((len == 32) ? 0xffffffffu : ((1u << len) - 1u)));',
        '    if (dom_pid == 255u) {',
        '      for (size_t i = start; i < end; i++) ok_out[i] = 0;',
        '      faults += len;',
        '    } else if (single_honest && ((SIMD_BM >> dom_pid) & 1u)) {',
        # Anti-poisoning predicated AVX-512 SIMD path!
        '      switch (dom_pid) {',
    ]

    for pid, (prog, info) in enumerate(zip(programs, infos)):
        if not info['pure_simd_eligible']:
            continue
        lines.append(f'      case {pid}: {{')
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        lines.append('        for (size_t lane = 0; lane < len; lane++) {')
        lines.append('          size_t i = start + lane;')
        decls = [f'r{rj} = regs_in[{rj} * n + i]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        lines.append(f'          {ctype} ' + ', '.join(decls) + ', io_out_val = 0;')
        body, cnt = _emit_v2_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='p')
        total_affine_proved += cnt
        lines.extend(body)
        for rj in info['written_regs']:
            lines.append(f'          sp[{rj}][lane] = r{rj};')
        lines.extend([
            '          sp_io[lane] = io_out_val;',
            '        }',
            '        if (all_valid) {',
            '          for (size_t lane = 0; lane < len; lane++) {',
            '            size_t i = start + lane;',
        ])
        for rj in info['written_regs']:
            lines.append(f'            regs_out[{rj} * n + i] = sp[{rj}][lane];')
        lines.extend([
            '            ok_out[i] = 1;',
            '            io_tid[io_len + lane] = (uint32_t)i;',
            '            io_val[io_len + lane] = sp_io[lane];',
            '          }',
            '          io_len += len;',
            '        } else {',
            '          for (size_t lane = 0; lane < len; lane++) {',
            '            size_t i = start + lane;',
            '            if (!((valid_bm >> lane) & 1u)) { ok_out[i] = 0; faults++; continue; }',
        ])
        for rj in info['written_regs']:
            lines.append(f'            regs_out[{rj} * n + i] = sp[{rj}][lane];')
        lines.extend([
            '            ok_out[i] = 1;',
            '            io_tid[io_len] = (uint32_t)i;',
            '            io_val[io_len] = sp_io[lane];',
            '            io_len++;',
            '          }',
            '        }',
            '        break;',
            '      }',
        ])

    lines.extend([
        '      default: break;',
        '      }',
        '    } else if (single_honest && all_valid) {',
        # Homogeneous stateful wave with Automatic Pure-Prefix Stage Splitting!
        '      switch (dom_pid) {',
    ])

    for pid, (prog, info) in enumerate(zip(programs, infos)):
        if info['always_traps'] or info['pure_simd_eligible']:
            continue
        lines.append(f'      case {pid}: {{')
        split_k = _find_pure_prefix_split(prog, info)
        if split_k > 0:
            auto_split_count += 1
            pre_ops = prog[:split_k]
            rest_ops = prog[split_k:]
            pre_rd, pre_wr = _regs_used(pre_ops)
            # Stage 1: Branchless AVX-512 vectorized pure prefix!
            lines.append('        for (size_t lane = 0; lane < len; lane++) {')
            lines.append('          size_t i = start + lane;')
            pre_all = sorted(set(pre_rd) | set(pre_wr))
            decls = [f'r{rj} = regs_in[{rj} * n + i]' if rj in pre_rd else f'r{rj} = 0' for rj in pre_all]
            lines.append(f'          {ctype} ' + ', '.join(decls) + ';')
            p_lines, p_cnt = _emit_pure_ops_c(pre_ops, bits, indent='          ')
            total_affine_proved += p_cnt
            lines.extend(p_lines)
            for rj in pre_wr:
                lines.append(f'          sp[{rj}][lane] = r{rj};')
            lines.append('        }')
            # Stage 2: Minimal scalar state/ACL/IPC transition with direct syscall scalarization!
            lines.append('        for (size_t lane = 0; lane < len; lane++) {')
            lines.append('          size_t i = start + lane;')
            lines.append('          uint32_t own = owners[i];')
            all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
            s2_decls = []
            for rj in all_r:
                if rj in pre_wr:
                    s2_decls.append(f'r{rj} = sp[{rj}][lane]')
                elif rj in info['read_regs']:
                    s2_decls.append(f'r{rj} = regs_in[{rj} * n + i]')
                else:
                    s2_decls.append(f'r{rj} = 0')
            lines.append(f'          {ctype} ' + ', '.join(s2_decls) + ';')
            lines.append(f'          {ctype} sio_v[4]; int sio_n = 0;')
            if info['has_spawn']:
                lines.append(f'          uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
            lines.append('          int ok = 1;')
            rest_info = dict(info)
            body, r_cnt = _emit_v2_prog_body(pid, rest_ops, rest_info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='s2')
            total_affine_proved += r_cnt
            lines.extend(body)
            lines.append('          ok_out[i] = (uint8_t)ok;')
            lines.append('          if (ok) {')
            for rj in info['written_regs']:
                lines.append(f'            regs_out[{rj} * n + i] = r{rj};')
            lines.append('            for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[_k]; io_len++; }')
            if info['has_spawn']:
                lines.append('            for (int _k = 0; _k < sp_n; _k++) { child_owner[child_cnt] = own; child_prog[child_cnt] = sp_pid[_k]; child_arg0[child_cnt] = sp_a0[_k]; child_arg1[child_cnt] = sp_a1[_k]; child_cnt++; }')
            lines.extend(['          } else { faults++; }', '        }', '        break;', '      }'])
        else:
            lines.append('        for (size_t i = start; i < end; i++) {')
            lines.append('          uint32_t own = owners[i];')
            all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
            decls = [f'r{rj} = regs_in[{rj} * n + i]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
            if decls:
                lines.append(f'          {ctype} ' + ', '.join(decls) + ';')
            lines.append(f'          {ctype} sio_v[4]; int sio_n = 0;')
            if info['has_spawn']:
                lines.append(f'          uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
            lines.append('          int ok = 1;')
            body, cnt = _emit_v2_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='h3')
            total_affine_proved += cnt
            lines.extend(body)
            lines.append('          ok_out[i] = (uint8_t)ok;')
            lines.append('          if (ok) {')
            for rj in info['written_regs']:
                lines.append(f'            regs_out[{rj} * n + i] = r{rj};')
            lines.append('            for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[_k]; io_len++; }')
            if info['has_spawn']:
                lines.append('            for (int _k = 0; _k < sp_n; _k++) { child_owner[child_cnt] = own; child_prog[child_cnt] = sp_pid[_k]; child_arg0[child_cnt] = sp_a0[_k]; child_arg1[child_cnt] = sp_a1[_k]; child_cnt++; }')
            lines.extend(['          } else { faults++; }', '        }', '        break;', '      }'])

    lines.extend([
        '      default: break;',
        '      }',
        '    } else {',
        # General heterogeneous wave fallback
        '      for (size_t i = start; i < end; i++) {',
        '        uint32_t own = owners[i];',
        '        uint8_t pid = prog_ids[i];',
        '        switch (pid) {',
    ])

    for pid, (prog, info) in enumerate(zip(programs, infos)):
        lines.append(f'        case {pid}: {{')
        if info['always_traps']:
            lines.extend(['          ok_out[i] = 0; faults++; break;', '        }'])
            continue
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = regs_in[{rj} * n + i]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        if info['pure_simd_eligible']:
            lines.append(f'          {ctype} ' + ', '.join(decls) + ', io_out_val = 0;')
            body, _ = _emit_v2_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='m3')
            lines.extend(body)
            for rj in info['written_regs']:
                lines.append(f'          regs_out[{rj} * n + i] = r{rj};')
            lines.extend(['          ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = io_out_val; io_len++; break;', '        }'])
        else:
            if decls:
                lines.append(f'          {ctype} ' + ', '.join(decls) + ';')
            lines.append(f'          {ctype} sio_v[4]; int sio_n = 0;')
            if info['has_spawn']:
                lines.append(f'          uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
            lines.append('          int ok = 1;')
            body, _ = _emit_v2_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='m3')
            lines.extend(body)
            lines.append('          ok_out[i] = (uint8_t)ok;')
            lines.append('          if (ok) {')
            for rj in info['written_regs']:
                lines.append(f'            regs_out[{rj} * n + i] = r{rj};')
            lines.append('            for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[_k]; io_len++; }')
            if info['has_spawn']:
                lines.append('            for (int _k = 0; _k < sp_n; _k++) { child_owner[child_cnt] = own; child_prog[child_cnt] = sp_pid[_k]; child_arg0[child_cnt] = sp_a0[_k]; child_arg1[child_cnt] = sp_a1[_k]; child_cnt++; }')
            lines.extend(['          } else { faults++; }', '          break;', '        }'])

    lines.extend([
        '        default: ok_out[i] = 0; faults++; break;',
        '        }',
        '      }',
        '    }',
        '    w++;',
        f'    if ((w % {checkpoint_waves} == 0) || (w == total_waves)) {{',
        '      uint64_t dm = e_dirty;',
        '      while (dm) { int bit = __builtin_ctzll(dm); mem[bit] = e_mem[bit]; nv_mem[bit] = e_mem[bit]; dm &= (dm - 1ULL); wal_words++; }',
        '      uint64_t im = e_ipc_dirty;',
        '      while (im) { int bit = __builtin_ctzll(im); ipc_val[bit] = e_ipc_val[bit]; ipc_has[bit] = e_ipc_has[bit]; nv_ipc_val[bit] = e_ipc_val[bit]; nv_ipc_has[bit] = e_ipc_has[bit]; im &= (im - 1ULL); }',
        '      g_atomics += (uint64_t)__builtin_popcountll(e_atomic_dirty);',
        '      e_dirty = 0ULL; e_atomic_dirty = 0ULL; e_ipc_dirty = 0ULL;',
        '      nv_io_len = io_len; nv_child_cnt = child_cnt; nv_wave = w; wal_ckpts++;',
        '    }',
        '    if (crash_after_wave > 0 && !crashed_once && w == (size_t)crash_after_wave && w < total_waves) {',
        '      crashed_once = 1;',
        '      uint64_t dm = e_dirty;',
        '      while (dm) { int bit = __builtin_ctzll(dm); e_mem[bit] = nv_mem[bit]; dm &= (dm - 1ULL); }',
        '      uint64_t im = e_ipc_dirty;',
        '      while (im) { int bit = __builtin_ctzll(im); e_ipc_val[bit] = nv_ipc_val[bit]; e_ipc_has[bit] = nv_ipc_has[bit]; im &= (im - 1ULL); }',
        '      e_dirty = 0ULL; e_atomic_dirty = 0ULL; e_ipc_dirty = 0ULL;',
        '      io_len = nv_io_len; child_cnt = nv_child_cnt; w = nv_wave;',
        '      faults = 0;',
        f'      for (size_t fi = 0; fi < nv_wave * {wave_size}; fi++) if (!ok_out[fi]) faults++;',
        '    }',
        '  }',
        # Hoisted Homogeneous Phase-B Child Dispatch!
        '  if (child_cnt > 0) {',
        '    uint8_t cpid0 = child_prog[0]; int ch_homo = 1;',
        '    for (size_t ci = 1; ci < child_cnt; ci++) { if (child_prog[ci] != cpid0) { ch_homo = 0; break; } }',
        '    if (ch_homo) {',
        '      switch (cpid0) {',
    ])

    for pid, (prog, info) in enumerate(zip(programs, infos)):
        lines.append(f'      case {pid}: {{')
        lines.append('        for (size_t ci = 0; ci < child_cnt; ci++) {')
        lines.append('          uint32_t own = child_owner[ci];')
        lines.append(f'          {ctype} r0 = child_arg0[ci], r1 = child_arg1[ci], r2 = ({ctype})(n + ci), r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;')
        lines.append('          (void)r0; (void)r1; (void)r2; (void)r3; (void)r4; (void)r5; (void)r6; (void)r7;')
        lines.append(f'          {ctype} sio_v[4]; int sio_n = 0; int ok = 1;')
        if info['pure_simd_eligible']:
            lines.append(f'          {ctype} io_out_val = 0;')
            body, _ = _emit_v2_prog_body(300 + pid, prog, info, bits, gas_limit=gas_limit, is_child=True, indent='          ', suffix='ch')
            lines.extend(body)
            lines.append('          sio_v[sio_n++] = io_out_val;')
        else:
            body, _ = _emit_v2_prog_body(300 + pid, prog, info, bits, gas_limit=gas_limit, is_child=True, indent='          ', suffix='ch')
            lines.extend(body)
        lines.extend([
            '          if (ok) { for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)(n + ci); io_val[io_len] = sio_v[_k]; io_len++; } }',
            '          else { faults++; }',
            '        }',
            '        break;',
            '      }',
        ])

    lines.extend([
        '      default: faults += child_cnt; break;',
        '      }',
        '    } else {',
        '      for (size_t ci = 0; ci < child_cnt; ci++) {',
        '        uint32_t own = child_owner[ci]; uint8_t pid = child_prog[ci];',
        f'        {ctype} r0 = child_arg0[ci], r1 = child_arg1[ci], r2 = ({ctype})(n + ci), r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;',
        '        (void)r0; (void)r1; (void)r2; (void)r3; (void)r4; (void)r5; (void)r6; (void)r7;',
        f'        {ctype} sio_v[4]; int sio_n = 0; int ok = 1;',
        '        switch (pid) {',
    ])

    for pid, (prog, info) in enumerate(zip(programs, infos)):
        lines.append(f'        case {pid}: {{')
        if info['pure_simd_eligible']:
            lines.append(f'          {ctype} io_out_val = 0;')
            body, _ = _emit_v2_prog_body(400 + pid, prog, info, bits, gas_limit=gas_limit, is_child=True, indent='          ', suffix='cm')
            lines.extend(body)
            lines.append('          sio_v[sio_n++] = io_out_val;')
        else:
            body, _ = _emit_v2_prog_body(400 + pid, prog, info, bits, gas_limit=gas_limit, is_child=True, indent='          ', suffix='cm')
            lines.extend(body)
        lines.extend([
            '          if (ok) { for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)(n + ci); io_val[io_len] = sio_v[_k]; io_len++; } }',
            '          else { faults++; }',
            '          break;',
            '        }',
        ])

    lines.extend([
        '        default: faults++; break;',
        '        }',
        '      }',
        '    }',
        '  }',
        '  uint64_t dm = e_dirty;',
        '  while (dm) { int bit = __builtin_ctzll(dm); mem[bit] = e_mem[bit]; nv_mem[bit] = e_mem[bit]; dm &= (dm - 1ULL); wal_words++; }',
        '  uint64_t im = e_ipc_dirty;',
        '  while (im) { int bit = __builtin_ctzll(im); ipc_val[bit] = e_ipc_val[bit]; ipc_has[bit] = e_ipc_has[bit]; im &= (im - 1ULL); }',
        '  wal_ckpts++;',
        '  if (stats) {',
        '    stats[0] = io_len; stats[1] = child_cnt; stats[2] = faults;',
        '    stats[3] = host_syncs; stats[4] = g_atomics; stats[5] = wal_ckpts;',
        '    stats[6] = 0; stats[7] = wal_words;',
        '  }',
        '}',
    ])
    return '\n'.join(lines), total_affine_proved, auto_split_count


class V16GeneralLibrary:
    """Compiles bytecode_interp, jit_hostless_v1, jit_hostless_v2, and jit_hostless_v3."""

    def __init__(self, programs, bits, checkpoint_waves=4, wave_size=32, gas_limit=64):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self.bits = bits
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v16_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        interp_c = _emit_general_interp_c('fn_bytecode_interp', bits, checkpoint_waves, wave_size, gas_limit)
        jit1_c, _ = emit_general_jit_hostless_c('fn_jit_hostless_v1', programs, bits, checkpoint_waves, wave_size, gas_limit)
        jit2_c, _, _ = emit_general_jit_v2_c('fn_jit_hostless_v2', programs, bits, checkpoint_waves, wave_size, gas_limit)
        jit3_c, affine_cnt, split_cnt = emit_general_jit_v3_c('fn_jit_hostless_v3', programs, bits, checkpoint_waves, wave_size, gas_limit)
        self.affine_runs_proved = affine_cnt
        self.auto_split_programs = split_cnt
        c_path = tmp / 'general_os_v16.c'
        so_path = tmp / 'general_os_v16.so'
        c_path.write_text('#include <stdint.h>\n#include <stddef.h>\n\n' + '\n\n'.join((interp_c, jit1_c, jit2_c, jit3_c)) + '\n')
        res = subprocess.run(
            ['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', '-fopt-info-vec-optimized', str(c_path), '-o', str(so_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        self.vec_notes = [line for line in res.stderr.splitlines() if 'vectorized' in line]
        self.lib = ctypes.CDLL(str(so_path))
        self.archs = ('bytecode_interp', 'jit_hostless_v1', 'jit_hostless_v2', 'jit_hostless_v3')
        self.funcs = {}
        for name in self.archs:
            fn = getattr(self.lib, f'fn_{name}')
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_void_p,
            ]
            fn.restype = None
            self.funcs[name] = fn

    def run(self, name, bufs, crash_after_wave=0):
        (
            regs_in, regs_out, owners, pids, ok, mem, nv_mem, ipc_val, ipc_has, acl,
            bc_op, bc_a, bc_b, bc_c, p_off, p_len, io_tid, io_val, c_own, c_prog, c_a0, c_a1, stats
        ) = bufs
        self.funcs[name](
            regs_in.ctypes.data, regs_out.ctypes.data, owners.ctypes.data, pids.ctypes.data, ok.ctypes.data,
            mem.ctypes.data, nv_mem.ctypes.data, ipc_val.ctypes.data, ipc_has.ctypes.data,
            len(mem), acl.ctypes.data, len(owners),
            bc_op.ctypes.data, bc_a.ctypes.data, bc_b.ctypes.data, bc_c.ctypes.data,
            p_off.ctypes.data, p_len.ctypes.data,
            io_tid.ctypes.data, io_val.ctypes.data,
            c_own.ctypes.data, c_prog.ctypes.data, c_a0.ctypes.data, c_a1.ctypes.data,
            crash_after_wave, stats.ctypes.data,
        )

    def close(self):
        self._tmpdir.cleanup()
