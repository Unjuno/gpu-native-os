"""v1.5: Zero-Generality-Tax General-Purpose GPU-Native OS (`jit_hostless_v2`).

Automatically eliminates the generality tax on ANY user-submitted bytecode program via four
general-purpose compiler analyses (zero hardcoded application IDs):
1. Static Bounded-Loop & Gas-Safety Prover: proves constant-trip loops (e.g., `SET r, K; ... SUB r, 1; JNZ r, L`)
   terminate within `gas_limit`, eliminating per-instruction runtime `steps++` checks and enabling full loop unrolling.
2. Static Non-Termination Detector: detects loop-invariant non-zero back-edge conditions (`SET r, C; ... JNZ r, L`
   with `r` unmodified in loop body) and emits O(1) deterministic gas-trap without burning `gas_limit` cycles.
3. Automatic Live-Register I/O Elimination: computes exact `read_regs` / `written_regs` per program to avoid
   redundant 8-register loads/stores on SoA buffers.
4. Wave-Homogeneous Specialization + Automatic Pure-Compute SIMD Vectorization: hoists `prog_id` dispatch
   outside homogeneous 32-lane waves and emits branchless, contiguous-I/O AVX-512 vectorizable loops for any
   pure-compute, gas-safe user program.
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

_v14_spec = importlib.util.spec_from_file_location('v14_runtime', str(Path(__file__).resolve().parents[1] / 'v14' / 'runtime.py'))
_v14 = importlib.util.module_from_spec(_v14_spec)
_v14_spec.loader.exec_module(_v14)

ProcessTask = _v14.ProcessTask
build_general_programs = _v14.build_general_programs
general_os_reference = _v14.general_os_reference
pack_general_buffers = _v14.pack_general_buffers
_emit_general_interp_c = _v14._emit_general_interp_c
emit_general_jit_hostless_c = _v14.emit_general_jit_hostless_c
_split_basic_blocks_and_affine_runs = _v14._split_basic_blocks_and_affine_runs


def analyze_program(prog, gas_limit=64):
    """General-purpose static analyzer for ANY user-submitted bytecode program."""
    read_regs = set()
    written_regs = set()
    has_branch = False
    has_mem_or_ipc = False
    has_spawn = False
    io_count = 0
    writes_mem = 0

    for op, a, b, c in prog:
        if op == 'SET':
            written_regs.add(a)
        elif op == 'MOV':
            read_regs.add(b)
            written_regs.add(a)
        elif op in ('ADD', 'SUB', 'XOR'):
            read_regs.add(a)
            read_regs.add(b)
            written_regs.add(a)
        elif op in ('ADDI', 'MULI', 'ANDI', 'SHR'):
            read_regs.add(a)
            written_regs.add(a)
        elif op in ('JZ', 'JNZ'):
            read_regs.add(a)
            has_branch = True
        elif op == 'LOAD':
            read_regs.add(b)
            written_regs.add(a)
            has_mem_or_ipc = True
        elif op == 'STORE':
            read_regs.add(a)
            read_regs.add(b)
            has_mem_or_ipc = True
            writes_mem += 1
        elif op == 'XADD':
            read_regs.add(a)
            read_regs.add(b)
            written_regs.add(b)
            has_mem_or_ipc = True
            writes_mem += 1
        elif op == 'CAS':
            read_regs.add(a)
            read_regs.add(b)
            read_regs.add(c)
            written_regs.add(b)
            has_mem_or_ipc = True
            writes_mem += 1
        elif op == 'SYS_IO':
            read_regs.add(a)
            io_count += 1
        elif op == 'SYS_SPAWN':
            read_regs.add(b)
            read_regs.add(c)
            has_spawn = True
        elif op == 'SYS_IPC_SEND':
            read_regs.add(a)
            read_regs.add(b)
            has_mem_or_ipc = True
        elif op == 'SYS_IPC_RECV':
            read_regs.add(b)
            written_regs.add(a)
            has_mem_or_ipc = True

    # Static loop / termination / gas-bound analysis
    always_traps = False
    gas_safe = False
    bounded_trip = None  # (back_pc, target_pc, trip_count)

    back_edges = [(pc, b, op, a) for pc, (op, a, b, _) in enumerate(prog) if op in ('JZ', 'JNZ') and b <= pc]
    if not has_branch:
        if len(prog) <= gas_limit:
            gas_safe = True
    elif len(back_edges) == 1 and sum(1 for op, _, _, _ in prog if op in ('JZ', 'JNZ')) == 1:
        bpc, tpc, bop, breg = back_edges[0]
        if bop == 'JNZ':
            # Track constant SETs before tpc
            const_before = {}
            for pc in range(tpc):
                op, a, b, _ = prog[pc]
                if op == 'SET':
                    const_before[a] = b
                elif a in const_before:
                    del const_before[a]
            # Check how breg is modified inside [tpc, bpc)
            mods = [(pc, prog[pc]) for pc in range(tpc, bpc) if prog[pc][0] in ('SET', 'MOV', 'ADD', 'SUB', 'ADDI', 'MULI', 'XOR', 'ANDI', 'SHR', 'LOAD', 'XADD', 'CAS', 'SYS_IPC_RECV') and prog[pc][1] == breg]
            if not mods and const_before.get(breg, 0) != 0:
                # Loop-invariant non-zero counter -> provably infinite loop -> O(1) gas trap!
                always_traps = True
            elif len(mods) == 1 and breg in const_before and const_before[breg] > 0:
                _, (mop, ma, mb, _) = mods[0]
                if mop == 'SUB' and mb in const_before and const_before[mb] == 1:
                    # Verify mb is invariant inside loop
                    mb_mods = [pc for pc in range(tpc, bpc) if prog[pc][1] == mb and prog[pc][0] not in ('STORE', 'JZ', 'JNZ', 'SYS_IO', 'SYS_SPAWN', 'SYS_IPC_SEND', 'HALT')]
                    if not mb_mods:
                        trips = const_before[breg]
                        max_steps = tpc + trips * (bpc - tpc + 1) + (len(prog) - bpc - 1)
                        if max_steps <= gas_limit:
                            gas_safe = True
                            bounded_trip = (bpc, tpc, trips)

    pure_simd_eligible = (
        gas_safe
        and not always_traps
        and not has_mem_or_ipc
        and not has_spawn
        and io_count == 1
    )

    return dict(
        read_regs=sorted(read_regs),
        written_regs=sorted(written_regs),
        has_branch=has_branch,
        has_mem_or_ipc=has_mem_or_ipc,
        has_spawn=has_spawn,
        io_count=io_count,
        writes_mem=writes_mem,
        always_traps=always_traps,
        gas_safe=gas_safe,
        bounded_trip=bounded_trip,
        pure_simd_eligible=pure_simd_eligible,
    )


def _emit_v2_prog_body(pid, prog, info, bits, gas_limit=64, is_child=False, indent='        ', suffix=''):
    """Emit optimized C11 body for any user program using static analysis results."""
    ctype = _c_type(bits)
    if info['always_traps']:
        return [f'{indent}ok = 0;'], 0

    targets, segs = _split_basic_blocks_and_affine_runs(prog)
    need_gas = not info['gas_safe']
    needs_shadow = (info['writes_mem'] > 1) or (info['has_branch'] and info['writes_mem'] > 0)
    has_ipc_send = any(op == 'SYS_IPC_SEND' for op, _, _, _ in prog)
    affine_proved = 0

    lines = []
    if need_gas:
        lines.append(f'{indent}uint32_t steps = 0;')
    if needs_shadow:
        lines.append(f'{indent}{ctype} smem_v[8]; size_t smem_a[8]; int smem_n = 0;')
    if has_ipc_send:
        lines.append(f'{indent}{ctype} sipc_v[4]; size_t sipc_a[4]; int sipc_n = 0;')

    lbl = lambda pc: f'L2_p{pid}{suffix}_{pc}'
    fail_lbl = f'L2_end_{pid}{suffix}'

    # If bounded constant-trip pure loop, emit a structured `for (int _it = 0; _it < trips; _it++)`
    # so GCC cleanly unrolls and AVX-512 vectorizes across the enclosing 32-lane wave loop!
    bt = info['bounded_trip']
    if bt is not None and info['pure_simd_eligible']:
        bpc, tpc, trips = bt
        # Emit prefix [0, tpc), structured for-loop [tpc, bpc), suffix (bpc, end)
        def emit_range(lo, hi, ind):
            nonlocal affine_proved
            sub = prog[lo:hi]
            # Collapse pure affine runs inside sub-range
            _, sub_segs = _split_basic_blocks_and_affine_runs(sub)
            out = []
            for kind, _, payload in sub_segs:
                if kind == 'AFFINE':
                    ok, ce = verify_affine_basis(payload, bits)
                    if not ok:
                        raise AssertionError(f'v15 affine proof failed: {ce}')
                    affine_proved += 1
                    sparse = affine_to_sparse_terms(payload, bits)
                    out.append(f'{ind}{{')
                    tmps = []
                    for dst, row_terms, const in sparse:
                        parts = [f'r{src}' if coeff == 1 else f'({_c_lit(coeff, bits)} * r{src})' for src, coeff in row_terms]
                        if const != 0 or not parts:
                            parts.append(_c_lit(const, bits))
                        tname = f't_{dst}'
                        out.append(f'{ind}  {ctype} {tname} = ({ctype})({" + ".join(parts)});')
                        tmps.append((dst, tname))
                    for dst, tname in tmps:
                        out.append(f'{ind}  r{dst} = {tname};')
                    out.append(f'{ind}}}')
                else:
                    op, a, b, c = payload
                    if op == 'SET':
                        out.append(f'{ind}r{a} = {_c_lit(b, bits)};')
                    elif op == 'MOV':
                        out.append(f'{ind}r{a} = r{b};')
                    elif op == 'ADD':
                        out.append(f'{ind}r{a} = ({ctype})(r{a} + r{b});')
                    elif op == 'SUB':
                        out.append(f'{ind}r{a} = ({ctype})(r{a} - r{b});')
                    elif op == 'ADDI':
                        out.append(f'{ind}r{a} = ({ctype})(r{a} + {_c_lit(b, bits)});')
                    elif op == 'MULI':
                        out.append(f'{ind}r{a} = ({ctype})(r{a} * {_c_lit(b, bits)});')
                    elif op == 'XOR':
                        out.append(f'{ind}r{a} ^= r{b};')
                    elif op == 'ANDI':
                        out.append(f'{ind}r{a} &= {_c_lit(b, bits)};')
                    elif op == 'SHR':
                        out.append(f'{ind}r{a} >>= {b & 31}u;')
                    elif op == 'SYS_IO':
                        out.append(f'{ind}io_out_val = r{a};')
                    elif op == 'HALT':
                        pass
            return out

        lines.extend(emit_range(0, tpc, indent))
        lines.append(f'{indent}for (int _it = 0; _it < {trips}; _it++) {{')
        lines.extend(emit_range(tpc, bpc, indent + '  '))
        lines.append(f'{indent}}}')
        lines.extend(emit_range(bpc + 1, len(prog), indent))
        return lines, affine_proved

    # General straight-line / labeled path
    for kind, pc, payload in segs:
        if pc in targets:
            lines.append(f'{indent}{lbl(pc)}:')
        if kind == 'AFFINE':
            ok, ce = verify_affine_basis(payload, bits)
            if not ok:
                raise AssertionError(f'v15 affine proof failed on prog {pid}@{pc}: {ce}')
            affine_proved += 1
            if need_gas:
                lines.append(f'{indent}steps += {len(payload)}u; if (steps > {gas_limit}u) {{ ok = 0; goto {fail_lbl}; }}')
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
            op, a, b, c = payload
            if need_gas:
                lines.append(f'{indent}if (++steps > {gas_limit}u) {{ ok = 0; goto {fail_lbl}; }}')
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
            elif op == 'JZ':
                lines.append(f'{indent}if (r{a} == 0) goto {lbl(b)};')
            elif op == 'JNZ':
                lines.append(f'{indent}if (r{a} != 0) goto {lbl(b)};')
            elif op == 'LOAD':
                lines.append(f'{indent}if (r{b} >= mem_len || !((rd_mask[own] >> (unsigned)r{b}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _a = (size_t)r{b}; {ctype} _v = e_mem[_a];')
                if needs_shadow:
                    lines.append(f'{indent}  for (int _k = smem_n - 1; _k >= 0; _k--) if (smem_a[_k] == _a) {{ _v = smem_v[_k]; break; }}')
                lines.append(f'{indent}  r{a} = _v; }}')
            elif op == 'STORE':
                lines.append(f'{indent}if (r{a} >= mem_len || !((wr_mask[own] >> (unsigned)r{a}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                if needs_shadow:
                    lines.append(f'{indent}smem_a[smem_n] = (size_t)r{a}; smem_v[smem_n] = r{b}; smem_n++;')
                else:
                    lines.append(f'{indent}e_mem[(size_t)r{a}] = r{b}; e_dirty |= (1ULL << (unsigned)r{a});')
            elif op == 'XADD':
                lines.append(f'{indent}if (r{a} >= mem_len || !((rw_mask[own] >> (unsigned)r{a}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                if needs_shadow:
                    lines.append(f'{indent}{{ size_t _a = (size_t)r{a}; {ctype} _old = e_mem[_a];')
                    lines.append(f'{indent}  for (int _k = smem_n - 1; _k >= 0; _k--) if (smem_a[_k] == _a) {{ _old = smem_v[_k]; break; }}')
                    lines.append(f'{indent}  smem_a[smem_n] = _a; smem_v[smem_n] = ({ctype})(_old + r{b}); smem_n++; r{b} = _old; }}')
                else:
                    lines.append(f'{indent}{{ size_t _a = (size_t)r{a}; {ctype} _old = e_mem[_a]; e_mem[_a] = ({ctype})(_old + r{b}); uint64_t _b = 1ULL << _a; e_dirty |= _b; e_atomic_dirty |= _b; r{b} = _old; }}')
            elif op == 'CAS':
                lines.append(f'{indent}if (r{a} >= mem_len || !((rw_mask[own] >> (unsigned)r{a}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                if needs_shadow:
                    lines.append(f'{indent}{{ size_t _a = (size_t)r{a}; {ctype} _cur = e_mem[_a];')
                    lines.append(f'{indent}  for (int _k = smem_n - 1; _k >= 0; _k--) if (smem_a[_k] == _a) {{ _cur = smem_v[_k]; break; }}')
                    lines.append(f'{indent}  if (_cur == r{b}) {{ smem_a[smem_n] = _a; smem_v[smem_n] = r{c}; smem_n++; r{b} = 1; }} else {{ r{b} = 0; }} }}')
                else:
                    lines.append(f'{indent}{{ size_t _a = (size_t)r{a}; if (e_mem[_a] == r{b}) {{ e_mem[_a] = r{c}; uint64_t _b = 1ULL << _a; e_dirty |= _b; e_atomic_dirty |= _b; r{b} = 1; }} else {{ r{b} = 0; }} }}')
            elif op == 'SYS_IO':
                lines.append(f'{indent}sio_v[sio_n++] = r{a};')
            elif op == 'SYS_SPAWN':
                if not is_child:
                    lines.append(f'{indent}sp_pid[sp_n] = {a}u; sp_a0[sp_n] = r{b}; sp_a1[sp_n] = r{c}; sp_n++;')
            elif op == 'SYS_IPC_SEND':
                lines.append(f'{indent}if (r{a} >= mem_len || !((rw_mask[own] >> (unsigned)r{a}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}sipc_a[sipc_n] = (size_t)r{a}; sipc_v[sipc_n] = r{b}; sipc_n++;')
            elif op == 'SYS_IPC_RECV':
                lines.append(f'{indent}if (r{b} >= mem_len || !((rd_mask[own] >> (unsigned)r{b}) & 1ULL) || !e_ipc_has[(size_t)r{b}]) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}r{a} = e_ipc_val[(size_t)r{b}];')
            elif op == 'HALT':
                lines.append(f'{indent}goto {fail_lbl};')

    lines.append(f'{indent}{fail_lbl}:;')
    if needs_shadow:
        lines.append(f'{indent}if (ok) {{ for (int _k = 0; _k < smem_n; _k++) {{ size_t _a = smem_a[_k]; e_mem[_a] = smem_v[_k]; uint64_t _b = 1ULL << _a; e_dirty |= _b; e_atomic_dirty |= _b; }} }}')
    if has_ipc_send:
        lines.append(f'{indent}if (ok) {{ for (int _k = 0; _k < sipc_n; _k++) {{ size_t _c = sipc_a[_k]; e_ipc_val[_c] = sipc_v[_k]; e_ipc_has[_c] = 1; e_ipc_dirty |= (1ULL << _c); }} }}')
    return lines, affine_proved


def emit_general_jit_v2_c(func_name, programs, bits, checkpoint_waves=4, wave_size=32, gas_limit=64, max_owners=16):
    """Tier 2.5 (`jit_hostless_v2`): Zero-generality-tax general-purpose JIT hostless OS."""
    ctype = _c_type(bits)
    infos = [analyze_program(p, gas_limit=gas_limit) for p in programs]
    total_affine_proved = 0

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
        f'  size_t total_waves = (n + {wave_size - 1}) / {wave_size};',
        '  int crashed_once = 0;',
        '  size_t w = 0;',
        '  while (w < total_waves) {',
        f'    size_t start = w * {wave_size};',
        f'    size_t end = (start + {wave_size} < n) ? (start + {wave_size}) : n;',
        '    uint8_t first_pid = prog_ids[start];',
        '    int homo = 1;',
        '    for (size_t i = start + 1; i < end; i++) { if (prog_ids[i] != first_pid) { homo = 0; break; } }',
        '    if (homo) {',
        '      switch (first_pid) {',
    ]

    # Emit wave-homogeneous specialized loops for every registered program!
    for pid, (prog, info) in enumerate(zip(programs, infos)):
        lines.append(f'      case {pid}: {{')
        if info['always_traps']:
            lines.extend([
                '        for (size_t i = start; i < end; i++) ok_out[i] = 0;',
                '        faults += (end - start);',
                '        break;',
                '      }',
            ])
            continue
        if info['pure_simd_eligible']:
            # Branchless, contiguous-I/O AVX-512 vectorizable wave loop!
            lines.append('        size_t len = end - start;')
            lines.append('        for (size_t lane = 0; lane < len; lane++) {')
            lines.append('          size_t i = start + lane;')
            all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
            decls = []
            for rj in all_r:
                if rj in info['read_regs']:
                    decls.append(f'r{rj} = regs_in[{rj} * n + i]')
                else:
                    decls.append(f'r{rj} = 0')
            lines.append(f'          {ctype} ' + ', '.join(decls) + ', io_out_val = 0;')
            body, cnt = _emit_v2_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='h')
            total_affine_proved += cnt
            lines.extend(body)
            for rj in info['written_regs']:
                lines.append(f'          regs_out[{rj} * n + i] = r{rj};')
            lines.extend([
                '          ok_out[i] = 1;',
                '          io_tid[io_len + lane] = (uint32_t)i;',
                '          io_val[io_len + lane] = io_out_val;',
                '        }',
                '        io_len += len;',
                '        break;',
                '      }',
            ])
            continue

        # Wave-homogeneous stateful loop with live-register I/O!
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
        body, cnt = _emit_v2_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='h')
        total_affine_proved += cnt
        lines.extend(body)
        lines.append('          ok_out[i] = (uint8_t)ok;')
        lines.append('          if (ok) {')
        for rj in info['written_regs']:
            lines.append(f'            regs_out[{rj} * n + i] = r{rj};')
        lines.append('            for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[_k]; io_len++; }')
        if info['has_spawn']:
            lines.append('            for (int _k = 0; _k < sp_n; _k++) { child_owner[child_cnt] = own; child_prog[child_cnt] = sp_pid[_k]; child_arg0[child_cnt] = sp_a0[_k]; child_arg1[child_cnt] = sp_a1[_k]; child_cnt++; }')
        lines.extend([
            '          } else { faults++; }',
            '        }',
            '        break;',
            '      }',
        ])

    lines.extend([
        '      default: for (size_t i = start; i < end; i++) ok_out[i] = 0; faults += (end - start); break;',
        '      }',
        '    } else {',
        # Heterogeneous wave (e.g. Wave 1 mixing prog_1 and adversarial prog_5!):
        # Note: prog_5 traps in O(1) and prog_1 runs with ZERO gas checks and unrolled loop!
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
            body, _ = _emit_v2_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='m')
            lines.extend(body)
            for rj in info['written_regs']:
                lines.append(f'          regs_out[{rj} * n + i] = r{rj};')
            lines.extend([
                '          ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = io_out_val; io_len++;',
                '          break;',
                '        }',
            ])
        else:
            if decls:
                lines.append(f'          {ctype} ' + ', '.join(decls) + ';')
            lines.append(f'          {ctype} sio_v[4]; int sio_n = 0;')
            if info['has_spawn']:
                lines.append(f'          uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
            lines.append('          int ok = 1;')
            body, _ = _emit_v2_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='m')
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
        # Phase B: Child processes with homogeneous fast-path check!
        '  if (child_cnt > 0) {',
        '    uint8_t cpid0 = child_prog[0]; int ch_homo = 1;',
        '    for (size_t ci = 1; ci < child_cnt; ci++) { if (child_prog[ci] != cpid0) { ch_homo = 0; break; } }',
        '    for (size_t ci = 0; ci < child_cnt; ci++) {',
        '      uint32_t own = child_owner[ci];',
        '      uint8_t pid = ch_homo ? cpid0 : child_prog[ci];',
        f'      {ctype} r0 = child_arg0[ci], r1 = child_arg1[ci], r2 = ({ctype})(n + ci), r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;',
        '      (void)r0; (void)r1; (void)r2; (void)r3; (void)r4; (void)r5; (void)r6; (void)r7;',
        f'      {ctype} sio_v[4]; int sio_n = 0; int ok = 1;',
        '      switch (pid) {',
    ])

    for pid, (prog, info) in enumerate(zip(programs, infos)):
        lines.append(f'      case {pid}: {{')
        if info['pure_simd_eligible']:
            lines.append(f'        {ctype} io_out_val = 0;')
            body, _ = _emit_v2_prog_body(200 + pid, prog, info, bits, gas_limit=gas_limit, is_child=True, indent='        ', suffix='c')
            lines.extend(body)
            lines.append('        sio_v[sio_n++] = io_out_val;')
        else:
            body, _ = _emit_v2_prog_body(200 + pid, prog, info, bits, gas_limit=gas_limit, is_child=True, indent='        ', suffix='c')
            lines.extend(body)
        lines.extend([
            '        if (ok) { for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)(n + ci); io_val[io_len] = sio_v[_k]; io_len++; } }',
            '        else { faults++; }',
            '        break;',
            '      }',
        ])

    lines.extend([
        '      default: faults++; break;',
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
    return '\n'.join(lines), total_affine_proved, infos


class V15GeneralLibrary:
    """Compiles bytecode_interp, jit_hostless_v1, and jit_hostless_v2 with GCC vectorization diagnostics."""

    def __init__(self, programs, bits, checkpoint_waves=4, wave_size=32, gas_limit=64):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self.bits = bits
        self.programs = programs
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v15_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        interp_c = _emit_general_interp_c('fn_bytecode_interp', bits, checkpoint_waves, wave_size, gas_limit)
        jit1_c, _ = emit_general_jit_hostless_c('fn_jit_hostless_v1', programs, bits, checkpoint_waves, wave_size, gas_limit)
        jit2_c, affine_cnt, infos = emit_general_jit_v2_c('fn_jit_hostless_v2', programs, bits, checkpoint_waves, wave_size, gas_limit)
        self.affine_runs_proved = affine_cnt
        self.program_analyses = infos
        c_path = tmp / 'general_os_v15.c'
        so_path = tmp / 'general_os_v15.so'
        c_path.write_text('#include <stdint.h>\n#include <stddef.h>\n\n' + interp_c + '\n\n' + jit1_c + '\n\n' + jit2_c + '\n')
        res = subprocess.run(
            ['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', '-fopt-info-vec-optimized', str(c_path), '-o', str(so_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        self.vec_notes = [line for line in res.stderr.splitlines() if 'vectorized' in line]
        self.lib = ctypes.CDLL(str(so_path))
        self.archs = ('bytecode_interp', 'jit_hostless_v1', 'jit_hostless_v2')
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
