"""v1.0: Unified Autonomous GPU-Native OS functional model comparing CPU-centric, Minimal-CPU, and Hostless architectures.

Unifies:
- v01: autonomous wave-0 boot & decentralized dynamic child-task queue
- v03/v04: exact 32/64-bit modular integer arithmetic, per-owner word ACLs, transactional rollback
- v06/v07: sparse algebraic affine collapse, live-register I/O elimination, SoA/AoS, 32-lane warp atomic coalescing
- v1.0: persistent WAL checkpointing, mid-flight crash recovery, and post-commit device I/O ring (zero phantom I/O)
"""
import ctypes
from dataclasses import dataclass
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
from compiler import affine_to_sparse_terms, verify_affine_basis, _c_type, _c_lit

# App kinds in unified multi-application OS workload
APP_XADD = 0     # Hot atomic counter service (single XADD + affine prefix/suffix + post-commit I/O)
APP_TX_CAS = 1   # Stateful RMW + CAS service (LOAD + affine + STORE + CAS + post-commit I/O)
APP_SPAWN = 2    # Parent task: computes modular value, writes scratch, spawns dependent APP_CHILD task
APP_CHILD = 3    # Dynamically spawned child task: reads parent scratch, transforms, emits post-commit I/O


@dataclass(frozen=True)
class OSTask:
    tid: int
    owner: int
    app_id: int
    regs: tuple


def build_os_apps():
    """Return exact v04-compatible affine blocks used by App 0/1/2/3 (verified via 9-vector basis proof)."""
    ins = lambda op, a, b, c=0: (op, a, b, c)
    # App 0 prefix & suffix around XADD(r0, r1)
    app0_pre = (
        ins('MULI', 1, 7),
        ins('ADDI', 1, 13),
        ins('ADD', 2, 1),
        ins('SUB', 1, 3),
        ins('MULI', 2, 3),
        ins('ADD', 1, 2),
    )
    app0_post = (
        ins('ADDI', 1, 29),
        ins('ADD', 3, 1),
        ins('MULI', 3, 5),
        ins('SUB', 2, 3),
    )
    # App 1 prefix before LOAD/STORE/CAS
    app1_pre = (
        ins('ADDI', 1, 17),
        ins('MULI', 1, 9),
        ins('ADD', 2, 1),
    )
    # App 2 parent transform before scratch write + child spawn
    app2_pre = (
        ins('ADDI', 1, 5),
        ins('MULI', 1, 11),
        ins('ADD', 1, 2),
    )
    return dict(app0_pre=app0_pre, app0_post=app0_post, app1_pre=app1_pre, app2_pre=app2_pre)


def _eval_affine_py(ops, r, mask):
    for op, a, b, _ in ops:
        if op == 'SET':
            r[a] = b
        elif op == 'MOV':
            r[a] = r[b]
        elif op == 'ADD':
            r[a] = (r[a] + r[b]) & mask
        elif op == 'SUB':
            r[a] = (r[a] - r[b]) & mask
        elif op == 'ADDI':
            r[a] = (r[a] + b) & mask
        elif op == 'MULI':
            r[a] = (r[a] * b) & mask
        else:
            raise ValueError(op)


def os_reference(bits, memory, rights, tasks, checkpoint_waves=4, wave_size=32, crash_after_wave=None):
    """Independent scalar Python oracle for v1.0 autonomous OS semantics, WAL checkpoints, and crash recovery.

    Semantics:
    - Guest executes root tasks in waves of `wave_size`. Authorized APP_SPAWN tasks enqueue a dependent
      APP_CHILD task into the OS work queue; child tasks execute after root waves in deterministic order.
    - Every task either commits all memory writes, registers, child spawn, and 1 post-commit device I/O record
      (tid, result_word), OR on any ACL/bounds fault rolls back completely (zero memory/I/O/spawn side effects).
    - Every `checkpoint_waves` waves, committed shared memory and I/O ring length are persisted to NV WAL.
    - If `crash_after_wave` is set, volatile memory and uncommitted I/O are wiped after that wave, and the OS
      reboots from the last committed NV WAL checkpoint and re-executes uncommitted tasks from that boundary,
      producing an identical final state with zero duplicate I/O.
    """
    if bits not in (32, 64) or not memory or not rights:
        raise ValueError('invalid OS state')
    mask = (1 << bits) - 1
    apps = build_os_apps()

    def run_task(mem, t, next_child_tid):
        r = list(t.regs)
        own_acl = rights[t.owner]
        mlen = len(mem)
        app = t.app_id
        if app == APP_XADD:
            _eval_affine_py(apps['app0_pre'], r, mask)
            r[1] ^= r[3]
            addr = r[0]
            if addr >= mlen or (own_acl[addr] & (READ | WRITE)) != (READ | WRITE):
                return False, t.regs, None, None
            old = mem[addr]
            mem[addr] = (old + r[1]) & mask
            r[1] = old
            _eval_affine_py(apps['app0_post'], r, mask)
            return True, tuple(r), (t.tid, r[2]), None
        elif app == APP_TX_CAS:
            _eval_affine_py(apps['app1_pre'], r, mask)
            addr = r[0]
            if addr >= mlen or (own_acl[addr] & (READ | WRITE)) != (READ | WRITE):
                return False, t.regs, None, None
            old = mem[addr]
            v = (old + r[2] + 5) & mask
            # Shadow write + CAS(addr, expected=v, new=r[5]+1) always succeeds on shadow == v
            new_val = (r[5] + 1) & mask
            mem[addr] = new_val
            r[4] = v
            r[2] ^= r[4]
            return True, tuple(r), (t.tid, r[2]), None
        elif app == APP_SPAWN:
            _eval_affine_py(apps['app2_pre'], r, mask)
            addr = r[0]
            if addr >= mlen or (own_acl[addr] & (READ | WRITE)) != (READ | WRITE):
                return False, t.regs, None, None
            mem[addr] = r[1]
            # Spawn dependent child task targeting same scratch address
            child_regs = (addr, r[1], t.tid & mask, 0, 0, 0, 0, 0)
            child = OSTask(next_child_tid, t.owner, APP_CHILD, child_regs)
            return True, tuple(r), (t.tid, r[1]), child
        elif app == APP_CHILD:
            addr = r[0]
            if addr >= mlen or (own_acl[addr] & READ) != READ:
                return False, t.regs, None, None
            val = mem[addr]
            out_word = ((val * 3) + r[2]) & mask
            r[3] = out_word
            return True, tuple(r), (t.tid, out_word), None
        else:
            raise ValueError(f'unknown app_id: {app}')

    # Execute wave-by-wave with WAL checkpointing and optional injected mid-flight crash recovery
    mem = list(memory)
    io_ring = []
    outcomes = {}
    children = []
    next_child_tid = len(tasks)
    faults = 0

    # NV WAL snapshot state
    nv_mem = list(memory)
    nv_io_len = 0
    nv_wave_idx = 0
    nv_children = []
    nv_next_child_tid = len(tasks)
    wal_checkpoints = 0
    recovered_tasks = 0

    # Phase A: root waves
    total_root_waves = (len(tasks) + wave_size - 1) // wave_size
    w = 0
    crashed_once = False
    while w < total_root_waves:
        start = w * wave_size
        end = min(len(tasks), start + wave_size)
        for i in range(start, end):
            t = tasks[i]
            ok, out_r, io_rec, child = run_task(mem, t, next_child_tid)
            outcomes[t.tid] = (ok, out_r)
            if ok:
                io_ring.append(io_rec)
                if child is not None:
                    children.append(child)
                    next_child_tid += 1
            else:
                faults += 1
        w += 1
        if w % checkpoint_waves == 0 or w == total_root_waves:
            nv_mem = list(mem)
            nv_io_len = len(io_ring)
            nv_wave_idx = w
            nv_children = list(children)
            nv_next_child_tid = next_child_tid
            wal_checkpoints += 1
        if crash_after_wave is not None and not crashed_once and w == crash_after_wave and w < total_root_waves:
            # Simulate power loss: wipe volatile mem & uncommitted I/O, reboot from NV WAL
            crashed_once = True
            mem = list(nv_mem)
            del io_ring[nv_io_len:]
            children = list(nv_children)
            next_child_tid = nv_next_child_tid
            recovered_tasks = (w - nv_wave_idx) * wave_size
            w = nv_wave_idx
            # Re-count faults cleanly for replayed tasks by tracking exact outcomes
            faults = sum(1 for tid in range(nv_wave_idx * wave_size) if not outcomes[tid][0])

    # Phase B: dynamically spawned child tasks
    for child in children:
        ok, out_r, io_rec, _ = run_task(mem, child, next_child_tid)
        outcomes[child.tid] = (ok, out_r)
        if ok:
            io_ring.append(io_rec)
        else:
            faults += 1
    nv_mem = list(mem)
    wal_checkpoints += 1

    return dict(
        mem=tuple(mem),
        nv_mem=tuple(nv_mem),
        io_ring=tuple(io_ring),
        outcomes=outcomes,
        spawned_children=len(children),
        faults=faults,
        wal_checkpoints=wal_checkpoints,
        recovered_tasks=recovered_tasks,
    )


def _emit_sparse_c(ops, bits, indent='      '):
    ok, ce = verify_affine_basis(ops, bits)
    if not ok:
        raise AssertionError(f'affine basis proof failed: {ce}')
    ctype = _c_type(bits)
    sparse = affine_to_sparse_terms(ops, bits)
    lines = [f'{indent}{{']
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
    return lines


def _emit_direct_c(ops, bits, indent='      '):
    ctype = _c_type(bits)
    lines = []
    for op, a, b, _ in ops:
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
    return lines


def emit_os_arch_c(func_name, arch, bits, checkpoint_waves=4, wave_size=32):
    """Emit C11 executable kernel for one of three OS architectures:
      - 'cpu_centric': host-driven per-wave AoS direct execution (host_syncs = waves + child_waves + checkpoints)
      - 'minimal_cpu': minimal CPU control plane + algebraic-fused SoA data plane (host_syncs = phase transitions + checkpoints)
      - 'hostless': autonomous persistent-wave GPU-native OS (host_syncs = 1 launch; warp atomic coalescing on App 0)
    """
    ctype = _c_type(bits)
    apps = build_os_apps()
    use_soa = arch in ('minimal_cpu', 'hostless')
    use_fused = arch in ('minimal_cpu', 'hostless')
    emit_aff = _emit_sparse_c if use_fused else _emit_direct_c

    def load_r(j, idx='i'):
        return f'regs_in[{j} * n + {idx}]' if use_soa else f'regs_in[{idx} * {REGS} + {j}]'
    def store_r(j, idx='i'):
        return f'regs_out[{j} * n + {idx}]' if use_soa else f'regs_out[{idx} * {REGS} + {j}]'

    lines = [
        f'void {func_name}(const {ctype} * restrict regs_in, {ctype} * restrict regs_out, const uint32_t * restrict owners, '
        f'const uint8_t * restrict app_ids, uint8_t * restrict ok_out, '
        f'{ctype} * restrict mem, {ctype} * restrict nv_mem, size_t mem_len, '
        f'const uint8_t * restrict acl, size_t n, '
        f'uint32_t * restrict io_tid, {ctype} * restrict io_val, '
        f'uint32_t * restrict child_owner, {ctype} * restrict child_addr, {ctype} * restrict child_tid_mod, '
        f'int crash_after_wave, uint64_t * restrict stats) {{',
        '  // stats: [0]=io_len, [1]=spawned_children, [2]=faults, [3]=host_syncs, [4]=global_atomics, [5]=wal_checkpoints, [6]=recovered_tasks',
        '  size_t io_len = 0, child_cnt = 0;',
        '  uint64_t faults = 0, host_syncs = 1, g_atomics = 0, wal_ckpts = 0, recovered = 0;',
        '  size_t nv_io_len = 0, nv_child_cnt = 0, nv_wave = 0;',
        '  for (size_t m = 0; m < mem_len; m++) nv_mem[m] = mem[m];',
        f'  size_t total_waves = (n + {wave_size - 1}) / {wave_size};',
        '  int crashed_once = 0;',
        '  size_t w = 0;',
        '  while (w < total_waves) {',
        f'    size_t start = w * {wave_size};',
        f'    size_t end = (start + {wave_size} < n) ? (start + {wave_size}) : n;',
    ]

    if arch == 'cpu_centric':
        lines.append('    host_syncs++; // Host CPU dispatches each wave')
    elif arch == 'minimal_cpu':
        # Minimal CPU syncs only when wave has irregular APP_TX_CAS or at checkpoint
        lines.append('    int has_irregular = 0;')
        lines.append('    for (size_t i = start; i < end; i++) { if (app_ids[i] == 1) { has_irregular = 1; break; } }')
        lines.append('    if (has_irregular) host_syncs++;')

    if arch == 'hostless':
        # Fast path: if entire 32-lane wave is homogeneous APP_XADD, execute warp-coalesced atomic update!
        lines.append('    int all_xadd = 1;')
        lines.append('    for (size_t i = start; i < end; i++) { if (app_ids[i] != 0) { all_xadd = 0; break; } }')
        lines.append('    if (all_xadd) {')
        lines.append(f'      {ctype} w_addr[{wave_size}], w_delta[{wave_size}], w_r2[{wave_size}], w_r3[{wave_size}];')
        lines.append(f'      uint8_t w_ok[{wave_size}], w_done[{wave_size}];')
        lines.append('      size_t len = end - start;')
        lines.append('      for (size_t lane = 0; lane < len; lane++) {')
        lines.append('        size_t i = start + lane;')
        lines.append(f'        {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r3 = {load_r(3)};')
        lines.extend(emit_aff(apps['app0_pre'], bits, '        '))
        lines.append('        r1 ^= r3;')
        lines.append('        w_addr[lane] = r0; w_delta[lane] = r1; w_r2[lane] = r2; w_r3[lane] = r3; w_done[lane] = 0;')
        lines.append('        uint32_t own = owners[i];')
        lines.append('        if (r0 >= mem_len || (acl[(size_t)own * mem_len + (size_t)r0] & 3u) != 3u) {')
        lines.append('          w_ok[lane] = 0; w_done[lane] = 1; faults++;')
        lines.append('        } else { w_ok[lane] = 1; }')
        lines.append('      }')
        lines.append('      for (size_t leader = 0; leader < len; leader++) {')
        lines.append('        if (w_done[leader]) continue;')
        lines.append(f'        {ctype} target = w_addr[leader], total = 0;')
        lines.append(f'        {ctype} pref[{wave_size}];')
        lines.append('        for (size_t lane = leader; lane < len; lane++) {')
        lines.append('          if (!w_done[lane] && w_addr[lane] == target) { pref[lane] = total; total = (' + ctype + ')(total + w_delta[lane]); }')
        lines.append('        }')
        lines.append(f'        {ctype} base_old = mem[(size_t)target];')
        lines.append(f'        mem[(size_t)target] = ({ctype})(base_old + total);')
        lines.append('        g_atomics++;')
        lines.append('        for (size_t lane = leader; lane < len; lane++) {')
        lines.append('          if (!w_done[lane] && w_addr[lane] == target) { w_delta[lane] = (' + ctype + ')(base_old + pref[lane]); w_done[lane] = 1; }')
        lines.append('        }')
        lines.append('      }')
        lines.append('      for (size_t lane = 0; lane < len; lane++) {')
        lines.append('        size_t i = start + lane;')
        lines.append('        ok_out[i] = w_ok[lane];')
        lines.append('        if (!w_ok[lane]) continue;')
        lines.append(f'        {ctype} r1 = w_delta[lane], r2 = w_r2[lane], r3 = w_r3[lane];')
        lines.extend(emit_aff(apps['app0_post'], bits, '        '))
        lines.append(f'        {store_r(1)} = r1; {store_r(2)} = r2; {store_r(3)} = r3;')
        lines.append('        io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;')
        lines.append('      }')
        lines.append('    } else {')
        ind = '      '
    else:
        ind = '    '

    # General per-task wave execution (handles APP_XADD, APP_TX_CAS, APP_SPAWN with exact ACL + rollback)
    lines.append(f'{ind}for (size_t i = start; i < end; i++) {{')
    lines.append(f'{ind}  uint8_t app = app_ids[i];')
    lines.append(f'{ind}  uint32_t own = owners[i];')
    lines.append(f'{ind}  const uint8_t *own_acl = acl + (size_t)own * mem_len;')
    # App 0
    lines.append(f'{ind}  if (app == 0) {{')
    lines.append(f'{ind}    {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r3 = {load_r(3)};')
    lines.extend(emit_aff(apps['app0_pre'], bits, ind + '    '))
    lines.append(f'{ind}    r1 ^= r3;')
    lines.append(f'{ind}    if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) {{ ok_out[i] = 0; faults++; continue; }}')
    lines.append(f'{ind}    {ctype} old = mem[(size_t)r0];')
    lines.append(f'{ind}    mem[(size_t)r0] = ({ctype})(old + r1);')
    lines.append(f'{ind}    g_atomics++; r1 = old;')
    lines.extend(emit_aff(apps['app0_post'], bits, ind + '    '))
    lines.append(f'{ind}    {store_r(1)} = r1; {store_r(2)} = r2; {store_r(3)} = r3;')
    lines.append(f'{ind}    ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;')
    # App 1
    lines.append(f'{ind}  }} else if (app == 1) {{')
    lines.append(f'{ind}    {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)}, r5 = {load_r(5)};')
    lines.extend(emit_aff(apps['app1_pre'], bits, ind + '    '))
    lines.append(f'{ind}    if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) {{ ok_out[i] = 0; faults++; continue; }}')
    lines.append(f'{ind}    {ctype} old = mem[(size_t)r0];')
    lines.append(f'{ind}    {ctype} v = ({ctype})(old + r2 + {_c_lit(5, bits)});')
    lines.append(f'{ind}    mem[(size_t)r0] = ({ctype})(r5 + {_c_lit(1, bits)});')
    lines.append(f'{ind}    g_atomics++; {ctype} r4 = v; r2 ^= r4;')
    lines.append(f'{ind}    {store_r(1)} = r1; {store_r(2)} = r2; {store_r(4)} = r4;')
    lines.append(f'{ind}    ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r2; io_len++;')
    # App 2 (spawn parent)
    lines.append(f'{ind}  }} else {{')
    lines.append(f'{ind}    {ctype} r0 = {load_r(0)}, r1 = {load_r(1)}, r2 = {load_r(2)};')
    lines.extend(emit_aff(apps['app2_pre'], bits, ind + '    '))
    lines.append(f'{ind}    if (r0 >= mem_len || (own_acl[(size_t)r0] & 3u) != 3u) {{ ok_out[i] = 0; faults++; continue; }}')
    lines.append(f'{ind}    mem[(size_t)r0] = r1;')
    lines.append(f'{ind}    {store_r(1)} = r1;')
    lines.append(f'{ind}    ok_out[i] = 1; io_tid[io_len] = (uint32_t)i; io_val[io_len] = r1; io_len++;')
    lines.append(f'{ind}    child_owner[child_cnt] = own; child_addr[child_cnt] = r0; child_tid_mod[child_cnt] = ({ctype})i; child_cnt++;')
    lines.append(f'{ind}  }}')
    lines.append(f'{ind}}}')

    if arch == 'hostless':
        lines.append('    }')

    # WAL Checkpoint & Optional Crash Recovery
    lines.extend([
        '    w++;',
        f'    if ((w % {checkpoint_waves} == 0) || (w == total_waves)) {{',
        '      for (size_t m = 0; m < mem_len; m++) nv_mem[m] = mem[m];',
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
        '    }',
        '  }',
        '  // Phase B: Execute dynamically spawned child tasks (APP_CHILD)',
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
        '  for (size_t m = 0; m < mem_len; m++) nv_mem[m] = mem[m];',
        '  wal_ckpts++;',
        '  if (stats) {',
        '    stats[0] = io_len; stats[1] = child_cnt; stats[2] = faults;',
        '    stats[3] = host_syncs; stats[4] = g_atomics; stats[5] = wal_ckpts; stats[6] = recovered;',
        '  }',
        '}',
    ])
    return '\n'.join(lines)


def emit_hostless_os_cuda(bits=64):
    """Emit a self-contained CUDA C++ hostless autonomous GPU-Native OS kernel (v1.0 architecture)."""
    ctype = 'unsigned int' if bits == 32 else 'unsigned long long'
    return f'''#include <stdint.h>
#include <stddef.h>

// GPU-Native OS v1.0 — Hostless Persistent-Wave Kernel (SM70+)
// Wave 0 autonomously initializes OS control state and publishes BOOT=1.
// All waves claim 32-lane batches from shared work_head, enforce per-owner ACLs,
// coalesce hot XADD atomics per warp, stage post-commit I/O, and halt when live_tasks == 0.
extern "C" __global__ void gpu_native_os_v10(
    {ctype}* __restrict__ regs_soa,
    const uint32_t* __restrict__ owners,
    const uint8_t* __restrict__ app_ids,
    uint8_t* __restrict__ ok_out,
    {ctype}* __restrict__ mem,
    size_t mem_len,
    const uint8_t* __restrict__ acl,
    size_t n,
    unsigned int* __restrict__ os_ctrl, // [0]=BOOT, [1]=WORK_HEAD, [2]=IO_TAIL, [3]=LIVE_TASKS
    uint32_t* __restrict__ io_tid,
    {ctype}* __restrict__ io_val) {{
  const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int lane = threadIdx.x & 31u;
  if (gid == 0u) {{
    os_ctrl[1] = 0u;
    os_ctrl[2] = 0u;
    os_ctrl[3] = (unsigned int)n;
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

    {ctype} addr = regs_soa[0 * n + i];
    {ctype} delta = regs_soa[1 * n + i];
    uint32_t own = owners[i];
    uint8_t good = (addr < mem_len && (acl[(size_t)own * mem_len + (size_t)addr] & 3u) == 3u) ? 1u : 0u;
    unsigned int valid_mask = __ballot_sync(active, good != 0u);
    if (good) {{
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
      if ((int)lane == leader) base_old = atomicAdd(&mem[(size_t)addr], total);
      base_old = __shfl_sync(peers, base_old, leader);
      {ctype} res = ({ctype})(base_old + prefix);
      regs_soa[1 * n + i] = res;
      unsigned int io_slot = atomicAdd(&os_ctrl[2], 1u);
      io_tid[io_slot] = (uint32_t)i;
      io_val[io_slot] = res;
    }}
    ok_out[i] = good;
    atomicSub(&os_ctrl[3], 1u);
  }}
}}
'''


class OSArchLibrary:
    """Compiles cpu_centric, minimal_cpu, and hostless v1.0 C11 OS engines into a temporary shared library."""

    def __init__(self, bits, checkpoint_waves=4, wave_size=32):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self.bits = bits
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v10_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        src = ['#include <stdint.h>', '#include <stddef.h>']
        for arch in ('cpu_centric', 'minimal_cpu', 'hostless'):
            src.append(emit_os_arch_c(f'os_{arch}', arch, bits, checkpoint_waves, wave_size))
        c_path = tmp / 'os_v10.c'
        so_path = tmp / 'os_v10.so'
        c_path.write_text('\n\n'.join(src) + '\n')
        subprocess.run(['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)], check=True)
        self.lib = ctypes.CDLL(str(so_path))
        self.funcs = {}
        for arch in ('cpu_centric', 'minimal_cpu', 'hostless'):
            fn = getattr(self.lib, f'os_{arch}')
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_void_p,
            ]
            fn.restype = None
            self.funcs[arch] = fn

    def run(self, arch, bufs, crash_after_wave=0):
        regs_in, regs_out, owners, apps, ok, mem, nv_mem, acl, io_tid, io_val, c_own, c_addr, c_tid, stats = bufs
        self.funcs[arch](
            regs_in.ctypes.data, regs_out.ctypes.data, owners.ctypes.data, apps.ctypes.data, ok.ctypes.data,
            mem.ctypes.data, nv_mem.ctypes.data, len(mem), acl.ctypes.data, len(owners),
            io_tid.ctypes.data, io_val.ctypes.data,
            c_own.ctypes.data, c_addr.ctypes.data, c_tid.ctypes.data,
            crash_after_wave, stats.ctypes.data,
        )

    def close(self):
        self._tmpdir.cleanup()


def pack_os_buffers(bits, memory, rights, tasks, layout):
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
    # Max I/O records = 2 * n (every root + at most 1 child per root)
    io_tid = np.zeros(2 * n, dtype=np.uint32)
    io_val = np.zeros(2 * n, dtype=dtype)
    c_own = np.zeros(n, dtype=np.uint32)
    c_addr = np.zeros(n, dtype=dtype)
    c_tid = np.zeros(n, dtype=dtype)
    stats = np.zeros(7, dtype=np.uint64)
    regs_out = regs.copy()
    return (regs, regs_out, owners, apps, ok, mem, nv_mem, acl, io_tid, io_val, c_own, c_addr, c_tid, stats)
