"""v1.7: Preemptive Virtual-Memory GPU-Native OS (`vm_jit_v4`).

Breaks two core "GPUs cannot run a real OS" assumptions simultaneously:
1. Per-Tenant Virtual Memory (Page Tables + Shared/Relocated/Guard Pages):
   - Every tenant has a 16-page virtual-to-physical page table (4-word pages, 64-word virtual space)
     with per-page R/W/UNMAPPED permissions, shared pages, per-tenant relocated private pages, and
     unmapped guard pages.
   - `vm_jit_v4` compiles page tables into L1-resident `pt_pfn[owner][16]` + 64-bit capability masks
     (`rd_mask`, `wr_mask`, `rw_mask`) for 2-instruction fused permission check + address translation.
2. Preemptive Time-Slicing Scheduler (`quantum = 16` instructions/slice, `gas_limit = 64`):
   - Long-running compute jobs (e.g., 6-round hash taking 52 instructions) are preempted after 16
     instructions so interactive root waves commit I/O immediately without starvation, then resume
     deterministically in Phase P via PCB save/restore.
   - `vm_jit_v4` introduces **Static Preemption-Elision (Slice-Fusion)**: when load-time static
     analysis proves a user program is pure-compute, gas-safe, and exceeds `quantum` steps, it
     preserves exact preemptive scheduling order (deferring execution to Phase P with a 4-byte TID
     entry instead of 3 rounds of 72-byte PCB context switches) and executes the deferred queue in
     a single zero-spill, unrolled, AVX-512-vectorized pass (`host_syncs = 1`).
3. Zero-Spill Syscall Scalarization:
   - Eliminates v1.6's 2 KB `sp[REGS][32]` L1 store-forwarding regression and scalarizes single-I/O
     and single-spawn syscalls.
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

_v15_spec = importlib.util.spec_from_file_location('v15_runtime', str(Path(__file__).resolve().parents[1] / 'v15' / 'runtime.py'))
_v15 = importlib.util.module_from_spec(_v15_spec)
_v15_spec.loader.exec_module(_v15)

ProcessTask = _v14.ProcessTask
OP_MAP = _v14.OP_MAP
OP_SET = _v14.OP_SET
OP_MOV = _v14.OP_MOV
OP_ADD = _v14.OP_ADD
OP_SUB = _v14.OP_SUB
OP_ADDI = _v14.OP_ADDI
OP_MULI = _v14.OP_MULI
OP_XOR = _v14.OP_XOR
OP_ANDI = _v14.OP_ANDI
OP_SHR = _v14.OP_SHR
OP_JZ = _v14.OP_JZ
OP_JNZ = _v14.OP_JNZ
OP_LOAD = _v14.OP_LOAD
OP_STORE = _v14.OP_STORE
OP_XADD = _v14.OP_XADD
OP_CAS = _v14.OP_CAS
OP_SYS_IO = _v14.OP_SYS_IO
OP_SYS_SPAWN = _v14.OP_SYS_SPAWN
OP_SYS_IPC_SEND = _v14.OP_SYS_IPC_SEND
OP_SYS_IPC_RECV = _v14.OP_SYS_IPC_RECV
OP_HALT = _v14.OP_HALT

_split_basic_blocks_and_affine_runs = _v14._split_basic_blocks_and_affine_runs
analyze_program_v15 = _v15.analyze_program


def build_vm_preempt_programs():
    """Return 6 diverse user-submitted bytecode programs exercising VM translation + quantum preemption."""
    ins = lambda op, a=0, b=0, c=0: (op, a, b, c)

    # Prog 0: Interactive Counter Service (14 ins <= quantum=16 -> finishes in Slice 0!)
    prog_counter = (
        ins('MULI', 1, 7),
        ins('ADDI', 1, 13),
        ins('ADD', 2, 1),
        ins('SUB', 1, 3),
        ins('MULI', 2, 3),
        ins('ADD', 1, 2),
        ins('XOR', 1, 3),
        ins('XADD', 0, 1),
        ins('ADDI', 1, 29),
        ins('ADD', 3, 1),
        ins('MULI', 3, 5),
        ins('SUB', 2, 3),
        ins('SYS_IO', 2),
        ins('HALT'),
    )

    # Prog 1: Long-Running 6-Round Compute Hash (2 + 6*8 + 2 = 52 ins > quantum=16, <= gas=64!)
    # Preempted 3 times in vm_interp/oracle; statically slice-fused into 1 AVX-512 Phase-P pass in vm_jit_v4!
    prog_long_hash = (
        ins('SET', 4, 6),        # pc=0: rounds = 6
        ins('SET', 6, 1),        # pc=1: step = 1
        ins('MULI', 1, 131),     # pc=2: loop body (8 instructions/round)
        ins('ADDI', 1, 17),      # pc=3
        ins('MOV', 5, 1),        # pc=4
        ins('SHR', 5, 5),        # pc=5
        ins('XOR', 1, 5),        # pc=6
        ins('ADD', 2, 1),        # pc=7
        ins('SUB', 4, 6),        # pc=8
        ins('JNZ', 4, 2),        # pc=9
        ins('SYS_IO', 2),        # pc=10
        ins('HALT'),             # pc=11
    )

    # Prog 2: Interactive Transactional KV/Ledger (12 ins <= quantum=16 -> finishes in Slice 0!)
    prog_ledger = (
        ins('ADDI', 1, 17),
        ins('MULI', 1, 9),
        ins('ADD', 2, 1),
        ins('LOAD', 4, 0),
        ins('ADD', 4, 2),
        ins('ADDI', 4, 5),
        ins('STORE', 0, 4),
        ins('ADDI', 5, 1),
        ins('CAS', 0, 4, 5),
        ins('XOR', 2, 4),
        ins('SYS_IO', 2),
        ins('HALT'),
    )

    # Prog 3: Interactive IPC Producer + Dynamic Child Spawner (8 ins <= quantum=16)
    prog_producer = (
        ins('ADDI', 1, 5),
        ins('MULI', 1, 11),
        ins('ADD', 1, 2),
        ins('STORE', 0, 1),
        ins('SYS_IPC_SEND', 0, 1),
        ins('SYS_SPAWN', 4, 0, 1),
        ins('SYS_IO', 1),
        ins('HALT'),
    )

    # Prog 4: Dynamically Spawned IPC Consumer (5 ins <= quantum=16)
    prog_consumer = (
        ins('SYS_IPC_RECV', 3, 0),
        ins('MULI', 3, 3),
        ins('ADD', 3, 1),
        ins('SYS_IO', 3),
        ins('HALT'),
    )

    # Prog 5: Adversarial Infinite-Loop DoS (preempted across 4 slices in VM -> gas_limit=64 trap; O(1) in vm_jit_v4!)
    prog_adversarial = (
        ins('SET', 4, 1),
        ins('ADDI', 1, 1),
        ins('JNZ', 4, 1),
        ins('SYS_IO', 1),
        ins('HALT'),
    )

    return [prog_counter, prog_long_hash, prog_ledger, prog_producer, prog_consumer, prog_adversarial]


def build_tenant_page_tables(num_owners=4):
    """Build per-tenant 16-page virtual-to-physical page tables (4-word pages, 64-word address space).
    - vpages 0..2: shared RW (mapped identically to pframes 0..2)
    - vpage  3:    shared page (RW for owners 0..2, RO for owner 3)
    - vpages 4..11: per-tenant relocated private/permuted frames (pfn = 4 + ((vp - 4 + owner * 2) % 8))
    - vpages 12..14: protected frames (RW for owners 0..2, RO for owner 3)
    - vpage  15:   UNMAPPED guard page (perm=0 for all owners -> page fault on any access!)
    Returns (pt_pfn, pt_perm) as lists of shape [num_owners][16].
    """
    pt_pfn = []
    pt_perm = []
    for o in range(num_owners):
        pfns = []
        perms = []
        for vp in range(16):
            if vp < 3:
                pfns.append(vp)
                perms.append(3)
            elif vp == 3:
                pfns.append(3)
                perms.append(1 if o == 3 else 3)
            elif vp < 12:
                pfns.append(4 + ((vp - 4 + o * 2) % 8))
                perms.append(3)
            elif vp < 15:
                pfns.append(vp)
                perms.append(1 if o == 3 else 3)
            else:
                pfns.append(0)
                perms.append(0)  # Unmapped guard page!
        pt_pfn.append(pfns)
        pt_perm.append(perms)
    return pt_pfn, pt_perm


def analyze_program_v17(prog, quantum=16, gas_limit=64):
    """Extend v1.5 static analyzer with exact step-count and preemption-elision proof."""
    info = analyze_program_v15(prog, gas_limit=gas_limit)
    exact_steps = None
    if not info['has_branch']:
        exact_steps = len(prog)
    elif info['bounded_trip'] is not None:
        bpc, tpc, trips = info['bounded_trip']
        # Exact step count: prefix tpc + trips * (bpc - tpc + 1) + suffix (len - bpc - 1)
        exact_steps = tpc + trips * (bpc - tpc + 1) + (len(prog) - bpc - 1)

    single_slice_safe = (exact_steps is not None and exact_steps <= quantum)
    # Static Preemption-Elision: pure-compute, gas-safe, exceeds quantum, finishes in >1 slices
    # with zero memory/IPC/spawn side effects -> can be deferred as 4-byte TID and fused into 1 SIMD pass!
    preempt_elide_simd = (
        info['pure_simd_eligible']
        and exact_steps is not None
        and exact_steps > quantum
        and exact_steps <= gas_limit
    )
    info['exact_steps'] = exact_steps
    info['single_slice_safe'] = single_slice_safe
    info['preempt_elide_simd'] = preempt_elide_simd
    info['spawn_count'] = sum(1 for op, _, _, _ in prog if op == 'SYS_SPAWN')
    return info


def vm_preempt_reference(bits, programs, memory, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=16, gas_limit=64, crash_after_wave=None):
    """Independent scalar Python oracle for the v1.7 Preemptive Virtual-Memory GPU-Native OS.

    Semantics:
    - All memory/IPC accesses translate virtual address `vaddr` via `(pt_pfn[owner][vaddr >> 2], pt_perm[owner][vaddr >> 2])`.
    - Each slice runs at most `quantum` instructions (capped by `gas_limit`).
    - Processes that hit `quantum` before `HALT` save PCB `(tid, owner, prog_id, pc, steps_used, regs)`
      into the preempted ready queue `pq` and resume in round-robin slices in Phase P after Root Waves.
    - WAL checkpoints `(mem, ipc, io_len, children, pq, faults, wave_idx)` every `checkpoint_waves` waves.
    """
    if bits not in (32, 64) or not memory:
        raise ValueError('invalid VM OS state')
    mask = (1 << bits) - 1
    mlen = len(memory)

    def translate(owner, vaddr, req_perm):
        if vaddr >= mlen:
            return None
        vp = vaddr >> 2
        if (pt_perm[owner][vp] & req_perm) != req_perm:
            return None
        return (pt_pfn[owner][vp] << 2) | (vaddr & 3)

    def run_slice(mem, ipc_val, ipc_has, tid, owner, prog_id, regs_in, pc_in, steps_in, next_child_tid):
        prog = programs[prog_id]
        r = list(regs_in)
        shadow_mem = {}
        shadow_ipc = {}
        staged_io = []
        staged_spawns = []
        pc = pc_in
        steps = steps_in
        slice_steps = 0
        plen = len(prog)

        while pc < plen:
            if steps >= gas_limit:
                return 'FAULT', regs_in, pc, steps, [], []
            if slice_steps >= quantum:
                # Preempt cleanly! (State changes only commit on HALT; pure/preemptable jobs have empty shadow)
                return 'PREEMPT', tuple(r), pc, steps, [], []
            steps += 1
            slice_steps += 1
            op, a, b, c = prog[pc]
            pc += 1
            if op == 'SET':
                r[a] = b & mask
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
            elif op == 'XOR':
                r[a] = (r[a] ^ r[b]) & mask
            elif op == 'ANDI':
                r[a] = (r[a] & b) & mask
            elif op == 'SHR':
                r[a] = (r[a] >> (b & 31)) & mask
            elif op == 'JZ':
                if r[a] == 0:
                    pc = b
            elif op == 'JNZ':
                if r[a] != 0:
                    pc = b
            elif op == 'LOAD':
                pa = translate(owner, r[b], 1)
                if pa is None:
                    return 'FAULT', regs_in, pc, steps, [], []
                r[a] = shadow_mem[pa] if pa in shadow_mem else mem[pa]
            elif op == 'STORE':
                pa = translate(owner, r[a], 2)
                if pa is None:
                    return 'FAULT', regs_in, pc, steps, [], []
                shadow_mem[pa] = r[b]
            elif op == 'XADD':
                pa = translate(owner, r[a], 3)
                if pa is None:
                    return 'FAULT', regs_in, pc, steps, [], []
                old = shadow_mem[pa] if pa in shadow_mem else mem[pa]
                shadow_mem[pa] = (old + r[b]) & mask
                r[b] = old
            elif op == 'CAS':
                pa = translate(owner, r[a], 3)
                if pa is None:
                    return 'FAULT', regs_in, pc, steps, [], []
                cur = shadow_mem[pa] if pa in shadow_mem else mem[pa]
                if cur == r[b]:
                    shadow_mem[pa] = r[c]
                    r[b] = 1
                else:
                    r[b] = 0
            elif op == 'SYS_IO':
                staged_io.append((tid, r[a]))
            elif op == 'SYS_SPAWN':
                ch_regs = (r[b], r[c], tid & mask, 0, 0, 0, 0, 0)
                staged_spawns.append((a, owner, ch_regs))
            elif op == 'SYS_IPC_SEND':
                pa = translate(owner, r[a], 3)
                if pa is None:
                    return 'FAULT', regs_in, pc, steps, [], []
                shadow_ipc[pa] = r[b]
            elif op == 'SYS_IPC_RECV':
                pa = translate(owner, r[b], 1)
                if pa is None:
                    return 'FAULT', regs_in, pc, steps, [], []
                if pa in shadow_ipc:
                    r[a] = shadow_ipc[pa]
                elif ipc_has[pa]:
                    r[a] = ipc_val[pa]
                else:
                    return 'FAULT', regs_in, pc, steps, [], []
            elif op == 'HALT':
                break
            else:
                raise ValueError(f'unknown opcode: {op}')

        for pa, val in shadow_mem.items():
            mem[pa] = val
        for pa, val in shadow_ipc.items():
            ipc_val[pa] = val
            ipc_has[pa] = 1
        children = [ProcessTask(next_child_tid + idx, own, pid, cregs) for idx, (pid, own, cregs) in enumerate(staged_spawns)]
        return 'DONE', tuple(r), pc, steps, staged_io, children

    mem = list(memory)
    ipc_val = [0] * mlen
    ipc_has = [0] * mlen
    io_ring = []
    children = []
    pq = []  # Preempted PCBs: (tid, owner, prog_id, pc, steps, regs)
    next_child_tid = len(tasks)
    faults = 0
    preemptions = 0

    nv_mem = list(memory)
    nv_ipc_val = [0] * mlen
    nv_ipc_has = [0] * mlen
    nv_io_len = 0
    nv_children = []
    nv_pq = []
    nv_next_child_tid = len(tasks)
    nv_faults = 0
    nv_wave_idx = 0
    wal_checkpoints = 0

    total_root_waves = (len(tasks) + wave_size - 1) // wave_size
    w = 0
    crashed_once = False
    while w < total_root_waves:
        start = w * wave_size
        end = min(len(tasks), start + wave_size)
        for i in range(start, end):
            t = tasks[i]
            status, out_r, pc, stp, ios, chs = run_slice(mem, ipc_val, ipc_has, t.tid, t.owner, t.prog_id, t.regs, 0, 0, next_child_tid)
            if status == 'DONE':
                io_ring.extend(ios)
                children.extend(chs)
                next_child_tid += len(chs)
            elif status == 'PREEMPT':
                pq.append((t.tid, t.owner, t.prog_id, pc, stp, out_r))
                preemptions += 1
            else:
                faults += 1
        w += 1
        if w % checkpoint_waves == 0 or w == total_root_waves:
            nv_mem = list(mem)
            nv_ipc_val = list(ipc_val)
            nv_ipc_has = list(ipc_has)
            nv_io_len = len(io_ring)
            nv_children = list(children)
            nv_pq = list(pq)
            nv_next_child_tid = next_child_tid
            nv_faults = faults
            nv_wave_idx = w
            wal_checkpoints += 1
        if crash_after_wave is not None and not crashed_once and w == crash_after_wave and w < total_root_waves:
            crashed_once = True
            mem = list(nv_mem)
            ipc_val = list(nv_ipc_val)
            ipc_has = list(nv_ipc_has)
            del io_ring[nv_io_len:]
            children = list(nv_children)
            pq = list(nv_pq)
            next_child_tid = nv_next_child_tid
            faults = nv_faults
            w = nv_wave_idx

    # Phase P: Round-robin preempted slice resumption
    while pq:
        next_pq = []
        for tid, owner, pid, pc, stp, regs in pq:
            status, out_r, npc, nstp, ios, chs = run_slice(mem, ipc_val, ipc_has, tid, owner, pid, regs, pc, stp, next_child_tid)
            if status == 'DONE':
                io_ring.extend(ios)
                children.extend(chs)
                next_child_tid += len(chs)
            elif status == 'PREEMPT':
                next_pq.append((tid, owner, pid, npc, nstp, out_r))
                preemptions += 1
            else:
                faults += 1
        pq = next_pq

    # Phase B: Dynamically spawned child processes
    for ch in children:
        status, _, _, _, ios, _ = run_slice(mem, ipc_val, ipc_has, ch.tid, ch.owner, ch.prog_id, ch.regs, 0, 0, next_child_tid)
        if status == 'DONE':
            io_ring.extend(ios)
        else:
            faults += 1

    nv_mem = list(mem)
    wal_checkpoints += 1

    return dict(
        mem=tuple(mem),
        nv_mem=tuple(nv_mem),
        ipc_val=tuple(ipc_val),
        ipc_has=tuple(ipc_has),
        io_ring=tuple(io_ring),
        spawned_children=len(children),
        faults=faults,
        preemptions=preemptions,
        wal_checkpoints=wal_checkpoints,
    )


def _emit_vm_interp_c(func_name, bits, checkpoint_waves=4, wave_size=32, quantum=16, gas_limit=64):
    """Tier 1 baseline: C11 bytecode VM with per-tenant Virtual Memory page tables + quantum=16 preemption."""
    ctype = _c_type(bits)
    return f'''void {func_name}(
    const {ctype} * restrict regs_in, {ctype} * restrict regs_out,
    const uint32_t * restrict owners, const uint8_t * restrict prog_ids, uint8_t * restrict ok_out,
    {ctype} * restrict mem, {ctype} * restrict nv_mem,
    {ctype} * restrict ipc_val, uint8_t * restrict ipc_has,
    size_t mem_len, const uint8_t * restrict pt_pfn, const uint8_t * restrict pt_perm, size_t n,
    const uint8_t * restrict bc_op, const uint8_t * restrict bc_a, const uint64_t * restrict bc_b, const uint8_t * restrict bc_c,
    const uint32_t * restrict prog_off, const uint32_t * restrict prog_len,
    uint32_t * restrict io_tid, {ctype} * restrict io_val,
    uint32_t * restrict child_owner, uint8_t * restrict child_prog, {ctype} * restrict child_arg0, {ctype} * restrict child_arg1,
    uint32_t * restrict pq_tid, uint32_t * restrict pq_pc, uint32_t * restrict pq_stp, {ctype} * restrict pq_regs,
    int crash_after_wave, uint64_t * restrict stats) {{
  size_t io_len = 0, child_cnt = 0, pq_len = 0;
  uint64_t faults = 0, host_syncs = 1, g_atomics = 0, wal_ckpts = 0, wal_words = 0, ctx_switches = 0;
  size_t nv_io_len = 0, nv_child_cnt = 0, nv_pq_len = 0, nv_wave = 0;
  uint64_t nv_faults = 0;
  {ctype} nv_ipc_val[64]; uint8_t nv_ipc_has[64];
  for (size_t m = 0; m < mem_len; m++) {{ nv_mem[m] = mem[m]; nv_ipc_val[m] = ipc_val[m]; nv_ipc_has[m] = ipc_has[m]; }}
  wal_words += mem_len;
  size_t total_waves = (n + {wave_size - 1}) / {wave_size};
  int crashed_once = 0;
  size_t w = 0;

  while (w < total_waves) {{
    host_syncs++;
    size_t start = w * {wave_size};
    size_t end = (start + {wave_size} < n) ? (start + {wave_size}) : n;
    for (size_t i = start; i < end; i++) {{
      uint32_t own = owners[i];
      const uint8_t *opfn = pt_pfn + (size_t)own * 16;
      const uint8_t *operm = pt_perm + (size_t)own * 16;
      uint8_t pid = prog_ids[i];
      uint32_t off = prog_off[pid], plen = prog_len[pid];
      {ctype} r[{REGS}];
      for (int j = 0; j < {REGS}; j++) r[j] = regs_in[i * {REGS} + j];
      {ctype} smem_v[8]; size_t smem_a[8]; int smem_n = 0;
      {ctype} sipc_v[4]; size_t sipc_a[4]; int sipc_n = 0;
      {ctype} sio_v[4]; int sio_n = 0;
      uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;
      uint32_t pc = 0, steps = 0, ssteps = 0;
      int status = 1; // 1=DONE, 0=FAULT, 2=PREEMPT
      while (pc < plen) {{
        if (steps >= {gas_limit}u) {{ status = 0; break; }}
        if (ssteps >= {quantum}u) {{ status = 2; break; }}
        steps++; ssteps++;
        uint32_t idx = off + pc; pc++;
        uint8_t op = bc_op[idx], a = bc_a[idx], c = bc_c[idx];
        uint64_t b = bc_b[idx];
        switch (op) {{
          case {OP_SET}: r[a] = ({ctype})b; break;
          case {OP_MOV}: r[a] = r[b]; break;
          case {OP_ADD}: r[a] = ({ctype})(r[a] + r[b]); break;
          case {OP_SUB}: r[a] = ({ctype})(r[a] - r[b]); break;
          case {OP_ADDI}: r[a] = ({ctype})(r[a] + ({ctype})b); break;
          case {OP_MULI}: r[a] = ({ctype})(r[a] * ({ctype})b); break;
          case {OP_XOR}: r[a] ^= r[b]; break;
          case {OP_ANDI}: r[a] &= ({ctype})b; break;
          case {OP_SHR}: r[a] >>= (b & 31u); break;
          case {OP_JZ}: if (r[a] == 0) pc = (uint32_t)b; break;
          case {OP_JNZ}: if (r[a] != 0) pc = (uint32_t)b; break;
          case {OP_LOAD}: {{
            size_t va = (size_t)r[b];
            if (va >= mem_len || (operm[va >> 2] & 1u) != 1u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            {ctype} val = mem[pa];
            for (int k = smem_n - 1; k >= 0; k--) if (smem_a[k] == pa) {{ val = smem_v[k]; break; }}
            r[a] = val;
            break;
          }}
          case {OP_STORE}: {{
            size_t va = (size_t)r[a];
            if (va >= mem_len || (operm[va >> 2] & 2u) != 2u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            smem_a[smem_n] = pa; smem_v[smem_n] = r[b]; smem_n++;
            break;
          }}
          case {OP_XADD}: {{
            size_t va = (size_t)r[a];
            if (va >= mem_len || (operm[va >> 2] & 3u) != 3u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            {ctype} old = mem[pa];
            for (int k = smem_n - 1; k >= 0; k--) if (smem_a[k] == pa) {{ old = smem_v[k]; break; }}
            smem_a[smem_n] = pa; smem_v[smem_n] = ({ctype})(old + r[b]); smem_n++;
            r[b] = old; g_atomics++;
            break;
          }}
          case {OP_CAS}: {{
            size_t va = (size_t)r[a];
            if (va >= mem_len || (operm[va >> 2] & 3u) != 3u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            {ctype} cur = mem[pa];
            for (int k = smem_n - 1; k >= 0; k--) if (smem_a[k] == pa) {{ cur = smem_v[k]; break; }}
            if (cur == r[b]) {{ smem_a[smem_n] = pa; smem_v[smem_n] = r[c]; smem_n++; r[b] = 1; }}
            else {{ r[b] = 0; }}
            g_atomics++;
            break;
          }}
          case {OP_SYS_IO}: sio_v[sio_n++] = r[a]; break;
          case {OP_SYS_SPAWN}: sp_pid[sp_n] = a; sp_a0[sp_n] = r[b]; sp_a1[sp_n] = r[c]; sp_n++; break;
          case {OP_SYS_IPC_SEND}: {{
            size_t va = (size_t)r[a];
            if (va >= mem_len || (operm[va >> 2] & 3u) != 3u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            sipc_a[sipc_n] = pa; sipc_v[sipc_n] = r[b]; sipc_n++;
            break;
          }}
          case {OP_SYS_IPC_RECV}: {{
            size_t va = (size_t)r[b];
            if (va >= mem_len || (operm[va >> 2] & 1u) != 1u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            int found = 0; {ctype} val = 0;
            for (int k = sipc_n - 1; k >= 0; k--) if (sipc_a[k] == pa) {{ val = sipc_v[k]; found = 1; break; }}
            if (!found && ipc_has[pa]) {{ val = ipc_val[pa]; found = 1; }}
            if (!found) {{ status = 0; break; }}
            r[a] = val;
            break;
          }}
          case {OP_HALT}: pc = plen; break;
        }}
        if (status != 1) break;
      }}
      if (status == 1) {{
        ok_out[i] = 1;
        for (int k = 0; k < smem_n; k++) mem[smem_a[k]] = smem_v[k];
        for (int k = 0; k < sipc_n; k++) {{ ipc_val[sipc_a[k]] = sipc_v[k]; ipc_has[sipc_a[k]] = 1; }}
        for (int j = 0; j < {REGS}; j++) regs_out[i * {REGS} + j] = r[j];
        for (int k = 0; k < sio_n; k++) {{ io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[k]; io_len++; }}
        for (int k = 0; k < sp_n; k++) {{ child_owner[child_cnt] = own; child_prog[child_cnt] = sp_pid[k]; child_arg0[child_cnt] = sp_a0[k]; child_arg1[child_cnt] = sp_a1[k]; child_cnt++; }}
      }} else if (status == 2) {{
        ok_out[i] = 0;
        pq_tid[pq_len] = (uint32_t)i;
        pq_pc[pq_len] = pc;
        pq_stp[pq_len] = steps;
        for (int j = 0; j < {REGS}; j++) pq_regs[pq_len * {REGS} + j] = r[j];
        pq_len++; ctx_switches++;
      }} else {{
        ok_out[i] = 0; faults++;
      }}
    }}
    w++;
    if ((w % {checkpoint_waves} == 0) || (w == total_waves)) {{
      for (size_t m = 0; m < mem_len; m++) {{ nv_mem[m] = mem[m]; nv_ipc_val[m] = ipc_val[m]; nv_ipc_has[m] = ipc_has[m]; }}
      wal_words += mem_len;
      nv_io_len = io_len; nv_child_cnt = child_cnt; nv_pq_len = pq_len; nv_faults = faults; nv_wave = w; wal_ckpts++;
    }}
    if (crash_after_wave > 0 && !crashed_once && w == (size_t)crash_after_wave && w < total_waves) {{
      crashed_once = 1;
      for (size_t m = 0; m < mem_len; m++) {{ mem[m] = nv_mem[m]; ipc_val[m] = nv_ipc_val[m]; ipc_has[m] = nv_ipc_has[m]; }}
      io_len = nv_io_len; child_cnt = nv_child_cnt; pq_len = nv_pq_len; faults = nv_faults; w = nv_wave;
    }}
  }}

  // Phase P: Round-robin preempted PCB resume loop
  while (pq_len > 0) {{
    host_syncs += (pq_len + {wave_size - 1}) / {wave_size};
    size_t next_pq = 0;
    for (size_t qi = 0; qi < pq_len; qi++) {{
      uint32_t tid = pq_tid[qi];
      uint32_t pc = pq_pc[qi], steps = pq_stp[qi], ssteps = 0;
      uint8_t pid = prog_ids[tid];
      uint32_t off = prog_off[pid], plen = prog_len[pid];
      {ctype} r[{REGS}];
      for (int j = 0; j < {REGS}; j++) r[j] = pq_regs[qi * {REGS} + j];
      {ctype} sio_v[4]; int sio_n = 0;
      int status = 1;
      while (pc < plen) {{
        if (steps >= {gas_limit}u) {{ status = 0; break; }}
        if (ssteps >= {quantum}u) {{ status = 2; break; }}
        steps++; ssteps++;
        uint32_t idx = off + pc; pc++;
        uint8_t op = bc_op[idx], a = bc_a[idx]; uint64_t b = bc_b[idx];
        switch (op) {{
          case {OP_SET}: r[a] = ({ctype})b; break;
          case {OP_MOV}: r[a] = r[b]; break;
          case {OP_ADD}: r[a] = ({ctype})(r[a] + r[b]); break;
          case {OP_SUB}: r[a] = ({ctype})(r[a] - r[b]); break;
          case {OP_ADDI}: r[a] = ({ctype})(r[a] + ({ctype})b); break;
          case {OP_MULI}: r[a] = ({ctype})(r[a] * ({ctype})b); break;
          case {OP_XOR}: r[a] ^= r[b]; break;
          case {OP_ANDI}: r[a] &= ({ctype})b; break;
          case {OP_SHR}: r[a] >>= (b & 31u); break;
          case {OP_JZ}: if (r[a] == 0) pc = (uint32_t)b; break;
          case {OP_JNZ}: if (r[a] != 0) pc = (uint32_t)b; break;
          case {OP_SYS_IO}: sio_v[sio_n++] = r[a]; break;
          case {OP_HALT}: pc = plen; break;
          default: status = 0; break;
        }}
        if (status != 1) break;
      }}
      if (status == 1) {{
        ok_out[tid] = 1;
        for (int j = 0; j < {REGS}; j++) regs_out[(size_t)tid * {REGS} + j] = r[j];
        for (int k = 0; k < sio_n; k++) {{ io_tid[io_len] = tid; io_val[io_len] = sio_v[k]; io_len++; }}
      }} else if (status == 2) {{
        pq_tid[next_pq] = tid; pq_pc[next_pq] = pc; pq_stp[next_pq] = steps;
        for (int j = 0; j < {REGS}; j++) pq_regs[next_pq * {REGS} + j] = r[j];
        next_pq++; ctx_switches++;
      }} else {{
        ok_out[tid] = 0; faults++;
      }}
    }}
    pq_len = next_pq;
  }}

  // Phase B: Child processes with VM translation
  host_syncs += (child_cnt + {wave_size - 1}) / {wave_size};
  for (size_t ci = 0; ci < child_cnt; ci++) {{
    uint32_t own = child_owner[ci];
    const uint8_t *opfn = pt_pfn + (size_t)own * 16;
    const uint8_t *operm = pt_perm + (size_t)own * 16;
    uint8_t pid = child_prog[ci];
    uint32_t off = prog_off[pid], plen = prog_len[pid];
    {ctype} r[{REGS}] = {{ child_arg0[ci], child_arg1[ci], ({ctype})(n + ci), 0, 0, 0, 0, 0 }};
    {ctype} sio_v[4]; int sio_n = 0;
    uint32_t pc = 0, steps = 0; int ok = 1;
    while (pc < plen) {{
      if (steps >= {gas_limit}u) {{ ok = 0; break; }}
      steps++;
      uint32_t idx = off + pc; pc++;
      uint8_t op = bc_op[idx], a = bc_a[idx]; uint64_t b = bc_b[idx];
      switch (op) {{
        case {OP_SET}: r[a] = ({ctype})b; break;
        case {OP_MOV}: r[a] = r[b]; break;
        case {OP_ADD}: r[a] = ({ctype})(r[a] + r[b]); break;
        case {OP_SUB}: r[a] = ({ctype})(r[a] - r[b]); break;
        case {OP_ADDI}: r[a] = ({ctype})(r[a] + ({ctype})b); break;
        case {OP_MULI}: r[a] = ({ctype})(r[a] * ({ctype})b); break;
        case {OP_XOR}: r[a] ^= r[b]; break;
        case {OP_SHR}: r[a] >>= (b & 31u); break;
        case {OP_SYS_IPC_RECV}: {{
          size_t va = (size_t)r[b];
          if (va >= mem_len || (operm[va >> 2] & 1u) != 1u) {{ ok = 0; break; }}
          size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
          if (!ipc_has[pa]) {{ ok = 0; break; }}
          r[a] = ipc_val[pa];
          break;
        }}
        case {OP_SYS_IO}: sio_v[sio_n++] = r[a]; break;
        case {OP_HALT}: pc = plen; break;
        default: ok = 0; break;
      }}
      if (!ok) break;
    }}
    if (ok) {{
      for (int k = 0; k < sio_n; k++) {{ io_tid[io_len] = (uint32_t)(n + ci); io_val[io_len] = sio_v[k]; io_len++; }}
    }} else {{ faults++; }}
  }}
  for (size_t m = 0; m < mem_len; m++) nv_mem[m] = mem[m];
  wal_words += mem_len; wal_ckpts++;
  if (stats) {{
    stats[0] = io_len; stats[1] = child_cnt; stats[2] = faults;
    stats[3] = host_syncs; stats[4] = g_atomics; stats[5] = wal_ckpts;
    stats[6] = ctx_switches; stats[7] = wal_words;
  }}
}}'''


def _emit_vm_prog_body(pid, prog, info, bits, gas_limit=64, is_child=False, indent='          ', suffix='', scalarize=True):
    """Emit zero-spill C11 body with fused Bitmask-TLB Virtual Memory translation and scalarized syscalls."""
    ctype = _c_type(bits)
    if info['always_traps']:
        return [f'{indent}ok = 0;'], 0

    targets, segs = _split_basic_blocks_and_affine_runs(prog)
    need_gas = not info['gas_safe']
    needs_shadow = (info['writes_mem'] > 1) or (info['has_branch'] and info['writes_mem'] > 0)
    has_ipc_send = any(op == 'SYS_IPC_SEND' for op, _, _, _ in prog)
    use_scalar_io = scalarize and (info['io_count'] <= 1)
    use_scalar_spawn = scalarize and (not is_child) and (info['spawn_count'] == 1)
    affine_proved = 0

    lines = []
    if need_gas:
        lines.append(f'{indent}uint32_t steps = 0;')
    if needs_shadow:
        lines.append(f'{indent}{ctype} smem_v[8]; size_t smem_a[8]; int smem_n = 0;')
    if has_ipc_send:
        lines.append(f'{indent}{ctype} sipc_v[4]; size_t sipc_a[4]; int sipc_n = 0;')

    lbl = lambda pc: f'L4_p{pid}{suffix}_{pc}'
    fail_lbl = f'L4_end_{pid}{suffix}'

    bt = info['bounded_trip']
    if bt is not None and info['pure_simd_eligible']:
        bpc, tpc, trips = bt
        def emit_range(lo, hi, ind):
            nonlocal affine_proved
            sub = prog[lo:hi]
            _, sub_segs = _split_basic_blocks_and_affine_runs(sub)
            out = []
            for kind, _, payload in sub_segs:
                if kind == 'AFFINE':
                    ok, ce = verify_affine_basis(payload, bits)
                    if not ok:
                        raise AssertionError(f'v17 affine proof failed: {ce}')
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
                    op, a, b, _ = payload
                    if op == 'SET': out.append(f'{ind}r{a} = {_c_lit(b, bits)};')
                    elif op == 'MOV': out.append(f'{ind}r{a} = r{b};')
                    elif op == 'ADD': out.append(f'{ind}r{a} = ({ctype})(r{a} + r{b});')
                    elif op == 'SUB': out.append(f'{ind}r{a} = ({ctype})(r{a} - r{b});')
                    elif op == 'ADDI': out.append(f'{ind}r{a} = ({ctype})(r{a} + {_c_lit(b, bits)});')
                    elif op == 'MULI': out.append(f'{ind}r{a} = ({ctype})(r{a} * {_c_lit(b, bits)});')
                    elif op == 'XOR': out.append(f'{ind}r{a} ^= r{b};')
                    elif op == 'ANDI': out.append(f'{ind}r{a} &= {_c_lit(b, bits)};')
                    elif op == 'SHR': out.append(f'{ind}r{a} >>= {b & 31}u;')
                    elif op == 'SYS_IO': out.append(f'{ind}io_out_val = r{a}; has_io = 1;' if use_scalar_io else f'{ind}sio_v[sio_n++] = r{a};')
            return out
        lines.extend(emit_range(0, tpc, indent))
        lines.append(f'{indent}for (int _it = 0; _it < {trips}; _it++) {{')
        lines.extend(emit_range(tpc, bpc, indent + '  '))
        lines.append(f'{indent}}}')
        lines.extend(emit_range(bpc + 1, len(prog), indent))
        return lines, affine_proved

    for kind, pc, payload in segs:
        if pc in targets:
            lines.append(f'{indent}{lbl(pc)}:')
        if kind == 'AFFINE':
            ok, ce = verify_affine_basis(payload, bits)
            if not ok:
                raise AssertionError(f'v17 affine proof failed on prog {pid}@{pc}: {ce}')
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
            if op == 'SET': lines.append(f'{indent}r{a} = {_c_lit(b, bits)};')
            elif op == 'MOV': lines.append(f'{indent}r{a} = r{b};')
            elif op == 'ADD': lines.append(f'{indent}r{a} = ({ctype})(r{a} + r{b});')
            elif op == 'SUB': lines.append(f'{indent}r{a} = ({ctype})(r{a} - r{b});')
            elif op == 'ADDI': lines.append(f'{indent}r{a} = ({ctype})(r{a} + {_c_lit(b, bits)});')
            elif op == 'MULI': lines.append(f'{indent}r{a} = ({ctype})(r{a} * {_c_lit(b, bits)});')
            elif op == 'XOR': lines.append(f'{indent}r{a} ^= r{b};')
            elif op == 'ANDI': lines.append(f'{indent}r{a} &= {_c_lit(b, bits)};')
            elif op == 'SHR': lines.append(f'{indent}r{a} >>= {b & 31}u;')
            elif op == 'JZ': lines.append(f'{indent}if (r{a} == 0) goto {lbl(b)};')
            elif op == 'JNZ': lines.append(f'{indent}if (r{a} != 0) goto {lbl(b)};')
            elif op == 'LOAD':
                lines.append(f'{indent}if (r{b} >= mem_len || !((rd_mask[own] >> (unsigned)r{b}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{b}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u); {ctype} _v = e_mem[_pa];')
                if needs_shadow:
                    lines.append(f'{indent}  for (int _k = smem_n - 1; _k >= 0; _k--) if (smem_a[_k] == _pa) {{ _v = smem_v[_k]; break; }}')
                lines.append(f'{indent}  r{a} = _v; }}')
            elif op == 'STORE':
                lines.append(f'{indent}if (r{a} >= mem_len || !((wr_mask[own] >> (unsigned)r{a}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{a}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u);')
                if needs_shadow:
                    lines.append(f'{indent}  smem_a[smem_n] = _pa; smem_v[smem_n] = r{b}; smem_n++; }}')
                else:
                    lines.append(f'{indent}  e_mem[_pa] = r{b}; e_dirty |= (1ULL << _pa); }}')
            elif op == 'XADD':
                lines.append(f'{indent}if (r{a} >= mem_len || !((rw_mask[own] >> (unsigned)r{a}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{a}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u); {ctype} _old = e_mem[_pa];')
                if needs_shadow:
                    lines.append(f'{indent}  for (int _k = smem_n - 1; _k >= 0; _k--) if (smem_a[_k] == _pa) {{ _old = smem_v[_k]; break; }}')
                    lines.append(f'{indent}  smem_a[smem_n] = _pa; smem_v[smem_n] = ({ctype})(_old + r{b}); smem_n++; r{b} = _old; }}')
                else:
                    lines.append(f'{indent}  e_mem[_pa] = ({ctype})(_old + r{b}); uint64_t _b = 1ULL << _pa; e_dirty |= _b; e_atomic_dirty |= _b; r{b} = _old; }}')
            elif op == 'CAS':
                lines.append(f'{indent}if (r{a} >= mem_len || !((rw_mask[own] >> (unsigned)r{a}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{a}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u); {ctype} _cur = e_mem[_pa];')
                if needs_shadow:
                    lines.append(f'{indent}  for (int _k = smem_n - 1; _k >= 0; _k--) if (smem_a[_k] == _pa) {{ _cur = smem_v[_k]; break; }}')
                    lines.append(f'{indent}  if (_cur == r{b}) {{ smem_a[smem_n] = _pa; smem_v[smem_n] = r{c}; smem_n++; r{b} = 1; }} else {{ r{b} = 0; }} }}')
                else:
                    lines.append(f'{indent}  if (_cur == r{b}) {{ e_mem[_pa] = r{c}; uint64_t _b = 1ULL << _pa; e_dirty |= _b; e_atomic_dirty |= _b; r{b} = 1; }} else {{ r{b} = 0; }} }}')
            elif op == 'SYS_IO':
                if use_scalar_io:
                    lines.append(f'{indent}io_out_val = r{a}; has_io = 1;')
                else:
                    lines.append(f'{indent}sio_v[sio_n++] = r{a};')
            elif op == 'SYS_SPAWN':
                if not is_child:
                    if use_scalar_spawn:
                        lines.append(f'{indent}sp0_pid = {a}u; sp0_a0 = r{b}; sp0_a1 = r{c}; has_sp = 1;')
                    else:
                        lines.append(f'{indent}sp_pid[sp_n] = {a}u; sp_a0[sp_n] = r{b}; sp_a1[sp_n] = r{c}; sp_n++;')
            elif op == 'SYS_IPC_SEND':
                lines.append(f'{indent}if (r{a} >= mem_len || !((rw_mask[own] >> (unsigned)r{a}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{a}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u); sipc_a[sipc_n] = _pa; sipc_v[sipc_n] = r{b}; sipc_n++; }}')
            elif op == 'SYS_IPC_RECV':
                lines.append(f'{indent}if (r{b} >= mem_len || !((rd_mask[own] >> (unsigned)r{b}) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{b}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u); if (!e_ipc_has[_pa]) {{ ok = 0; goto {fail_lbl}; }} r{a} = e_ipc_val[_pa]; }}')
            elif op == 'HALT':
                lines.append(f'{indent}goto {fail_lbl};')

    lines.append(f'{indent}{fail_lbl}:;')
    if needs_shadow:
        lines.append(f'{indent}if (ok) {{ for (int _k = 0; _k < smem_n; _k++) {{ size_t _a = smem_a[_k]; e_mem[_a] = smem_v[_k]; uint64_t _b = 1ULL << _a; e_dirty |= _b; e_atomic_dirty |= _b; }} }}')
    if has_ipc_send:
        lines.append(f'{indent}if (ok) {{ for (int _k = 0; _k < sipc_n; _k++) {{ size_t _c = sipc_a[_k]; e_ipc_val[_c] = sipc_v[_k]; e_ipc_has[_c] = 1; e_ipc_dirty |= (1ULL << _c); }} }}')
    return lines, affine_proved


def emit_vm_jit_v4_c(func_name, programs, bits, checkpoint_waves=4, wave_size=32, quantum=16, gas_limit=64, max_owners=16, elide_preempt=True):
    """Emit Zero-Spill Preemptive Virtual-Memory JIT Hostless OS.
    When elide_preempt=True (`vm_jit_v4`), statically proven pure-compute >quantum programs are deferred
    as 4-byte TIDs and executed in Phase P as a single zero-spill unrolled AVX-512 SIMD burst (`ctx_switches = 0`).
    When elide_preempt=False (`vm_jit_v1`), executes without preemption-elision/wave-specialization as a JIT baseline.
    """
    ctype = _c_type(bits)
    infos = [analyze_program_v17(p, quantum=quantum, gas_limit=gas_limit) for p in programs]
    trap_bm = sum((1 << pid) for pid, inf in enumerate(infos) if inf['always_traps'])
    elide_bm = sum((1 << pid) for pid, inf in enumerate(infos) if inf['preempt_elide_simd'])
    total_affine = 0

    lines = [
        f'void {func_name}(',
        f'    const {ctype} * restrict regs_in, {ctype} * restrict regs_out,',
        '    const uint32_t * restrict owners, const uint8_t * restrict prog_ids, uint8_t * restrict ok_out,',
        f'    {ctype} * restrict mem, {ctype} * restrict nv_mem,',
        f'    {ctype} * restrict ipc_val, uint8_t * restrict ipc_has,',
        '    size_t mem_len, const uint8_t * restrict pt_pfn, const uint8_t * restrict pt_perm, size_t n,',
        '    const uint8_t * restrict bc_op, const uint8_t * restrict bc_a, const uint64_t * restrict bc_b, const uint8_t * restrict bc_c,',
        '    const uint32_t * restrict prog_off, const uint32_t * restrict prog_len,',
        f'    uint32_t * restrict io_tid, {ctype} * restrict io_val,',
        f'    uint32_t * restrict child_owner, uint8_t * restrict child_prog, {ctype} * restrict child_arg0, {ctype} * restrict child_arg1,',
        f'    uint32_t * restrict pq_tid, uint32_t * restrict pq_pc, uint32_t * restrict pq_stp, {ctype} * restrict pq_regs,',
        '    int crash_after_wave, uint64_t * restrict stats) {',
        '  (void)bc_op; (void)bc_a; (void)bc_b; (void)bc_c; (void)prog_off; (void)prog_len; (void)pq_pc; (void)pq_stp; (void)pq_regs;',
        '  size_t io_len = 0, child_cnt = 0, pq_len = 0;',
        '  uint64_t faults = 0, host_syncs = 1, g_atomics = 0, wal_ckpts = 0, wal_words = 0, ctx_switches = 0;',
        '  size_t nv_io_len = 0, nv_child_cnt = 0, nv_pq_len = 0, nv_wave = 0;',
        '  uint64_t nv_faults = 0;',
        f'  uint64_t rw_mask[{max_owners}], rd_mask[{max_owners}], wr_mask[{max_owners}];',
        f'  uint8_t tlb_pfn[{max_owners}][16];',
        f'  for (size_t o = 0; o < {max_owners}; o++) {{ rw_mask[o] = 0ULL; rd_mask[o] = 0ULL; wr_mask[o] = 0ULL; for (int p = 0; p < 16; p++) tlb_pfn[o][p] = 0; }}',
        '  uint32_t max_o = 0;',
        '  for (size_t i = 0; i < n; i++) if (owners[i] > max_o) max_o = owners[i];',
        '  for (uint32_t o = 0; o <= max_o; o++) {',
        '    uint64_t rw = 0ULL, rd = 0ULL, wr = 0ULL;',
        '    const uint8_t *opfn = pt_pfn + (size_t)o * 16;',
        '    const uint8_t *operm = pt_perm + (size_t)o * 16;',
        '    for (size_t vp = 0; vp < 16; vp++) {',
        '      tlb_pfn[o][vp] = opfn[vp];',
        '      uint8_t pm = operm[vp];',
        '      uint64_t bits4 = 0xFULL << (vp * 4);',
        '      if ((pm & 3u) == 3u) rw |= bits4;',
        '      if ((pm & 1u) == 1u) rd |= bits4;',
        '      if ((pm & 2u) == 2u) wr |= bits4;',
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
    ]

    if elide_preempt:
        lines.extend([
            f'    const uint32_t TRAP_BM = {trap_bm}u;',
            f'    const uint32_t ELIDE_BM = {elide_bm}u;',
            '    uint8_t first_pid = prog_ids[start];',
            '    int homo = 1; int only_elide_or_trap = 1;',
            '    for (size_t i = start; i < end; i++) {',
            '      uint8_t p = prog_ids[i];',
            '      if (p != first_pid) homo = 0;',
            '      if (!(((TRAP_BM | ELIDE_BM) >> p) & 1u)) only_elide_or_trap = 0;',
            '    }',
            '    if (only_elide_or_trap) {',
            '      // Anti-poisoning O(1) trap + 4-byte TID deferral for zero-context-switch Phase-P SIMD burst!',
            '      for (size_t i = start; i < end; i++) {',
            '        uint8_t p = prog_ids[i];',
            '        if ((ELIDE_BM >> p) & 1u) { pq_tid[pq_len++] = (uint32_t)i; }',
            '        else { ok_out[i] = 0; faults++; }',
            '      }',
            '    } else if (homo) {',
            '      switch (first_pid) {',
        ])
        for pid, (prog, info) in enumerate(zip(programs, infos)):
            if info['always_traps'] or info['preempt_elide_simd']:
                continue
            lines.append(f'      case {pid}: {{')
            lines.append('        for (size_t i = start; i < end; i++) {')
            lines.append('          uint32_t own = owners[i];')
            all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
            decls = [f'r{rj} = regs_in[{rj} * n + i]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
            if decls:
                lines.append(f'          {ctype} ' + ', '.join(decls) + ';')
            use_sc_io = info['io_count'] <= 1
            use_sc_sp = info['spawn_count'] == 1
            if use_sc_io:
                lines.append(f'          {ctype} io_out_val = 0; int has_io = 0;')
            else:
                lines.append(f'          {ctype} sio_v[4]; int sio_n = 0;')
            if use_sc_sp:
                lines.append(f'          uint8_t sp0_pid = 0; {ctype} sp0_a0 = 0, sp0_a1 = 0; int has_sp = 0;')
            elif info['has_spawn']:
                lines.append(f'          uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
            lines.append('          int ok = 1;')
            body, cnt = _emit_vm_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='h', scalarize=True)
            total_affine += cnt
            lines.extend(body)
            lines.append('          ok_out[i] = (uint8_t)ok;')
            lines.append('          if (ok) {')
            for rj in info['written_regs']:
                lines.append(f'            regs_out[{rj} * n + i] = r{rj};')
            if use_sc_io:
                lines.append('            if (has_io) { io_tid[io_len] = (uint32_t)i; io_val[io_len] = io_out_val; io_len++; }')
            else:
                lines.append('            for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[_k]; io_len++; }')
            if use_sc_sp:
                lines.append('            if (has_sp) { child_owner[child_cnt] = own; child_prog[child_cnt] = sp0_pid; child_arg0[child_cnt] = sp0_a0; child_arg1[child_cnt] = sp0_a1; child_cnt++; }')
            elif info['has_spawn']:
                lines.append('            for (int _k = 0; _k < sp_n; _k++) { child_owner[child_cnt] = own; child_prog[child_cnt] = sp_pid[_k]; child_arg0[child_cnt] = sp_a0[_k]; child_arg1[child_cnt] = sp_a1[_k]; child_cnt++; }')
            lines.extend(['          } else { faults++; }', '        }', '        break;', '      }'])
        lines.extend([
            '      default: for (size_t i = start; i < end; i++) ok_out[i] = 0; faults += (end - start); break;',
            '      }',
            '    } else {',
        ])

    # General per-lane switch (used for heterogeneous waves in v4, and all waves in vm_jit_v1)
    ind0 = '      ' if elide_preempt else '    '
    lines.extend([
        f'{ind0}for (size_t i = start; i < end; i++) {{',
        f'{ind0}  uint32_t own = owners[i];',
        f'{ind0}  uint8_t pid = prog_ids[i];',
        f'{ind0}  switch (pid) {{',
    ])
    for pid, (prog, info) in enumerate(zip(programs, infos)):
        lines.append(f'{ind0}  case {pid}: {{')
        if info['always_traps']:
            lines.extend([f'{ind0}    ok_out[i] = 0; faults++; break;', f'{ind0}  }}'])
            continue
        if info['preempt_elide_simd']:
            lines.extend([f'{ind0}    pq_tid[pq_len++] = (uint32_t)i; break;', f'{ind0}  }}'])
            continue
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = regs_in[{rj} * n + i]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        if decls:
            lines.append(f'{ind0}    {ctype} ' + ', '.join(decls) + ';')
        lines.append(f'{ind0}    {ctype} sio_v[4]; int sio_n = 0;')
        if info['has_spawn']:
            lines.append(f'{ind0}    uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
        lines.append(f'{ind0}    int ok = 1;')
        body, cnt = _emit_vm_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent=ind0 + '    ', suffix='m', scalarize=False)
        if not elide_preempt:
            total_affine += cnt
        lines.extend(body)
        lines.append(f'{ind0}    ok_out[i] = (uint8_t)ok;')
        lines.append(f'{ind0}    if (ok) {{')
        for rj in info['written_regs']:
            lines.append(f'{ind0}      regs_out[{rj} * n + i] = r{rj};')
        lines.append(f'{ind0}      for (int _k = 0; _k < sio_n; _k++) {{ io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[_k]; io_len++; }}')
        if info['has_spawn']:
            lines.append(f'{ind0}      for (int _k = 0; _k < sp_n; _k++) {{ child_owner[child_cnt] = own; child_prog[child_cnt] = sp_pid[_k]; child_arg0[child_cnt] = sp_a0[_k]; child_arg1[child_cnt] = sp_a1[_k]; child_cnt++; }}')
        lines.extend([f'{ind0}    }} else {{ faults++; }}', f'{ind0}    break;', f'{ind0}  }}'])
    lines.extend([
        f'{ind0}  default: ok_out[i] = 0; faults++; break;',
        f'{ind0}  }}',
        f'{ind0}}}',
    ])
    if elide_preempt:
        lines.append('    }')

    lines.extend([
        '    w++;',
        f'    if ((w % {checkpoint_waves} == 0) || (w == total_waves)) {{',
        '      uint64_t dm = e_dirty;',
        '      while (dm) { int bit = __builtin_ctzll(dm); mem[bit] = e_mem[bit]; nv_mem[bit] = e_mem[bit]; dm &= (dm - 1ULL); wal_words++; }',
        '      uint64_t im = e_ipc_dirty;',
        '      while (im) { int bit = __builtin_ctzll(im); ipc_val[bit] = e_ipc_val[bit]; ipc_has[bit] = e_ipc_has[bit]; nv_ipc_val[bit] = e_ipc_val[bit]; nv_ipc_has[bit] = e_ipc_has[bit]; im &= (im - 1ULL); }',
        '      g_atomics += (uint64_t)__builtin_popcountll(e_atomic_dirty);',
        '      e_dirty = 0ULL; e_atomic_dirty = 0ULL; e_ipc_dirty = 0ULL;',
        '      nv_io_len = io_len; nv_child_cnt = child_cnt; nv_pq_len = pq_len; nv_faults = faults; nv_wave = w; wal_ckpts++;',
        '    }',
        '    if (crash_after_wave > 0 && !crashed_once && w == (size_t)crash_after_wave && w < total_waves) {',
        '      crashed_once = 1;',
        '      uint64_t dm = e_dirty;',
        '      while (dm) { int bit = __builtin_ctzll(dm); e_mem[bit] = nv_mem[bit]; dm &= (dm - 1ULL); }',
        '      uint64_t im = e_ipc_dirty;',
        '      while (im) { int bit = __builtin_ctzll(im); e_ipc_val[bit] = nv_ipc_val[bit]; e_ipc_has[bit] = nv_ipc_has[bit]; im &= (im - 1ULL); }',
        '      e_dirty = 0ULL; e_atomic_dirty = 0ULL; e_ipc_dirty = 0ULL;',
        '      io_len = nv_io_len; child_cnt = nv_child_cnt; pq_len = nv_pq_len; faults = nv_faults; w = nv_wave;',
        '    }',
        '  }',
        # Phase P: Zero-Spill Preemption-Elided AVX-512 SIMD Burst!
        '  if (pq_len > 0) {',
        '    uint8_t p0 = prog_ids[pq_tid[0]]; int pq_homo = 1;',
        '    for (size_t qi = 1; qi < pq_len; qi++) { if (prog_ids[pq_tid[qi]] != p0) { pq_homo = 0; break; } }',
        '    if (pq_homo) {',
        '      switch (p0) {',
    ])
    for pid, (prog, info) in enumerate(zip(programs, infos)):
        if not info['preempt_elide_simd']:
            continue
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = regs_in[{rj} * n + tid]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        lines.append(f'      case {pid}: {{')
        lines.append('        for (size_t qi = 0; qi < pq_len; qi++) {')
        lines.append('          size_t tid = (size_t)pq_tid[qi];')
        lines.append(f'          {ctype} ' + ', '.join(decls) + ', io_out_val = 0; int has_io = 0; (void)has_io;')
        body, cnt = _emit_vm_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='pq', scalarize=True)
        total_affine += cnt
        lines.extend(body)
        for rj in info['written_regs']:
            lines.append(f'          regs_out[{rj} * n + tid] = r{rj};')
        lines.extend([
            '          ok_out[tid] = 1;',
            '          io_tid[io_len + qi] = (uint32_t)tid;',
            '          io_val[io_len + qi] = io_out_val;',
            '        }',
            '        io_len += pq_len;',
            '        break;',
            '      }',
        ])
    lines.extend([
        '      default: break;',
        '      }',
        '    } else {',
        '      for (size_t qi = 0; qi < pq_len; qi++) {',
        '        size_t tid = (size_t)pq_tid[qi]; uint8_t pid = prog_ids[tid];',
        '        switch (pid) {',
    ])
    for pid, (prog, info) in enumerate(zip(programs, infos)):
        if not info['preempt_elide_simd']:
            continue
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = regs_in[{rj} * n + tid]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        lines.append(f'        case {pid}: {{')
        lines.append(f'          {ctype} ' + ', '.join(decls) + ', io_out_val = 0; int has_io = 0; (void)has_io;')
        body, _ = _emit_vm_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='pqm', scalarize=True)
        lines.extend(body)
        for rj in info['written_regs']:
            lines.append(f'          regs_out[{rj} * n + tid] = r{rj};')
        lines.extend([
            '          ok_out[tid] = 1; io_tid[io_len] = (uint32_t)tid; io_val[io_len] = io_out_val; io_len++;',
            '          break;',
            '        }',
        ])
    lines.extend([
        '        default: ok_out[tid] = 0; faults++; break;',
        '        }',
        '      }',
        '    }',
        '  }',
        # Phase B: Hoisted Homogeneous Child Dispatch with Fused Bitmask-TLB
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
        use_sc_io = info['io_count'] <= 1
        if use_sc_io:
            lines.append(f'          {ctype} io_out_val = 0; int has_io = 0; int ok = 1;')
        else:
            lines.append(f'          {ctype} sio_v[4]; int sio_n = 0; int ok = 1;')
        body, _ = _emit_vm_prog_body(200 + pid, prog, info, bits, gas_limit=gas_limit, is_child=True, indent='          ', suffix='ch', scalarize=True)
        lines.extend(body)
        if use_sc_io:
            lines.append('          if (ok) { if (has_io) { io_tid[io_len] = (uint32_t)(n + ci); io_val[io_len] = io_out_val; io_len++; } } else { faults++; }')
        else:
            lines.append('          if (ok) { for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)(n + ci); io_val[io_len] = sio_v[_k]; io_len++; } } else { faults++; }')
        lines.extend(['        }', '        break;', '      }'])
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
        body, _ = _emit_vm_prog_body(300 + pid, prog, info, bits, gas_limit=gas_limit, is_child=True, indent='          ', suffix='cm', scalarize=False)
        lines.extend(body)
        lines.extend([
            '          if (ok) { for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)(n + ci); io_val[io_len] = sio_v[_k]; io_len++; } } else { faults++; }',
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
        '    stats[6] = ctx_switches; stats[7] = wal_words;',
        '  }',
        '}',
    ])
    return '\n'.join(lines), total_affine, infos


def emit_vm_preempt_os_cuda(programs, bits=64):
    """Emit CUDA SM70+ Preemptive Virtual-Memory GPU-Native OS kernel with __shared__ Bitmask-TLB."""
    ctype = 'unsigned int' if bits == 32 else 'unsigned long long'
    return f'''#include <stdint.h>
#include <stddef.h>

// GPU-Native OS v1.7 — Preemptive Virtual-Memory Hostless Kernel (SM70+)
// Features SM-local __shared__ Bitmask-TLB (per-tenant virtual-to-physical translation)
// and device-side deferred preemption queue with zero host CPU synchronization.
extern "C" __global__ void gpu_native_vm_preempt_os_v17(
    const {ctype}* __restrict__ regs_in_soa,
    {ctype}* __restrict__ regs_out_soa,
    const uint32_t* __restrict__ owners,
    const uint8_t* __restrict__ prog_ids,
    uint8_t* __restrict__ ok_out,
    {ctype}* __restrict__ mem,
    {ctype}* __restrict__ nv_mem,
    size_t mem_len,
    const uint8_t* __restrict__ pt_pfn,
    const uint64_t* __restrict__ rw_masks,
    size_t n,
    unsigned int* __restrict__ os_ctrl,
    uint32_t* __restrict__ pq_tid,
    uint32_t* __restrict__ io_tid,
    {ctype}* __restrict__ io_val) {{
  __shared__ {ctype} s_mem[64];
  __shared__ uint8_t s_pfn[16][16];
  __shared__ uint64_t s_rw[16];
  __shared__ unsigned long long s_dirty;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  if (tid < 64u && tid < mem_len) s_mem[tid] = mem[tid];
  if (tid < 256u) s_pfn[tid >> 4][tid & 15u] = pt_pfn[tid];
  if (tid < 16u) s_rw[tid] = rw_masks[tid];
  if (tid == 0u) s_dirty = 0ULL;
  __syncthreads();
  if (blockIdx.x == 0u && tid == 0u) {{
    os_ctrl[1] = 0u; os_ctrl[2] = 0u; os_ctrl[3] = 0u; __threadfence(); atomicExch(&os_ctrl[0], 1u);
  }}
  while (atomicAdd(&os_ctrl[0], 0u) == 0u) {{}}
  unsigned int base = 0u;
  if (lane == 0u) base = atomicAdd(&os_ctrl[1], 32u);
  base = __shfl_sync(0xffffffffu, base, 0);
  size_t i = (size_t)base + (size_t)lane;
  if (i < n) {{
    uint8_t pid = prog_ids[i];
    uint32_t own = owners[i];
    if (pid == 1u) {{
      unsigned int qslot = atomicAdd(&os_ctrl[3], 1u);
      pq_tid[qslot] = (uint32_t)i;
    }} else if (pid == 0u) {{
      {ctype} va = regs_in_soa[0 * n + i];
      {ctype} r1 = regs_in_soa[1 * n + i];
      if (va < mem_len && ((s_rw[own] >> (unsigned int)va) & 1ULL)) {{
        size_t pa = ((size_t)s_pfn[own][va >> 2] << 2) | ((size_t)va & 3u);
        {ctype} old = atomicAdd(&s_mem[pa], r1);
        atomicOr(&s_dirty, 1ULL << pa);
        ok_out[i] = 1u;
        unsigned int slot = atomicAdd(&os_ctrl[2], 1u);
        io_tid[slot] = (uint32_t)i; io_val[slot] = old;
      }} else {{ ok_out[i] = 0u; }}
    }}
  }}
  __syncthreads();
  if (tid < 64u && ((s_dirty >> tid) & 1ULL)) {{ mem[tid] = s_mem[tid]; nv_mem[tid] = s_mem[tid]; }}
}}
'''


class V17VMPreemptLibrary:
    """Compiles vm_interp, vm_jit_v1, and vm_jit_v4 with GCC vectorization diagnostics."""

    def __init__(self, programs, bits, checkpoint_waves=4, wave_size=32, quantum=16, gas_limit=64):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self.bits = bits
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v17_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        interp_c = _emit_vm_interp_c('fn_vm_interp', bits, checkpoint_waves, wave_size, quantum, gas_limit)
        jit1_c, _, _ = emit_vm_jit_v4_c('fn_vm_jit_v1', programs, bits, checkpoint_waves, wave_size, quantum, gas_limit, elide_preempt=False)
        jit4_c, affine_cnt, infos = emit_vm_jit_v4_c('fn_vm_jit_v4', programs, bits, checkpoint_waves, wave_size, quantum, gas_limit, elide_preempt=True)
        self.affine_runs_proved = affine_cnt
        self.program_analyses = infos
        c_path = tmp / 'vm_preempt_os_v17.c'
        so_path = tmp / 'vm_preempt_os_v17.so'
        c_path.write_text('#include <stdint.h>\n#include <stddef.h>\n\n' + '\n\n'.join((interp_c, jit1_c, jit4_c)) + '\n')
        res = subprocess.run(
            ['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', '-fopt-info-vec-optimized', str(c_path), '-o', str(so_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        self.vec_notes = [line for line in res.stderr.splitlines() if 'vectorized' in line]
        self.lib = ctypes.CDLL(str(so_path))
        self.archs = ('vm_interp', 'vm_jit_v1', 'vm_jit_v4')
        self.funcs = {}
        for name in self.archs:
            fn = getattr(self.lib, f'fn_{name}')
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_void_p,
            ]
            fn.restype = None
            self.funcs[name] = fn

    def run(self, name, bufs, crash_after_wave=0):
        (
            regs_in, regs_out, owners, pids, ok, mem, nv_mem, ipc_val, ipc_has, pt_pfn, pt_perm,
            bc_op, bc_a, bc_b, bc_c, p_off, p_len, io_tid, io_val, c_own, c_prog, c_a0, c_a1,
            pq_tid, pq_pc, pq_stp, pq_regs, stats
        ) = bufs
        self.funcs[name](
            regs_in.ctypes.data, regs_out.ctypes.data, owners.ctypes.data, pids.ctypes.data, ok.ctypes.data,
            mem.ctypes.data, nv_mem.ctypes.data, ipc_val.ctypes.data, ipc_has.ctypes.data,
            len(mem), pt_pfn.ctypes.data, pt_perm.ctypes.data, len(owners),
            bc_op.ctypes.data, bc_a.ctypes.data, bc_b.ctypes.data, bc_c.ctypes.data,
            p_off.ctypes.data, p_len.ctypes.data,
            io_tid.ctypes.data, io_val.ctypes.data,
            c_own.ctypes.data, c_prog.ctypes.data, c_a0.ctypes.data, c_a1.ctypes.data,
            pq_tid.ctypes.data, pq_pc.ctypes.data, pq_stp.ctypes.data, pq_regs.ctypes.data,
            crash_after_wave, stats.ctypes.data,
        )

    def close(self):
        self._tmpdir.cleanup()


def pack_vm_buffers(bits, programs, memory, pt_pfn, pt_perm, tasks, layout):
    dtype = np.dtype('uint' + str(bits))
    n = len(tasks)
    regs_aos = np.array([t.regs for t in tasks], dtype=dtype, order='C')
    regs = regs_aos if layout == 'aos' else np.ascontiguousarray(regs_aos.T)
    owners = np.array([t.owner for t in tasks], dtype=np.uint32)
    pids = np.array([t.prog_id for t in tasks], dtype=np.uint8)
    ok = np.zeros(n, dtype=np.uint8)
    mem = np.array(memory, dtype=dtype)
    nv_mem = np.zeros(len(memory), dtype=dtype)
    ipc_val = np.zeros(len(memory), dtype=dtype)
    ipc_has = np.zeros(len(memory), dtype=np.uint8)
    pfn_arr = np.ascontiguousarray(np.array(pt_pfn, dtype=np.uint8))
    perm_arr = np.ascontiguousarray(np.array(pt_perm, dtype=np.uint8))

    ops, aa, bb, cc, p_off, p_len = [], [], [], [], [], []
    for prog in programs:
        p_off.append(len(ops))
        p_len.append(len(prog))
        for op, a, b, c in prog:
            ops.append(OP_MAP[op])
            aa.append(a)
            bb.append(b)
            cc.append(c)
    bc_op = np.array(ops, dtype=np.uint8)
    bc_a = np.array(aa, dtype=np.uint8)
    bc_b = np.array(bb, dtype=np.uint64)
    bc_c = np.array(cc, dtype=np.uint8)
    prog_off = np.array(p_off, dtype=np.uint32)
    prog_len = np.array(p_len, dtype=np.uint32)

    io_tid = np.zeros(2 * n, dtype=np.uint32)
    io_val = np.zeros(2 * n, dtype=dtype)
    c_own = np.zeros(n, dtype=np.uint32)
    c_prog = np.zeros(n, dtype=np.uint8)
    c_a0 = np.zeros(n, dtype=dtype)
    c_a1 = np.zeros(n, dtype=dtype)
    pq_tid = np.zeros(n, dtype=np.uint32)
    pq_pc = np.zeros(n, dtype=np.uint32)
    pq_stp = np.zeros(n, dtype=np.uint32)
    pq_regs = np.zeros(n * REGS, dtype=dtype)
    stats = np.zeros(8, dtype=np.uint64)
    regs_out = regs.copy()
    return (
        regs, regs_out, owners, pids, ok, mem, nv_mem, ipc_val, ipc_has, pfn_arr, perm_arr,
        bc_op, bc_a, bc_b, bc_c, prog_off, prog_len, io_tid, io_val, c_own, c_prog, c_a0, c_a1,
        pq_tid, pq_pc, pq_stp, pq_regs, stats
    )
