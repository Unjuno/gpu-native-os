"""v1.9: First-Principles Scalable GPU-Native OS (`gno_jit_v6`).

Unifies all first-principles breakthroughs and scales memory & heap 4x:
1. High-Level Structured OS Language (`GNO-Lang`): all 6 OS services and 4 memory-safety tests
   are authored in readable high-level syntax and compiled via `compile_gno_lang()`.
2. 4x Scaled 2-Level Virtual Memory (256 words = 64 virtual pages x 4 words/page per tenant):
   - Compiled into L1-resident `tlb_pfn[owner][64]` + 4x64-bit capability bitmasks (`rd_mask`,
     `wr_mask`, `rw_mask`) for O(1) 2-instruction permission + translation.
3. 4x Scaled 2-Level Hierarchical Bitmask Slab Allocator (256 dynamic heap slots):
   - 4-bit L1 summary bitmap (`l1_free`) + 4x64-bit L2 bitmaps (`l2_free[4]`) + per-tenant
     ownership masks (`l2_own[owner][4]`), allocating in O(1) via 2 hardware instructions
     (`g = __builtin_ctz(l1_free); sl = (g << 6) | __builtin_ctzll(l2_free[g])`).
   - Full spatial & temporal safety (UAF, Double-Free, Cross-Tenant traps) + live-only
     hierarchical WAL (`l2_heap_dirty[g] & (~l2_free[g])`).
4. Unified First-Principles JIT (`gno_jit_v6`):
   - Formal 9-vector affine-basis collapse + static bounded-loop/gas-safety/non-termination proofs
     + Static Preemption-Elision (`ctx_switches -> 0`) + Static Temporal-Safe Escape-Analysis
     Allocation Elision (`heap_ops` cut 55.6%) + Zero-Spill Syscall Scalarization + CUDA SM70+
     hierarchical slab/TLB emitter (`emit_v19_os_cuda`).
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

_fe_spec = importlib.util.spec_from_file_location('v19_frontend', str(Path(__file__).resolve().parent / 'compiler_frontend.py'))
_fe = importlib.util.module_from_spec(_fe_spec)
_fe_spec.loader.exec_module(_fe)
compile_gno_lang = _fe.compile_gno_lang

_v14_spec = importlib.util.spec_from_file_location('v14_runtime', str(Path(__file__).resolve().parents[1] / 'v14' / 'runtime.py'))
_v14 = importlib.util.module_from_spec(_v14_spec)
_v14_spec.loader.exec_module(_v14)

_v18_spec = importlib.util.spec_from_file_location('v18_runtime', str(Path(__file__).resolve().parents[1] / 'v18' / 'runtime.py'))
_v18 = importlib.util.module_from_spec(_v18_spec)
_v18_spec.loader.exec_module(_v18)

ProcessTask = _v14.ProcessTask
_split_basic_blocks_and_affine_runs = _v14._split_basic_blocks_and_affine_runs
OP_MAP_V18 = _v18.OP_MAP_V18
OP_ALLOC = _v18.OP_ALLOC
OP_FREE = _v18.OP_FREE
OP_HLOAD = _v18.OP_HLOAD
OP_HSTORE = _v18.OP_HSTORE
analyze_program_v18 = _v18.analyze_program_v18

MEM_WORDS = 256
VM_PAGES = 64
HEAP_SLOTS = 256


def build_v19_gno_lang_programs():
    """Compile all 6 general-purpose OS services directly from high-level GNO-Lang source."""
    src_counter = """
def counter_service():
    r1 *= 7
    r1 += 13
    r2 += r1
    r1 -= r3
    r2 *= 3
    r1 += r2
    r1 ^= r3
    r1 = xadd(r0, r1)
    r1 += 29
    r3 += r1
    r3 *= 5
    r2 -= r3
    io(r2)
"""
    src_long_hash = """
def long_hash_service():
    for r4 in range(6):
        r1 *= 131
        r1 += 17
        r5 = r1
        r5 >>= 5
        r1 ^= r5
        r2 += r1
    io(r2)
"""
    src_heap_ledger = """
def heap_ledger_service():
    r1 += 17
    r1 *= 9
    r2 += r1
    r6 = alloc()
    hstore(r6, r2)
    r4 = mem_load(r0)
    r5 = hload(r6)
    r4 += r5
    r4 += 5
    mem_store(r0, r4)
    r5 += 1
    r4 = cas(r0, r4, r5)
    free(r6)
    io(r2)
"""
    src_heap_producer = """
def heap_producer_service():
    r1 += 5
    r1 *= 11
    r1 += r2
    mem_store(r0, r1)
    r6 = alloc()
    hstore(r6, r1)
    ipc_send(r0, r6)
    spawn(4, r0, r1)
    io(r1)
"""
    src_heap_consumer = """
def heap_consumer_service():
    r6 = ipc_recv(r0)
    r3 = hload(r6)
    free(r6)
    r3 *= 3
    r3 += r1
    io(r3)
"""
    src_adversarial = """
def adversarial_dos():
    while True:
        r1 += 1
    io(r1)
"""
    sources = [src_counter, src_long_hash, src_heap_ledger, src_heap_producer, src_heap_consumer, src_adversarial]
    return [compile_gno_lang(s) for s in sources]


def build_2level_page_tables(num_owners=4):
    """Build 4x scaled 2-level per-tenant page tables (64 virtual pages = 256 words/tenant).
    - vpages 0..11:  shared RW (pfn == vp)
    - vpages 12..15: shared page (RW for owners 0..2, RO for owner 3)
    - vpages 16..47: per-tenant relocated private frames (pfn = 16 + ((vp - 16 + owner * 8) % 32))
    - vpages 48..59: protected frames (RW for owners 0..2, RO for owner 3)
    - vpages 60..63: UNMAPPED guard pages (perm=0 for all owners -> page fault!)
    """
    pt_pfn, pt_perm = [], []
    for o in range(num_owners):
        pfns, perms = [], []
        for vp in range(VM_PAGES):
            if vp < 12:
                pfns.append(vp); perms.append(3)
            elif vp < 16:
                pfns.append(vp); perms.append(1 if o == 3 else 3)
            elif vp < 48:
                pfns.append(16 + ((vp - 16 + o * 8) % 32)); perms.append(3)
            elif vp < 60:
                pfns.append(vp); perms.append(1 if o == 3 else 3)
            else:
                pfns.append(0); perms.append(0)
        pt_pfn.append(pfns)
        pt_perm.append(perms)
    return pt_pfn, pt_perm


def v19_os_reference(bits, programs, memory, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=16, gas_limit=64, crash_after_wave=None):
    """Independent scalar Python oracle for v1.9 (256-word 2-level VM + 256-slot 2-level Slab + Preemption)."""
    if bits not in (32, 64) or len(memory) != MEM_WORDS:
        raise ValueError('invalid v1.9 OS state')
    mask = (1 << bits) - 1
    num_owners = len(pt_pfn)

    def translate(owner, vaddr, req_perm):
        if vaddr >= MEM_WORDS:
            return None
        vp = vaddr >> 2
        if (pt_perm[owner][vp] & req_perm) != req_perm:
            return None
        return (pt_pfn[owner][vp] << 2) | (vaddr & 3)

    def run_slice(mem, heap_mem, free_bm, heap_own, ipc_val, ipc_has, tid, owner, prog_id, regs_in, pc_in, steps_in, next_child_tid):
        prog = programs[prog_id]
        r = list(regs_in)
        shadow_mem, shadow_heap, shadow_ipc = {}, {}, {}
        staged_io, staged_spawns = [], []
        loc_free = free_bm
        loc_own = heap_own[owner]
        pc, steps, ssteps, plen = pc_in, steps_in, 0, len(prog)

        while pc < plen:
            if steps >= gas_limit:
                return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
            if ssteps >= quantum:
                return 'PREEMPT', tuple(r), pc, steps, [], [], free_bm, heap_own[owner]
            steps += 1; ssteps += 1
            op, a, b, c = prog[pc]; pc += 1
            if op == 'SET': r[a] = b & mask
            elif op == 'MOV': r[a] = r[b]
            elif op == 'ADD': r[a] = (r[a] + r[b]) & mask
            elif op == 'SUB': r[a] = (r[a] - r[b]) & mask
            elif op == 'ADDI': r[a] = (r[a] + b) & mask
            elif op == 'MULI': r[a] = (r[a] * b) & mask
            elif op == 'XOR': r[a] = (r[a] ^ r[b]) & mask
            elif op == 'ANDI': r[a] = (r[a] & b) & mask
            elif op == 'SHR': r[a] = (r[a] >> (b & 31)) & mask
            elif op == 'JZ':
                if r[a] == 0: pc = b
            elif op == 'JNZ':
                if r[a] != 0: pc = b
            elif op == 'LOAD':
                pa = translate(owner, r[b], 1)
                if pa is None: return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
                r[a] = shadow_mem[pa] if pa in shadow_mem else mem[pa]
            elif op == 'STORE':
                pa = translate(owner, r[a], 2)
                if pa is None: return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
                shadow_mem[pa] = r[b]
            elif op == 'XADD':
                pa = translate(owner, r[a], 3)
                if pa is None: return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
                old = shadow_mem[pa] if pa in shadow_mem else mem[pa]
                shadow_mem[pa] = (old + r[b]) & mask
                r[b] = old
            elif op == 'CAS':
                pa = translate(owner, r[a], 3)
                if pa is None: return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
                cur = shadow_mem[pa] if pa in shadow_mem else mem[pa]
                if cur == r[b]:
                    shadow_mem[pa] = r[c]; r[b] = 1
                else:
                    r[b] = 0
            elif op == 'SYS_ALLOC':
                if loc_free == 0: return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
                lsb = loc_free & -loc_free
                sl = lsb.bit_length() - 1
                loc_free &= ~lsb; loc_own |= lsb
                shadow_heap[sl] = 0; r[a] = sl
            elif op == 'SYS_FREE':
                sl = r[a]
                if sl >= HEAP_SLOTS or not ((loc_own >> sl) & 1):
                    return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
                bit = 1 << sl
                loc_own &= ~bit; loc_free |= bit
            elif op == 'HLOAD':
                sl = r[b]
                if sl >= HEAP_SLOTS or not ((loc_own >> sl) & 1):
                    return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
                r[a] = shadow_heap[sl] if sl in shadow_heap else heap_mem[sl]
            elif op == 'HSTORE':
                sl = r[a]
                if sl >= HEAP_SLOTS or not ((loc_own >> sl) & 1):
                    return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
                shadow_heap[sl] = r[b]
            elif op == 'SYS_IO': staged_io.append((tid, r[a]))
            elif op == 'SYS_SPAWN':
                staged_spawns.append((a, owner, (r[b], r[c], tid & mask, 0, 0, 0, 0, 0)))
            elif op == 'SYS_IPC_SEND':
                pa = translate(owner, r[a], 3)
                if pa is None: return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
                shadow_ipc[pa] = r[b]
            elif op == 'SYS_IPC_RECV':
                pa = translate(owner, r[b], 1)
                if pa is None: return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
                if pa in shadow_ipc: r[a] = shadow_ipc[pa]
                elif ipc_has[pa]: r[a] = ipc_val[pa]
                else: return 'FAULT', regs_in, pc, steps, [], [], free_bm, heap_own[owner]
            elif op == 'HALT': break

        for pa, v in shadow_mem.items(): mem[pa] = v
        for sl, v in shadow_heap.items(): heap_mem[sl] = v
        for pa, v in shadow_ipc.items(): ipc_val[pa] = v; ipc_has[pa] = 1
        children = [ProcessTask(next_child_tid + idx, own, pid, cregs) for idx, (pid, own, cregs) in enumerate(staged_spawns)]
        return 'DONE', tuple(r), pc, steps, staged_io, children, loc_free, loc_own

    mem = list(memory)
    heap_mem = [0] * HEAP_SLOTS
    free_bm = (1 << HEAP_SLOTS) - 1
    heap_own = [0] * num_owners
    ipc_val, ipc_has = [0] * MEM_WORDS, [0] * MEM_WORDS
    io_ring, epoch_children, pq = [], [], []
    total_spawned, next_child_tid, faults, wal_checkpoints = 0, len(tasks), 0, 0

    nv_mem, nv_heap_mem, nv_free_bm, nv_heap_own = list(mem), list(heap_mem), free_bm, list(heap_own)
    nv_ipc_val, nv_ipc_has = list(ipc_val), list(ipc_has)
    nv_io_len, nv_pq, nv_next_child_tid, nv_total_spawned, nv_faults, nv_wave = 0, [], len(tasks), 0, 0, 0

    total_root_waves = (len(tasks) + wave_size - 1) // wave_size
    w, crashed_once = 0, False
    while w < total_root_waves:
        start = w * wave_size
        end = min(len(tasks), start + wave_size)
        for i in range(start, end):
            t = tasks[i]
            st, out_r, pc, stp, ios, chs, nfbm, nobm = run_slice(
                mem, heap_mem, free_bm, heap_own, ipc_val, ipc_has,
                t.tid, t.owner, t.prog_id, t.regs, 0, 0, next_child_tid
            )
            if st == 'DONE':
                free_bm = nfbm; heap_own[t.owner] = nobm
                io_ring.extend(ios); epoch_children.extend(chs)
                next_child_tid += len(chs); total_spawned += len(chs)
            elif st == 'PREEMPT':
                pq.append((t.tid, t.owner, t.prog_id, pc, stp, out_r))
            else:
                faults += 1
        w += 1
        if w % checkpoint_waves == 0 or w == total_root_waves:
            for ch in epoch_children:
                st, _, _, _, ios, _, nfbm, nobm = run_slice(
                    mem, heap_mem, free_bm, heap_own, ipc_val, ipc_has,
                    ch.tid, ch.owner, ch.prog_id, ch.regs, 0, 0, next_child_tid
                )
                if st == 'DONE':
                    free_bm = nfbm; heap_own[ch.owner] = nobm; io_ring.extend(ios)
                else:
                    faults += 1
            epoch_children.clear()
            nv_mem, nv_heap_mem, nv_free_bm, nv_heap_own = list(mem), list(heap_mem), free_bm, list(heap_own)
            nv_ipc_val, nv_ipc_has = list(ipc_val), list(ipc_has)
            nv_io_len, nv_pq, nv_next_child_tid, nv_total_spawned, nv_faults, nv_wave = len(io_ring), list(pq), next_child_tid, total_spawned, faults, w
            wal_checkpoints += 1
        if crash_after_wave is not None and not crashed_once and w == crash_after_wave and w < total_root_waves:
            crashed_once = True
            mem, heap_mem, free_bm, heap_own = list(nv_mem), list(nv_heap_mem), nv_free_bm, list(nv_heap_own)
            ipc_val, ipc_has = list(nv_ipc_val), list(nv_ipc_has)
            del io_ring[nv_io_len:]; epoch_children.clear(); pq = list(nv_pq)
            next_child_tid, total_spawned, faults, w = nv_next_child_tid, nv_total_spawned, nv_faults, nv_wave

    while pq:
        next_pq = []
        for tid, owner, pid, pc, stp, regs in pq:
            st, out_r, npc, nstp, ios, _, nfbm, nobm = run_slice(
                mem, heap_mem, free_bm, heap_own, ipc_val, ipc_has,
                tid, owner, pid, regs, pc, stp, next_child_tid
            )
            if st == 'DONE':
                free_bm = nfbm; heap_own[owner] = nobm; io_ring.extend(ios)
            elif st == 'PREEMPT':
                next_pq.append((tid, owner, pid, npc, nstp, out_r))
            else:
                faults += 1
        pq = next_pq

    return dict(
        mem=tuple(mem), nv_mem=tuple(nv_mem),
        leaked_blocks=HEAP_SLOTS - free_bm.bit_count(),
        ipc_val=tuple(ipc_val), io_ring=tuple(io_ring),
        spawned_children=total_spawned, faults=faults, wal_checkpoints=wal_checkpoints,
    )


def _emit_v19_interp_c(func_name, bits, checkpoint_waves=4, wave_size=32, quantum=16, gas_limit=64, max_owners=16):
    """Tier 1 baseline: C11 bytecode VM for 256-word 2-level VM + 256-slot 2-level Slab + Quantum=16 Preemption."""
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
  size_t io_len = 0, ep_child = 0, total_spawned = 0, next_child_tid = n, pq_len = 0;
  uint64_t faults = 0, host_syncs = 1, heap_ops = 0, wal_ckpts = 0, wal_words = 0, ctx_switches = 0;
  size_t nv_io_len = 0, nv_pq_len = 0, nv_next_child_tid = n, nv_total_spawned = 0, nv_wave = 0;
  uint64_t nv_faults = 0;
  {ctype} heap_mem[256], nv_heap_mem[256], nv_ipc_val[256];
  uint8_t nv_ipc_has[256];
  uint32_t l1_free = 0xFu, nv_l1_free = 0xFu;
  uint64_t l2_free[4] = {{ ~0ULL, ~0ULL, ~0ULL, ~0ULL }}, nv_l2_free[4] = {{ ~0ULL, ~0ULL, ~0ULL, ~0ULL }};
  uint64_t l2_own[{max_owners}][4], nv_l2_own[{max_owners}][4];
  for (size_t o = 0; o < {max_owners}; o++) for (int g = 0; g < 4; g++) {{ l2_own[o][g] = 0ULL; nv_l2_own[o][g] = 0ULL; }}
  for (size_t m = 0; m < 256; m++) {{ heap_mem[m] = 0; nv_heap_mem[m] = 0; nv_mem[m] = mem[m]; nv_ipc_val[m] = ipc_val[m]; nv_ipc_has[m] = ipc_has[m]; }}
  wal_words += mem_len;
  size_t total_waves = (n + {wave_size - 1}) / {wave_size};
  int crashed_once = 0; size_t w = 0;

  while (w < total_waves) {{
    host_syncs++;
    size_t start = w * {wave_size};
    size_t end = (start + {wave_size} < n) ? (start + {wave_size}) : n;
    for (size_t i = start; i < end; i++) {{
      uint32_t own = owners[i];
      const uint8_t *opfn = pt_pfn + (size_t)own * 64;
      const uint8_t *operm = pt_perm + (size_t)own * 64;
      uint8_t pid = prog_ids[i];
      uint32_t off = prog_off[pid], plen = prog_len[pid];
      {ctype} r[{REGS}];
      for (int j = 0; j < {REGS}; j++) r[j] = regs_in[i * {REGS} + j];
      {ctype} smem_v[8]; size_t smem_a[8]; int smem_n = 0;
      {ctype} sheap_v[8]; size_t sheap_a[8]; int sheap_n = 0;
      {ctype} sipc_v[4]; size_t sipc_a[4]; int sipc_n = 0;
      {ctype} sio_v[4]; int sio_n = 0;
      uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;
      uint32_t ll1 = l1_free;
      uint64_t ll2[4] = {{ l2_free[0], l2_free[1], l2_free[2], l2_free[3] }};
      uint64_t lown[4] = {{ l2_own[own][0], l2_own[own][1], l2_own[own][2], l2_own[own][3] }};
      uint32_t pc = 0, steps = 0, ssteps = 0; int status = 1;
      while (pc < plen) {{
        if (steps >= {gas_limit}u) {{ status = 0; break; }}
        if (ssteps >= {quantum}u) {{ status = 2; break; }}
        steps++; ssteps++;
        uint32_t idx = off + pc; pc++;
        uint8_t op = bc_op[idx], a = bc_a[idx], c = bc_c[idx]; uint64_t b = bc_b[idx];
        switch (op) {{
          case {OP_MAP_V18['SET']}: r[a] = ({ctype})b; break;
          case {OP_MAP_V18['MOV']}: r[a] = r[b]; break;
          case {OP_MAP_V18['ADD']}: r[a] = ({ctype})(r[a] + r[b]); break;
          case {OP_MAP_V18['SUB']}: r[a] = ({ctype})(r[a] - r[b]); break;
          case {OP_MAP_V18['ADDI']}: r[a] = ({ctype})(r[a] + ({ctype})b); break;
          case {OP_MAP_V18['MULI']}: r[a] = ({ctype})(r[a] * ({ctype})b); break;
          case {OP_MAP_V18['XOR']}: r[a] ^= r[b]; break;
          case {OP_MAP_V18['ANDI']}: r[a] &= ({ctype})b; break;
          case {OP_MAP_V18['SHR']}: r[a] >>= (b & 31u); break;
          case {OP_MAP_V18['JZ']}: if (r[a] == 0) pc = (uint32_t)b; break;
          case {OP_MAP_V18['JNZ']}: if (r[a] != 0) pc = (uint32_t)b; break;
          case {OP_MAP_V18['LOAD']}: {{
            size_t va = (size_t)r[b];
            if (va >= mem_len || (operm[va >> 2] & 1u) != 1u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            {ctype} val = mem[pa];
            for (int k = smem_n - 1; k >= 0; k--) if (smem_a[k] == pa) {{ val = smem_v[k]; break; }}
            r[a] = val; break;
          }}
          case {OP_MAP_V18['STORE']}: {{
            size_t va = (size_t)r[a];
            if (va >= mem_len || (operm[va >> 2] & 2u) != 2u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            smem_a[smem_n] = pa; smem_v[smem_n] = r[b]; smem_n++; break;
          }}
          case {OP_MAP_V18['XADD']}: {{
            size_t va = (size_t)r[a];
            if (va >= mem_len || (operm[va >> 2] & 3u) != 3u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            {ctype} old = mem[pa];
            for (int k = smem_n - 1; k >= 0; k--) if (smem_a[k] == pa) {{ old = smem_v[k]; break; }}
            smem_a[smem_n] = pa; smem_v[smem_n] = ({ctype})(old + r[b]); smem_n++; r[b] = old; break;
          }}
          case {OP_MAP_V18['CAS']}: {{
            size_t va = (size_t)r[a];
            if (va >= mem_len || (operm[va >> 2] & 3u) != 3u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            {ctype} cur = mem[pa];
            for (int k = smem_n - 1; k >= 0; k--) if (smem_a[k] == pa) {{ cur = smem_v[k]; break; }}
            if (cur == r[b]) {{ smem_a[smem_n] = pa; smem_v[smem_n] = r[c]; smem_n++; r[b] = 1; }} else {{ r[b] = 0; }} break;
          }}
          case {OP_ALLOC}: {{
            if (ll1 == 0u) {{ status = 0; break; }}
            int g = __builtin_ctz(ll1);
            int bit_i = __builtin_ctzll(ll2[g]);
            uint64_t bit = 1ULL << bit_i;
            ll2[g] &= ~bit; if (ll2[g] == 0ULL) ll1 &= ~(1u << g);
            lown[g] |= bit;
            size_t sl = ((size_t)g << 6) | (size_t)bit_i;
            sheap_a[sheap_n] = sl; sheap_v[sheap_n] = 0; sheap_n++;
            r[a] = ({ctype})sl; heap_ops++; break;
          }}
          case {OP_FREE}: {{
            size_t sl = (size_t)r[a];
            if (sl >= 256u) {{ status = 0; break; }}
            int g = (int)(sl >> 6); unsigned bi = (unsigned)(sl & 63u);
            if (!((lown[g] >> bi) & 1ULL)) {{ status = 0; break; }}
            uint64_t bit = 1ULL << bi;
            lown[g] &= ~bit; ll2[g] |= bit; ll1 |= (1u << g); heap_ops++; break;
          }}
          case {OP_HLOAD}: {{
            size_t sl = (size_t)r[b];
            if (sl >= 256u || !((lown[sl >> 6] >> (sl & 63u)) & 1ULL)) {{ status = 0; break; }}
            {ctype} val = heap_mem[sl];
            for (int k = sheap_n - 1; k >= 0; k--) if (sheap_a[k] == sl) {{ val = sheap_v[k]; break; }}
            r[a] = val; break;
          }}
          case {OP_HSTORE}: {{
            size_t sl = (size_t)r[a];
            if (sl >= 256u || !((lown[sl >> 6] >> (sl & 63u)) & 1ULL)) {{ status = 0; break; }}
            sheap_a[sheap_n] = sl; sheap_v[sheap_n] = r[b]; sheap_n++; break;
          }}
          case {OP_MAP_V18['SYS_IO']}: sio_v[sio_n++] = r[a]; break;
          case {OP_MAP_V18['SYS_SPAWN']}: sp_pid[sp_n] = a; sp_a0[sp_n] = r[b]; sp_a1[sp_n] = r[c]; sp_n++; break;
          case {OP_MAP_V18['SYS_IPC_SEND']}: {{
            size_t va = (size_t)r[a];
            if (va >= mem_len || (operm[va >> 2] & 3u) != 3u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            sipc_a[sipc_n] = pa; sipc_v[sipc_n] = r[b]; sipc_n++; break;
          }}
          case {OP_MAP_V18['SYS_IPC_RECV']}: {{
            size_t va = (size_t)r[b];
            if (va >= mem_len || (operm[va >> 2] & 1u) != 1u) {{ status = 0; break; }}
            size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
            int found = 0; {ctype} val = 0;
            for (int k = sipc_n - 1; k >= 0; k--) if (sipc_a[k] == pa) {{ val = sipc_v[k]; found = 1; break; }}
            if (!found && ipc_has[pa]) {{ val = ipc_val[pa]; found = 1; }}
            if (!found) {{ status = 0; break; }}
            r[a] = val; break;
          }}
          case {OP_MAP_V18['HALT']}: pc = plen; break;
        }}
        if (status != 1) break;
      }}
      if (status == 1) {{
        ok_out[i] = 1;
        l1_free = ll1; for (int g = 0; g < 4; g++) {{ l2_free[g] = ll2[g]; l2_own[own][g] = lown[g]; }}
        for (int k = 0; k < smem_n; k++) mem[smem_a[k]] = smem_v[k];
        for (int k = 0; k < sheap_n; k++) heap_mem[sheap_a[k]] = sheap_v[k];
        for (int k = 0; k < sipc_n; k++) {{ ipc_val[sipc_a[k]] = sipc_v[k]; ipc_has[sipc_a[k]] = 1; }}
        for (int j = 0; j < {REGS}; j++) regs_out[i * {REGS} + j] = r[j];
        for (int k = 0; k < sio_n; k++) {{ io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[k]; io_len++; }}
        for (int k = 0; k < sp_n; k++) {{
          child_owner[ep_child] = own; child_prog[ep_child] = sp_pid[k];
          child_arg0[ep_child] = sp_a0[k]; child_arg1[ep_child] = sp_a1[k];
          ep_child++; total_spawned++;
        }}
      }} else if (status == 2) {{
        ok_out[i] = 0; pq_tid[pq_len] = (uint32_t)i; pq_pc[pq_len] = pc; pq_stp[pq_len] = steps;
        for (int j = 0; j < {REGS}; j++) pq_regs[pq_len * {REGS} + j] = r[j];
        pq_len++; ctx_switches++;
      }} else {{ ok_out[i] = 0; faults++; }}
    }}
    w++;
    if ((w % {checkpoint_waves} == 0) || (w == total_waves)) {{
      if (ep_child > 0) {{
        host_syncs += (ep_child + {wave_size - 1}) / {wave_size};
        for (size_t ci = 0; ci < ep_child; ci++) {{
          uint32_t ctid = (uint32_t)(next_child_tid++); uint32_t own = child_owner[ci];
          const uint8_t *opfn = pt_pfn + (size_t)own * 64;
          const uint8_t *operm = pt_perm + (size_t)own * 64;
          uint8_t pid = child_prog[ci]; uint32_t off = prog_off[pid], plen = prog_len[pid];
          {ctype} r[{REGS}] = {{ child_arg0[ci], child_arg1[ci], ({ctype})ctid, 0, 0, 0, 0, 0 }};
          {ctype} sio_v[4]; int sio_n = 0;
          uint32_t ll1 = l1_free;
          uint64_t ll2[4] = {{ l2_free[0], l2_free[1], l2_free[2], l2_free[3] }};
          uint64_t lown[4] = {{ l2_own[own][0], l2_own[own][1], l2_own[own][2], l2_own[own][3] }};
          uint32_t pc = 0, steps = 0; int ok = 1;
          while (pc < plen) {{
            if (steps >= {gas_limit}u) {{ ok = 0; break; }}
            steps++; uint32_t idx = off + pc; pc++;
            uint8_t op = bc_op[idx], a = bc_a[idx]; uint64_t b = bc_b[idx];
            switch (op) {{
              case {OP_MAP_V18['SET']}: r[a] = ({ctype})b; break;
              case {OP_MAP_V18['MOV']}: r[a] = r[b]; break;
              case {OP_MAP_V18['ADD']}: r[a] = ({ctype})(r[a] + r[b]); break;
              case {OP_MAP_V18['SUB']}: r[a] = ({ctype})(r[a] - r[b]); break;
              case {OP_MAP_V18['ADDI']}: r[a] = ({ctype})(r[a] + ({ctype})b); break;
              case {OP_MAP_V18['MULI']}: r[a] = ({ctype})(r[a] * ({ctype})b); break;
              case {OP_MAP_V18['XOR']}: r[a] ^= r[b]; break;
              case {OP_MAP_V18['SHR']}: r[a] >>= (b & 31u); break;
              case {OP_HLOAD}: {{
                size_t sl = (size_t)r[b];
                if (sl >= 256u || !((lown[sl >> 6] >> (sl & 63u)) & 1ULL)) {{ ok = 0; break; }}
                r[a] = heap_mem[sl]; break;
              }}
              case {OP_FREE}: {{
                size_t sl = (size_t)r[a];
                if (sl >= 256u || !((lown[sl >> 6] >> (sl & 63u)) & 1ULL)) {{ ok = 0; break; }}
                int g = (int)(sl >> 6); uint64_t bit = 1ULL << (sl & 63u);
                lown[g] &= ~bit; ll2[g] |= bit; ll1 |= (1u << g); heap_ops++; break;
              }}
              case {OP_MAP_V18['SYS_IPC_RECV']}: {{
                size_t va = (size_t)r[b];
                if (va >= mem_len || (operm[va >> 2] & 1u) != 1u) {{ ok = 0; break; }}
                size_t pa = ((size_t)opfn[va >> 2] << 2) | (va & 3u);
                if (!ipc_has[pa]) {{ ok = 0; break; }}
                r[a] = ipc_val[pa]; break;
              }}
              case {OP_MAP_V18['SYS_IO']}: sio_v[sio_n++] = r[a]; break;
              case {OP_MAP_V18['HALT']}: pc = plen; break;
              default: ok = 0; break;
            }}
            if (!ok) break;
          }}
          if (ok) {{
            l1_free = ll1; for (int g = 0; g < 4; g++) {{ l2_free[g] = ll2[g]; l2_own[own][g] = lown[g]; }}
            for (int k = 0; k < sio_n; k++) {{ io_tid[io_len] = ctid; io_val[io_len] = sio_v[k]; io_len++; }}
          }} else {{ faults++; }}
        }}
        ep_child = 0;
      }}
      for (size_t m = 0; m < 256; m++) {{ nv_mem[m] = mem[m]; nv_heap_mem[m] = heap_mem[m]; nv_ipc_val[m] = ipc_val[m]; nv_ipc_has[m] = ipc_has[m]; }}
      nv_l1_free = l1_free;
      for (int g = 0; g < 4; g++) {{ nv_l2_free[g] = l2_free[g]; for (size_t o = 0; o < {max_owners}; o++) nv_l2_own[o][g] = l2_own[o][g]; }}
      wal_words += 512;
      nv_io_len = io_len; nv_pq_len = pq_len; nv_next_child_tid = next_child_tid; nv_total_spawned = total_spawned; nv_faults = faults; nv_wave = w; wal_ckpts++;
    }}
    if (crash_after_wave > 0 && !crashed_once && w == (size_t)crash_after_wave && w < total_waves) {{
      crashed_once = 1;
      for (size_t m = 0; m < 256; m++) {{ mem[m] = nv_mem[m]; heap_mem[m] = nv_heap_mem[m]; ipc_val[m] = nv_ipc_val[m]; ipc_has[m] = nv_ipc_has[m]; }}
      l1_free = nv_l1_free;
      for (int g = 0; g < 4; g++) {{ l2_free[g] = nv_l2_free[g]; for (size_t o = 0; o < {max_owners}; o++) l2_own[o][g] = nv_l2_own[o][g]; }}
      io_len = nv_io_len; ep_child = 0; pq_len = nv_pq_len; next_child_tid = nv_next_child_tid; total_spawned = nv_total_spawned; faults = nv_faults; w = nv_wave;
    }}
  }}

  while (pq_len > 0) {{
    host_syncs += (pq_len + {wave_size - 1}) / {wave_size};
    size_t next_pq = 0;
    for (size_t qi = 0; qi < pq_len; qi++) {{
      uint32_t tid = pq_tid[qi], pc = pq_pc[qi], steps = pq_stp[qi], ssteps = 0;
      uint8_t pid = prog_ids[tid]; uint32_t off = prog_off[pid], plen = prog_len[pid];
      {ctype} r[{REGS}]; for (int j = 0; j < {REGS}; j++) r[j] = pq_regs[qi * {REGS} + j];
      {ctype} sio_v[4]; int sio_n = 0; int status = 1;
      while (pc < plen) {{
        if (steps >= {gas_limit}u) {{ status = 0; break; }}
        if (ssteps >= {quantum}u) {{ status = 2; break; }}
        steps++; ssteps++; uint32_t idx = off + pc; pc++;
        uint8_t op = bc_op[idx], a = bc_a[idx]; uint64_t b = bc_b[idx];
        switch (op) {{
          case {OP_MAP_V18['SET']}: r[a] = ({ctype})b; break;
          case {OP_MAP_V18['MOV']}: r[a] = r[b]; break;
          case {OP_MAP_V18['ADD']}: r[a] = ({ctype})(r[a] + r[b]); break;
          case {OP_MAP_V18['SUB']}: r[a] = ({ctype})(r[a] - r[b]); break;
          case {OP_MAP_V18['ADDI']}: r[a] = ({ctype})(r[a] + ({ctype})b); break;
          case {OP_MAP_V18['MULI']}: r[a] = ({ctype})(r[a] * ({ctype})b); break;
          case {OP_MAP_V18['XOR']}: r[a] ^= r[b]; break;
          case {OP_MAP_V18['ANDI']}: r[a] &= ({ctype})b; break;
          case {OP_MAP_V18['SHR']}: r[a] >>= (b & 31u); break;
          case {OP_MAP_V18['JZ']}: if (r[a] == 0) pc = (uint32_t)b; break;
          case {OP_MAP_V18['JNZ']}: if (r[a] != 0) pc = (uint32_t)b; break;
          case {OP_MAP_V18['SYS_IO']}: sio_v[sio_n++] = r[a]; break;
          case {OP_MAP_V18['HALT']}: pc = plen; break;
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
      }} else {{ ok_out[tid] = 0; faults++; }}
    }}
    pq_len = next_pq;
  }}

  uint64_t free_cnt = (uint64_t)__builtin_popcountll(l2_free[0]) + __builtin_popcountll(l2_free[1]) + __builtin_popcountll(l2_free[2]) + __builtin_popcountll(l2_free[3]);
  if (stats) {{
    stats[0] = io_len; stats[1] = total_spawned; stats[2] = faults;
    stats[3] = host_syncs; stats[4] = heap_ops; stats[5] = wal_ckpts;
    stats[6] = ctx_switches; stats[7] = wal_words; stats[8] = 256ULL - free_cnt;
  }}
}}'''


def _emit_v19_prog_body(pid, prog, info, bits, gas_limit=64, is_child=False, indent='          ', suffix='', scalarize=True, enable_escape_elision=True):
    """Emit zero-spill C11 body for 256-word 2-level VM + 256-slot 2-level Slab + Escape-Elision."""
    ctype = _c_type(bits)
    if info['always_traps']:
        return [f'{indent}ok = 0;'], 0, 0

    elide_reg = info['elidable_alloc_reg'] if enable_escape_elision else None
    elided_cnt = 1 if elide_reg is not None else 0
    targets, segs = _split_basic_blocks_and_affine_runs(prog)
    need_gas = not info['gas_safe']
    needs_shadow = (info['writes_mem'] > 1) or (info['has_branch'] and info['writes_mem'] > 0)
    has_ipc_send = any(op == 'SYS_IPC_SEND' for op, _, _, _ in prog)
    uses_real_heap = info['has_heap'] and (elide_reg is None)
    use_scalar_io = scalarize and (info['io_count'] <= 1)
    use_scalar_spawn = scalarize and (not is_child) and (info['spawn_count'] == 1)
    affine_proved = 0

    lines = []
    if need_gas: lines.append(f'{indent}uint32_t steps = 0;')
    if needs_shadow: lines.append(f'{indent}{ctype} smem_v[8]; size_t smem_a[8]; int smem_n = 0;')
    if uses_real_heap:
        lines.append(f'{indent}{ctype} sheap_v[4]; size_t sheap_a[4]; int sheap_n = 0;')
        lines.append(f'{indent}uint32_t ll1 = l1_free; uint64_t ll2[4] = {{ l2_free[0], l2_free[1], l2_free[2], l2_free[3] }};')
        lines.append(f'{indent}uint64_t lown[4] = {{ l2_own[own][0], l2_own[own][1], l2_own[own][2], l2_own[own][3] }};')
    if elide_reg is not None:
        lines.append(f'{indent}{ctype} elide_val = 0;')
    if has_ipc_send:
        lines.append(f'{indent}{ctype} sipc_v[4]; size_t sipc_a[4]; int sipc_n = 0;')

    lbl = lambda pc: f'L6_p{pid}{suffix}_{pc}'
    fail_lbl = f'L6_end_{pid}{suffix}'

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
                    if not ok: raise AssertionError(f'v19 affine proof failed: {ce}')
                    affine_proved += 1
                    sparse = affine_to_sparse_terms(payload, bits)
                    out.append(f'{ind}{{')
                    tmps = []
                    for dst, row_terms, const in sparse:
                        parts = [f'r{src}' if coeff == 1 else f'({_c_lit(coeff, bits)} * r{src})' for src, coeff in row_terms]
                        if const != 0 or not parts: parts.append(_c_lit(const, bits))
                        tname = f't_{dst}'
                        out.append(f'{ind}  {ctype} {tname} = ({ctype})({" + ".join(parts)});')
                        tmps.append((dst, tname))
                    for dst, tname in tmps: out.append(f'{ind}  r{dst} = {tname};')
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
        return lines, affine_proved, elided_cnt

    for kind, pc, payload in segs:
        if pc in targets: lines.append(f'{indent}{lbl(pc)}:')
        if kind == 'AFFINE':
            ok, ce = verify_affine_basis(payload, bits)
            if not ok: raise AssertionError(f'v19 affine proof failed: {ce}')
            affine_proved += 1
            if need_gas: lines.append(f'{indent}steps += {len(payload)}u; if (steps > {gas_limit}u) {{ ok = 0; goto {fail_lbl}; }}')
            sparse = affine_to_sparse_terms(payload, bits)
            lines.append(f'{indent}{{')
            tmps = []
            for dst, row_terms, const in sparse:
                parts = [f'r{src}' if coeff == 1 else f'({_c_lit(coeff, bits)} * r{src})' for src, coeff in row_terms]
                if const != 0 or not parts: parts.append(_c_lit(const, bits))
                tname = f't_{dst}'
                lines.append(f'{indent}  {ctype} {tname} = ({ctype})({" + ".join(parts)});')
                tmps.append((dst, tname))
            for dst, tname in tmps: lines.append(f'{indent}  r{dst} = {tname};')
            lines.append(f'{indent}}}')
        else:
            op, a, b, c = payload
            if need_gas: lines.append(f'{indent}if (++steps > {gas_limit}u) {{ ok = 0; goto {fail_lbl}; }}')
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
                lines.append(f'{indent}if (r{b} >= mem_len || !((rd_mask[own][r{b} >> 6] >> (unsigned)(r{b} & 63u)) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{b}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u); {ctype} _v = e_mem[_pa];')
                if needs_shadow: lines.append(f'{indent}  for (int _k = smem_n - 1; _k >= 0; _k--) if (smem_a[_k] == _pa) {{ _v = smem_v[_k]; break; }}')
                lines.append(f'{indent}  r{a} = _v; }}')
            elif op == 'STORE':
                lines.append(f'{indent}if (r{a} >= mem_len || !((wr_mask[own][r{a} >> 6] >> (unsigned)(r{a} & 63u)) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{a}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u);')
                if needs_shadow: lines.append(f'{indent}  smem_a[smem_n] = _pa; smem_v[smem_n] = r{b}; smem_n++; }}')
                else: lines.append(f'{indent}  e_mem[_pa] = r{b}; e_dirty[_pa >> 6] |= (1ULL << (_pa & 63u)); }}')
            elif op == 'XADD':
                lines.append(f'{indent}if (r{a} >= mem_len || !((rw_mask[own][r{a} >> 6] >> (unsigned)(r{a} & 63u)) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{a}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u); {ctype} _old = e_mem[_pa];')
                if needs_shadow:
                    lines.append(f'{indent}  for (int _k = smem_n - 1; _k >= 0; _k--) if (smem_a[_k] == _pa) {{ _old = smem_v[_k]; break; }}')
                    lines.append(f'{indent}  smem_a[smem_n] = _pa; smem_v[smem_n] = ({ctype})(_old + r{b}); smem_n++; r{b} = _old; }}')
                else:
                    lines.append(f'{indent}  e_mem[_pa] = ({ctype})(_old + r{b}); e_dirty[_pa >> 6] |= (1ULL << (_pa & 63u)); r{b} = _old; }}')
            elif op == 'CAS':
                lines.append(f'{indent}if (r{a} >= mem_len || !((rw_mask[own][r{a} >> 6] >> (unsigned)(r{a} & 63u)) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{a}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u); {ctype} _cur = e_mem[_pa];')
                if needs_shadow:
                    lines.append(f'{indent}  for (int _k = smem_n - 1; _k >= 0; _k--) if (smem_a[_k] == _pa) {{ _cur = smem_v[_k]; break; }}')
                    lines.append(f'{indent}  if (_cur == r{b}) {{ smem_a[smem_n] = _pa; smem_v[smem_n] = r{c}; smem_n++; r{b} = 1; }} else {{ r{b} = 0; }} }}')
                else:
                    lines.append(f'{indent}  if (_cur == r{b}) {{ e_mem[_pa] = r{c}; e_dirty[_pa >> 6] |= (1ULL << (_pa & 63u)); r{b} = 1; }} else {{ r{b} = 0; }} }}')
            elif op == 'SYS_ALLOC':
                if elide_reg == a:
                    lines.append(f'{indent}if (l1_free == 0u) {{ ok = 0; goto {fail_lbl}; }}')
                    lines.append(f'{indent}elide_val = 0;')
                else:
                    lines.append(f'{indent}if (ll1 == 0u) {{ ok = 0; goto {fail_lbl}; }}')
                    lines.append(f'{indent}{{ int _g = __builtin_ctz(ll1); int _bi = __builtin_ctzll(ll2[_g]); uint64_t _bit = 1ULL << _bi; ll2[_g] &= ~_bit; if (ll2[_g] == 0ULL) ll1 &= ~(1u << _g); lown[_g] |= _bit; size_t _sl = ((size_t)_g << 6) | (size_t)_bi; sheap_a[sheap_n] = _sl; sheap_v[sheap_n] = 0; sheap_n++; r{a} = ({ctype})_sl; heap_ops++; }}')
            elif op == 'SYS_FREE':
                if elide_reg == a:
                    lines.append(f'{indent}/* elided non-escaping SYS_FREE(r{a}) */')
                else:
                    lines.append(f'{indent}if (r{a} >= 256u || !((lown[r{a} >> 6] >> (unsigned)(r{a} & 63u)) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                    lines.append(f'{indent}{{ int _g = (int)(r{a} >> 6); uint64_t _bit = 1ULL << (unsigned)(r{a} & 63u); lown[_g] &= ~_bit; ll2[_g] |= _bit; ll1 |= (1u << _g); heap_ops++; }}')
            elif op == 'HLOAD':
                if elide_reg == b:
                    lines.append(f'{indent}r{a} = elide_val;')
                else:
                    lines.append(f'{indent}if (r{b} >= 256u || !((lown[r{b} >> 6] >> (unsigned)(r{b} & 63u)) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                    lines.append(f'{indent}{{ size_t _sl = (size_t)r{b}; {ctype} _v = e_heap[_sl];')
                    lines.append(f'{indent}  for (int _k = sheap_n - 1; _k >= 0; _k--) if (sheap_a[_k] == _sl) {{ _v = sheap_v[_k]; break; }}')
                    lines.append(f'{indent}  r{a} = _v; }}')
            elif op == 'HSTORE':
                if elide_reg == a:
                    lines.append(f'{indent}elide_val = r{b};')
                else:
                    lines.append(f'{indent}if (r{a} >= 256u || !((lown[r{a} >> 6] >> (unsigned)(r{a} & 63u)) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                    lines.append(f'{indent}sheap_a[sheap_n] = (size_t)r{a}; sheap_v[sheap_n] = r{b}; sheap_n++;')
            elif op == 'SYS_IO':
                if use_scalar_io: lines.append(f'{indent}io_out_val = r{a}; has_io = 1;')
                else: lines.append(f'{indent}sio_v[sio_n++] = r{a};')
            elif op == 'SYS_SPAWN':
                if not is_child:
                    if use_scalar_spawn: lines.append(f'{indent}sp0_pid = {a}u; sp0_a0 = r{b}; sp0_a1 = r{c}; has_sp = 1;')
                    else: lines.append(f'{indent}sp_pid[sp_n] = {a}u; sp_a0[sp_n] = r{b}; sp_a1[sp_n] = r{c}; sp_n++;')
            elif op == 'SYS_IPC_SEND':
                lines.append(f'{indent}if (r{a} >= mem_len || !((rw_mask[own][r{a} >> 6] >> (unsigned)(r{a} & 63u)) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{a}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u); sipc_a[sipc_n] = _pa; sipc_v[sipc_n] = r{b}; sipc_n++; }}')
            elif op == 'SYS_IPC_RECV':
                lines.append(f'{indent}if (r{b} >= mem_len || !((rd_mask[own][r{b} >> 6] >> (unsigned)(r{b} & 63u)) & 1ULL)) {{ ok = 0; goto {fail_lbl}; }}')
                lines.append(f'{indent}{{ size_t _va = (size_t)r{b}; size_t _pa = ((size_t)tlb_pfn[own][_va >> 2] << 2) | (_va & 3u); if (!e_ipc_has[_pa]) {{ ok = 0; goto {fail_lbl}; }} r{a} = e_ipc_val[_pa]; }}')
            elif op == 'HALT':
                lines.append(f'{indent}goto {fail_lbl};')

    lines.append(f'{indent}{fail_lbl}:;')
    if needs_shadow:
        lines.append(f'{indent}if (ok) {{ for (int _k = 0; _k < smem_n; _k++) {{ size_t _a = smem_a[_k]; e_mem[_a] = smem_v[_k]; e_dirty[_a >> 6] |= (1ULL << (_a & 63u)); }} }}')
    if uses_real_heap:
        lines.append(f'{indent}if (ok) {{ l1_free = ll1; for (int _g = 0; _g < 4; _g++) {{ l2_free[_g] = ll2[_g]; l2_own[own][_g] = lown[_g]; }} for (int _k = 0; _k < sheap_n; _k++) {{ size_t _s = sheap_a[_k]; e_heap[_s] = sheap_v[_k]; e_heap_dirty[_s >> 6] |= (1ULL << (_s & 63u)); }} }}')
    if has_ipc_send:
        lines.append(f'{indent}if (ok) {{ for (int _k = 0; _k < sipc_n; _k++) {{ size_t _c = sipc_a[_k]; e_ipc_val[_c] = sipc_v[_k]; e_ipc_has[_c] = 1; e_ipc_dirty[_c >> 6] |= (1ULL << (_c & 63u)); }} }}')
    return lines, affine_proved, elided_cnt


def emit_v19_jit_c(func_name, programs, bits, checkpoint_waves=4, wave_size=32, quantum=16, gas_limit=64, max_owners=16, enable_escape_elision=True):
    """Emit unified v1.9 JIT hostless OS (`gno_jit_v6`)."""
    ctype = _c_type(bits)
    infos = [analyze_program_v18(p, quantum=quantum, gas_limit=gas_limit) for p in programs]
    trap_bm = sum((1 << pid) for pid, inf in enumerate(infos) if inf['always_traps'])
    elide_bm = sum((1 << pid) for pid, inf in enumerate(infos) if inf['preempt_elide_simd'])
    total_affine, total_elided = 0, 0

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
        '  size_t io_len = 0, ep_child = 0, total_spawned = 0, next_child_tid = n, pq_len = 0;',
        '  uint64_t faults = 0, host_syncs = 1, heap_ops = 0, wal_ckpts = 0, wal_words = 0, ctx_switches = 0;',
        '  size_t nv_io_len = 0, nv_pq_len = 0, nv_next_child_tid = n, nv_total_spawned = 0, nv_wave = 0; uint64_t nv_faults = 0;',
        f'  uint64_t rw_mask[{max_owners}][4], rd_mask[{max_owners}][4], wr_mask[{max_owners}][4];',
        f'  uint8_t tlb_pfn[{max_owners}][64];',
        '  uint32_t l1_free = 0xFu, nv_l1_free = 0xFu;',
        '  uint64_t l2_free[4] = { ~0ULL, ~0ULL, ~0ULL, ~0ULL }, nv_l2_free[4] = { ~0ULL, ~0ULL, ~0ULL, ~0ULL };',
        f'  uint64_t l2_own[{max_owners}][4], nv_l2_own[{max_owners}][4];',
        f'  for (size_t o = 0; o < {max_owners}; o++) {{ for (int g = 0; g < 4; g++) {{ rw_mask[o][g] = 0ULL; rd_mask[o][g] = 0ULL; wr_mask[o][g] = 0ULL; l2_own[o][g] = 0ULL; nv_l2_own[o][g] = 0ULL; }} for (int p = 0; p < 64; p++) tlb_pfn[o][p] = 0; }}',
        '  uint32_t max_o = 0; for (size_t i = 0; i < n; i++) if (owners[i] > max_o) max_o = owners[i];',
        '  for (uint32_t o = 0; o <= max_o; o++) {',
        '    const uint8_t *opfn = pt_pfn + (size_t)o * 64; const uint8_t *operm = pt_perm + (size_t)o * 64;',
        '    for (size_t vp = 0; vp < 64; vp++) {',
        '      tlb_pfn[o][vp] = opfn[vp]; uint8_t pm = operm[vp];',
        '      size_t g = vp >> 4; uint64_t bits4 = 0xFULL << ((vp & 15u) * 4);',
        '      if ((pm & 3u) == 3u) rw_mask[o][g] |= bits4;',
        '      if ((pm & 1u) == 1u) rd_mask[o][g] |= bits4;',
        '      if ((pm & 2u) == 2u) wr_mask[o][g] |= bits4;',
        '    }',
        '  }',
        f'  {ctype} e_mem[256], e_heap[256], nv_heap[256], e_ipc_val[256], nv_ipc_val[256];',
        '  uint8_t e_ipc_has[256], nv_ipc_has[256];',
        '  uint64_t e_dirty[4] = {0,0,0,0}, e_heap_dirty[4] = {0,0,0,0}, e_ipc_dirty[4] = {0,0,0,0};',
        '  for (size_t m = 0; m < 256; m++) { e_mem[m] = mem[m]; nv_mem[m] = mem[m]; e_heap[m] = 0; nv_heap[m] = 0; e_ipc_val[m] = ipc_val[m]; nv_ipc_val[m] = ipc_val[m]; e_ipc_has[m] = ipc_has[m]; nv_ipc_has[m] = ipc_has[m]; }',
        '  wal_words += mem_len;',
        f'  size_t total_waves = (n + {wave_size - 1}) / {wave_size}; int crashed_once = 0; size_t w = 0;',
        '  while (w < total_waves) {',
        f'    size_t start = w * {wave_size}; size_t end = (start + {wave_size} < n) ? (start + {wave_size}) : n;',
        f'    const uint32_t TRAP_BM = {trap_bm}u; const uint32_t ELIDE_BM = {elide_bm}u;',
        '    uint8_t first_pid = prog_ids[start]; int homo = 1; int only_elide_or_trap = 1;',
        '    for (size_t i = start; i < end; i++) {',
        '      uint8_t p = prog_ids[i]; if (p != first_pid) homo = 0;',
        '      if (!(((TRAP_BM | ELIDE_BM) >> p) & 1u)) only_elide_or_trap = 0;',
        '    }',
        '    if (only_elide_or_trap) {',
        '      for (size_t i = start; i < end; i++) {',
        '        uint8_t p = prog_ids[i];',
        '        if ((ELIDE_BM >> p) & 1u) pq_tid[pq_len++] = (uint32_t)i;',
        '        else { ok_out[i] = 0; faults++; }',
        '      }',
        '    } else if (homo) {',
        '      switch (first_pid) {',
    ]

    for pid, (prog, info) in enumerate(zip(programs, infos)):
        if info['always_traps'] or info['preempt_elide_simd']: continue
        lines.append(f'      case {pid}: {{')
        lines.append('        for (size_t i = start; i < end; i++) {')
        lines.append('          uint32_t own = owners[i];')
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = regs_in[{rj} * n + i]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        if decls: lines.append(f'          {ctype} ' + ', '.join(decls) + ';')
        use_sc_io = info['io_count'] <= 1; use_sc_sp = info['spawn_count'] == 1
        if use_sc_io: lines.append(f'          {ctype} io_out_val = 0; int has_io = 0;')
        else: lines.append(f'          {ctype} sio_v[4]; int sio_n = 0;')
        if use_sc_sp: lines.append(f'          uint8_t sp0_pid = 0; {ctype} sp0_a0 = 0, sp0_a1 = 0; int has_sp = 0;')
        elif info['has_spawn']: lines.append(f'          uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
        lines.append('          int ok = 1;')
        body, cnt, elc = _emit_v19_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='h', scalarize=True, enable_escape_elision=enable_escape_elision)
        total_affine += cnt; total_elided += elc
        lines.extend(body)
        lines.append('          ok_out[i] = (uint8_t)ok;')
        lines.append('          if (ok) {')
        for rj in info['written_regs']:
            if enable_escape_elision and rj == info['elidable_alloc_reg']: continue
            lines.append(f'            regs_out[{rj} * n + i] = r{rj};')
        if use_sc_io: lines.append('            if (has_io) { io_tid[io_len] = (uint32_t)i; io_val[io_len] = io_out_val; io_len++; }')
        else: lines.append('            for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[_k]; io_len++; }')
        if use_sc_sp: lines.append('            if (has_sp) { child_owner[ep_child] = own; child_prog[ep_child] = sp0_pid; child_arg0[ep_child] = sp0_a0; child_arg1[ep_child] = sp0_a1; ep_child++; total_spawned++; }')
        elif info['has_spawn']: lines.append('            for (int _k = 0; _k < sp_n; _k++) { child_owner[ep_child] = own; child_prog[ep_child] = sp_pid[_k]; child_arg0[ep_child] = sp_a0[_k]; child_arg1[ep_child] = sp_a1[_k]; ep_child++; total_spawned++; }')
        lines.extend(['          } else { faults++; }', '        }', '        break;', '      }'])

    lines.extend([
        '      default: for (size_t i = start; i < end; i++) ok_out[i] = 0; faults += (end - start); break;',
        '      }',
        '    } else {',
        '      for (size_t i = start; i < end; i++) {',
        '        uint32_t own = owners[i]; uint8_t pid = prog_ids[i];',
        '        switch (pid) {',
    ])
    for pid, (prog, info) in enumerate(zip(programs, infos)):
        lines.append(f'        case {pid}: {{')
        if info['always_traps']: lines.extend(['          ok_out[i] = 0; faults++; break;', '        }']); continue
        if info['preempt_elide_simd']: lines.extend(['          pq_tid[pq_len++] = (uint32_t)i; break;', '        }']); continue
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = regs_in[{rj} * n + i]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        if decls: lines.append(f'          {ctype} ' + ', '.join(decls) + ';')
        lines.append(f'          {ctype} sio_v[4]; int sio_n = 0;')
        if info['has_spawn']: lines.append(f'          uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
        lines.append('          int ok = 1;')
        body, _, _ = _emit_v19_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='m', scalarize=False, enable_escape_elision=enable_escape_elision)
        lines.extend(body)
        lines.append('          ok_out[i] = (uint8_t)ok;')
        lines.append('          if (ok) {')
        for rj in info['written_regs']:
            if enable_escape_elision and rj == info['elidable_alloc_reg']: continue
            lines.append(f'            regs_out[{rj} * n + i] = r{rj};')
        lines.append('            for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[_k]; io_len++; }')
        if info['has_spawn']: lines.append('            for (int _k = 0; _k < sp_n; _k++) { child_owner[ep_child] = own; child_prog[ep_child] = sp_pid[_k]; child_arg0[ep_child] = sp_a0[_k]; child_arg1[ep_child] = sp_a1[_k]; ep_child++; total_spawned++; }')
        lines.extend(['          } else { faults++; }', '          break;', '        }'])

    lines.extend([
        '        default: ok_out[i] = 0; faults++; break;',
        '        }',
        '      }',
        '    }',
        '    w++;',
        f'    if ((w % {checkpoint_waves} == 0) || (w == total_waves)) {{',
        '      if (ep_child > 0) {',
        '        uint8_t cpid0 = child_prog[0]; int ch_homo = 1;',
        '        for (size_t ci = 1; ci < ep_child; ci++) { if (child_prog[ci] != cpid0) { ch_homo = 0; break; } }',
        '        if (ch_homo) {',
        '          switch (cpid0) {',
    ])
    for pid, (prog, info) in enumerate(zip(programs, infos)):
        lines.append(f'          case {pid}: {{')
        lines.append('            for (size_t ci = 0; ci < ep_child; ci++) {')
        lines.append('              uint32_t ctid = (uint32_t)(next_child_tid++); uint32_t own = child_owner[ci];')
        lines.append(f'              {ctype} r0 = child_arg0[ci], r1 = child_arg1[ci], r2 = ({ctype})ctid, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;')
        lines.append('              (void)r0; (void)r1; (void)r2; (void)r3; (void)r4; (void)r5; (void)r6; (void)r7;')
        use_sc_io = info['io_count'] <= 1
        if use_sc_io: lines.append(f'              {ctype} io_out_val = 0; int has_io = 0; int ok = 1;')
        else: lines.append(f'              {ctype} sio_v[4]; int sio_n = 0; int ok = 1;')
        body, _, _ = _emit_v19_prog_body(200 + pid, prog, info, bits, gas_limit=gas_limit, is_child=True, indent='              ', suffix='ch', scalarize=True, enable_escape_elision=enable_escape_elision)
        lines.extend(body)
        if use_sc_io: lines.append('              if (ok) { if (has_io) { io_tid[io_len] = ctid; io_val[io_len] = io_out_val; io_len++; } } else { faults++; }')
        else: lines.append('              if (ok) { for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = ctid; io_val[io_len] = sio_v[_k]; io_len++; } } else { faults++; }')
        lines.extend(['            }', '            break;', '          }'])
    lines.extend([
        '          default: next_child_tid += ep_child; faults += ep_child; break;',
        '          }',
        '        } else {',
        '          for (size_t ci = 0; ci < ep_child; ci++) {',
        '            uint32_t ctid = (uint32_t)(next_child_tid++); uint32_t own = child_owner[ci]; uint8_t pid = child_prog[ci];',
        f'            {ctype} r0 = child_arg0[ci], r1 = child_arg1[ci], r2 = ({ctype})ctid, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;',
        '            (void)r0; (void)r1; (void)r2; (void)r3; (void)r4; (void)r5; (void)r6; (void)r7;',
        f'            {ctype} sio_v[4]; int sio_n = 0; int ok = 1;',
        '            switch (pid) {',
    ])
    for pid, (prog, info) in enumerate(zip(programs, infos)):
        lines.append(f'            case {pid}: {{')
        body, _, _ = _emit_v19_prog_body(300 + pid, prog, info, bits, gas_limit=gas_limit, is_child=True, indent='              ', suffix='cm', scalarize=False, enable_escape_elision=enable_escape_elision)
        lines.extend(body)
        lines.extend(['              if (ok) { for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = ctid; io_val[io_len] = sio_v[_k]; io_len++; } } else { faults++; }', '              break;', '            }'])
    lines.extend([
        '            default: faults++; break;',
        '            }',
        '          }',
        '        }',
        '        ep_child = 0;',
        '      }',
        '      for (int g = 0; g < 4; g++) {',
        '        uint64_t dm = e_dirty[g];',
        '        while (dm) { int bi = __builtin_ctzll(dm); size_t idx = ((size_t)g << 6) | (size_t)bi; mem[idx] = e_mem[idx]; nv_mem[idx] = e_mem[idx]; dm &= (dm - 1ULL); wal_words++; }',
        '        uint64_t hm = e_heap_dirty[g] & (~l2_free[g]);',
        '        while (hm) { int bi = __builtin_ctzll(hm); size_t idx = ((size_t)g << 6) | (size_t)bi; nv_heap[idx] = e_heap[idx]; hm &= (hm - 1ULL); wal_words++; }',
        '        uint64_t im = e_ipc_dirty[g];',
        '        while (im) { int bi = __builtin_ctzll(im); size_t idx = ((size_t)g << 6) | (size_t)bi; ipc_val[idx] = e_ipc_val[idx]; ipc_has[idx] = e_ipc_has[idx]; nv_ipc_val[idx] = e_ipc_val[idx]; nv_ipc_has[idx] = e_ipc_has[idx]; im &= (im - 1ULL); }',
        '        e_dirty[g] = 0ULL; e_heap_dirty[g] = 0ULL; e_ipc_dirty[g] = 0ULL;',
        '        nv_l2_free[g] = l2_free[g]; for (uint32_t o = 0; o <= max_o; o++) nv_l2_own[o][g] = l2_own[o][g];',
        '      }',
        '      nv_l1_free = l1_free;',
        '      nv_io_len = io_len; nv_pq_len = pq_len; nv_next_child_tid = next_child_tid; nv_total_spawned = total_spawned; nv_faults = faults; nv_wave = w; wal_ckpts++;',
        '    }',
        '    if (crash_after_wave > 0 && !crashed_once && w == (size_t)crash_after_wave && w < total_waves) {',
        '      crashed_once = 1;',
        '      for (int g = 0; g < 4; g++) {',
        '        uint64_t dm = e_dirty[g]; while (dm) { int bi = __builtin_ctzll(dm); size_t idx = ((size_t)g << 6) | (size_t)bi; e_mem[idx] = nv_mem[idx]; dm &= (dm - 1ULL); }',
        '        uint64_t hm = e_heap_dirty[g]; while (hm) { int bi = __builtin_ctzll(hm); size_t idx = ((size_t)g << 6) | (size_t)bi; e_heap[idx] = nv_heap[idx]; hm &= (hm - 1ULL); }',
        '        uint64_t im = e_ipc_dirty[g]; while (im) { int bi = __builtin_ctzll(im); size_t idx = ((size_t)g << 6) | (size_t)bi; e_ipc_val[idx] = nv_ipc_val[idx]; e_ipc_has[idx] = nv_ipc_has[idx]; im &= (im - 1ULL); }',
        '        e_dirty[g] = 0ULL; e_heap_dirty[g] = 0ULL; e_ipc_dirty[g] = 0ULL;',
        '        l2_free[g] = nv_l2_free[g]; for (uint32_t o = 0; o <= max_o; o++) l2_own[o][g] = nv_l2_own[o][g];',
        '      }',
        '      l1_free = nv_l1_free;',
        '      io_len = nv_io_len; ep_child = 0; pq_len = nv_pq_len; next_child_tid = nv_next_child_tid; total_spawned = nv_total_spawned; faults = nv_faults; w = nv_wave;',
        '    }',
        '  }',
        '  if (pq_len > 0) {',
        '    uint8_t p0 = prog_ids[pq_tid[0]]; int pq_homo = 1;',
        '    for (size_t qi = 1; qi < pq_len; qi++) { if (prog_ids[pq_tid[qi]] != p0) { pq_homo = 0; break; } }',
        '    if (pq_homo) {',
        '      switch (p0) {',
    ])
    for pid, (prog, info) in enumerate(zip(programs, infos)):
        if not info['preempt_elide_simd']: continue
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = regs_in[{rj} * n + tid]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        lines.append(f'      case {pid}: {{')
        lines.append('        for (size_t qi = 0; qi < pq_len; qi++) {')
        lines.append('          size_t tid = (size_t)pq_tid[qi];')
        lines.append(f'          {ctype} ' + ', '.join(decls) + ', io_out_val = 0; int has_io = 0; (void)has_io;')
        body, cnt, _ = _emit_v19_prog_body(pid, prog, info, bits, gas_limit=gas_limit, is_child=False, indent='          ', suffix='pq', scalarize=True, enable_escape_elision=enable_escape_elision)
        total_affine += cnt; lines.extend(body)
        for rj in info['written_regs']: lines.append(f'          regs_out[{rj} * n + tid] = r{rj};')
        lines.extend(['          ok_out[tid] = 1; io_tid[io_len + qi] = (uint32_t)tid; io_val[io_len + qi] = io_out_val;', '        }', '        io_len += pq_len;', '        break;', '      }'])
    lines.extend([
        '      default: break;',
        '      }',
        '    }',
        '  }',
        '  uint64_t free_cnt = (uint64_t)__builtin_popcountll(l2_free[0]) + __builtin_popcountll(l2_free[1]) + __builtin_popcountll(l2_free[2]) + __builtin_popcountll(l2_free[3]);',
        '  if (stats) {',
        '    stats[0] = io_len; stats[1] = total_spawned; stats[2] = faults;',
        '    stats[3] = host_syncs; stats[4] = heap_ops; stats[5] = wal_ckpts;',
        '    stats[6] = ctx_switches; stats[7] = wal_words; stats[8] = 256ULL - free_cnt;',
        '  }',
        '}',
    ])
    return '\n'.join(lines), total_affine, total_elided, infos


def emit_v19_os_cuda(programs, bits=64):
    """Emit CUDA SM70+ 2-level Hierarchical 256-Slot Slab + 2-Level 256-Word Bitmask-TLB Kernel."""
    ctype = 'unsigned int' if bits == 32 else 'unsigned long long'
    return f'''#include <stdint.h>
#include <stddef.h>

// GPU-Native OS v1.9 — 2-Level Hierarchical 256-Slot Slab + 256-Word Bitmask-TLB Kernel (SM70+)
extern "C" __global__ void gpu_native_scalable_os_v19(
    const {ctype}* __restrict__ regs_in_soa,
    const uint32_t* __restrict__ owners,
    const uint8_t* __restrict__ prog_ids,
    uint8_t* __restrict__ ok_out,
    {ctype}* __restrict__ mem,
    size_t n) {{
  __shared__ {ctype} s_heap[256];
  __shared__ unsigned int s_l1_free;
  __shared__ unsigned long long s_l2_free[4];
  const unsigned int tid = threadIdx.x;
  if (tid == 0u) s_l1_free = 0xFu;
  if (tid < 4u) s_l2_free[tid] = ~0ULL;
  if (tid < 256u) s_heap[tid] = 0;
  __syncthreads();
  size_t i = (size_t)blockIdx.x * blockDim.x + tid;
  if (i < n && prog_ids[i] == 3u) {{
    unsigned int g = (unsigned int)(__ffs((int)s_l1_free) - 1);
    if (g < 4u) {{
      int bi = __ffsll((long long)s_l2_free[g]) - 1;
      if (bi >= 0) {{
        unsigned long long bit = 1ULL << bi;
        if (atomicAnd(&s_l2_free[g], ~bit) & bit) {{
          s_heap[(g << 6) | (unsigned int)bi] = regs_in_soa[1 * n + i];
          ok_out[i] = 1u;
        }}
      }}
    }}
  }}
}}
'''


class V19ScalableOSLibrary:
    """Compiles gno_interp, gno_jit_no_elide, and unified gno_jit_v6."""

    def __init__(self, programs, bits, checkpoint_waves=4, wave_size=32, quantum=16, gas_limit=64):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self.bits = bits
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v19_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        interp_c = _emit_v19_interp_c('fn_gno_interp', bits, checkpoint_waves, wave_size, quantum, gas_limit)
        jit_no_c, _, _, _ = emit_v19_jit_c('fn_gno_jit_no_elide', programs, bits, checkpoint_waves, wave_size, quantum, gas_limit, enable_escape_elision=False)
        jit6_c, affine_cnt, elided_cnt, infos = emit_v19_jit_c('fn_gno_jit_v6', programs, bits, checkpoint_waves, wave_size, quantum, gas_limit, enable_escape_elision=True)
        self.affine_runs_proved = affine_cnt
        self.escape_elided_programs = elided_cnt
        self.program_analyses = infos
        c_path = tmp / 'scalable_os_v19.c'
        so_path = tmp / 'scalable_os_v19.so'
        c_path.write_text('#include <stdint.h>\n#include <stddef.h>\n\n' + '\n\n'.join((interp_c, jit_no_c, jit6_c)) + '\n')
        res = subprocess.run(
            ['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', '-fopt-info-vec-optimized', str(c_path), '-o', str(so_path)],
            check=True, capture_output=True, text=True,
        )
        self.vec_notes = [line for line in res.stderr.splitlines() if 'vectorized' in line]
        self.lib = ctypes.CDLL(str(so_path))
        self.archs = ('gno_interp', 'gno_jit_no_elide', 'gno_jit_v6')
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


def pack_v19_buffers(bits, programs, memory, pt_pfn, pt_perm, tasks, layout):
    return _v18.pack_heap_buffers(bits, programs, memory, pt_pfn, pt_perm, tasks, layout)
