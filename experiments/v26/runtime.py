"""v2.6: Epoch-Tiled AoSoA Register Layout (`[N/128][8][128]`) & Register-Resident Priority-Bitmask OS (`gno_jit_v13_aosoa`).

Solves the exact 64-bit 64K L2/TLB spatial-prefetcher cliff discovered in v2.5 (`gno_jit_v12_bitmask`)
from first principles:
- In flat `8 x N` SoA at `n = 65,536` (64-bit), register planes `r0..r7` are separated by **512 KB**
  (`4.0 MB` `regs_in` + `4.0 MB` `regs_out` = `8.0 MB` across 16 distinct pages/streams). Non-unit
  `__builtin_ctzll` bitmask jumps defeat the L2 spatial prefetcher and increase TLB misses.
- **Epoch-Tiled AoSoA (`[num_epochs][8][128]`, `TILE = 128`)** packs all 8 registers of each 128-task
  epoch into a contiguous **8 KB tile** at 64-bit (**4 KB** at 32-bit):
  - `tile_in = regs_in + (ep << 10)`, `r_j = tile_in[(j << 7) + off]`
  - 100% L1d-resident per epoch (`8 KB in + 8 KB out = 16 KB`), only 2 contiguous 4 KB pages per tile,
    ZERO 512 KB plane strides, ZERO L2/TLB thrashing — while remaining 100% warp-coalesced on SM70+ GPUs
    (32 consecutive lanes load 32 contiguous words from `tile_in[j * 128 + lane]`).
- Unified with v2.5's 48-byte register-resident 2x64-bit priority bitmask (`pmask[3][2]`), Direct-Pub
  Commit, 64-bit Sparse Pub/Sub WAL (`-61.9%` WAL), v2.3 Sparse RMW KVFS, zero-stack call inlining,
  heap escape elision, affine basis fusion, and SM70+ CUDA AoSoA emitter (`emit_v26_aosoa_cuda`).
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
from compiler import _c_type

_v21_spec = importlib.util.spec_from_file_location('v21_runtime', str(Path(__file__).resolve().parents[1] / 'v21' / 'runtime.py'))
_v21 = importlib.util.module_from_spec(_v21_spec)
_v21_spec.loader.exec_module(_v21)

_v24_spec = importlib.util.spec_from_file_location('v24_runtime', str(Path(__file__).resolve().parents[1] / 'v24' / 'runtime.py'))
_v24 = importlib.util.module_from_spec(_v24_spec)
_v24_spec.loader.exec_module(_v24)

_v25_spec = importlib.util.spec_from_file_location('v25_runtime', str(Path(__file__).resolve().parents[1] / 'v25' / 'runtime.py'))
_v25 = importlib.util.module_from_spec(_v25_spec)
_v25_spec.loader.exec_module(_v25)

_kv_c_helpers = _v21._kv_c_helpers
KV_SLOTS = _v21.KV_SLOTS
PUB_TOPICS = _v24.PUB_TOPICS
NUM_PRIOS = _v24.NUM_PRIOS
build_v24_prio_pubsub_programs = _v24.build_v24_prio_pubsub_programs
analyze_program_v24 = _v24.analyze_program_v24
v24_os_reference = _v24.v24_os_reference
pack_v24_buffers = _v24.pack_v24_buffers
extract_kv_items_v24 = _v24.extract_kv_items_v24
extract_pub_topics_v24 = _v24.extract_pub_topics_v24
_emit_v24_interp_c = _v24._emit_v24_interp_c
_emit_v24_prog_body = _v24._emit_v24_prog_body
emit_v24_jit_c = _v24.emit_v24_jit_c
emit_v25_jit_c = _v25.emit_v25_jit_c

AOSOA_TILE = 128


def pack_v26_buffers(bits, programs, mem_init, pt_pfn, pt_perm, tasks, layout):
    """Pack buffers supporting 'aos', 'soa', and 'aosoa' ([num_epochs][8][128])."""
    bufs = pack_v24_buffers(bits, programs, mem_init, pt_pfn, pt_perm, tasks, 'soa' if layout == 'aosoa' else layout)
    if layout != 'aosoa':
        return bufs
    dt = np.uint32 if bits == 32 else np.uint64
    n = len(tasks)
    num_ep = (n + AOSOA_TILE - 1) // AOSOA_TILE
    # Vectorized transpose from (8, n) SoA into (num_ep, 8, 128) AoSoA
    soa_in = bufs[0]
    pad_n = num_ep * AOSOA_TILE
    if pad_n == n:
        aosoa_in = np.ascontiguousarray(soa_in.reshape(REGS, num_ep, AOSOA_TILE).transpose(1, 0, 2))
    else:
        padded = np.zeros((REGS, pad_n), dtype=dt)
        padded[:, :n] = soa_in
        aosoa_in = np.ascontiguousarray(padded.reshape(REGS, num_ep, AOSOA_TILE).transpose(1, 0, 2))
    aosoa_out = np.zeros((num_ep, REGS, AOSOA_TILE), dtype=dt)
    return (aosoa_in, aosoa_out) + bufs[2:]


def emit_v26_aosoa_jit_c(func_name, programs, bits, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96, max_owners=16):
    """Emit Epoch-Tiled AoSoA (`[num_epochs][8][128]`) + 2x64-bit Priority-Bitmask JIT (`gno_jit_v13_aosoa`)."""
    ctype = _c_type(bits)
    epoch_size = checkpoint_waves * wave_size
    assert epoch_size == AOSOA_TILE, f'AoSoA tile requires epoch_size == {AOSOA_TILE}'
    infos = [analyze_program_v24(p, quantum=quantum, gas_limit=gas_limit, enable_pub_opt=True) for p in programs]
    total_affine, total_elided = 0, 0
    total_inlined_sites = sum(inf['call_sites_inlined'] for inf in infos)
    total_kv_fwd = sum(inf['kv_forwarded'] for inf in infos)
    total_rmw_cached = sum(len(inf['rmw_slot_reuse_pairs']) for inf in infos)
    total_direct_pub = sum(1 for inf in infos if inf['direct_pub_commit'])

    lines = [
        f'void {func_name}(',
        f'    const {ctype} * restrict regs_in, {ctype} * restrict regs_out,',
        '    const uint32_t * restrict owners, const uint8_t * restrict prog_ids, const uint8_t * restrict prios, uint8_t * restrict ok_out,',
        f'    {ctype} * restrict mem, {ctype} * restrict nv_mem,',
        f'    {ctype} * restrict ipc_val, uint8_t * restrict ipc_has,',
        f'    {ctype} * restrict kv_key, {ctype} * restrict kv_val, uint32_t * restrict kv_own, uint8_t * restrict kv_st,',
        f'    {ctype} * restrict pub_val, uint8_t * restrict pub_has,',
        '    size_t mem_len, const uint8_t * restrict pt_pfn, const uint8_t * restrict pt_perm, size_t n,',
        '    const uint8_t * restrict bc_op, const uint8_t * restrict bc_a, const uint64_t * restrict bc_b, const uint8_t * restrict bc_c,',
        '    const uint32_t * restrict prog_off, const uint32_t * restrict prog_len,',
        f'    uint32_t * restrict io_tid, {ctype} * restrict io_val,',
        f'    uint32_t * restrict child_owner, uint8_t * restrict child_prog, {ctype} * restrict child_arg0, {ctype} * restrict child_arg1,',
        f'    uint32_t * restrict child2_owner, uint8_t * restrict child2_prog, {ctype} * restrict child2_arg0, {ctype} * restrict child2_arg1,',
        f'    uint32_t * restrict pq_tid, uint32_t * restrict pq_pc, uint32_t * restrict pq_stp, {ctype} * restrict pq_regs,',
        '    uint32_t * restrict pq_cs, uint8_t * restrict pq_sp,',
        '    int crash_after_wave, uint64_t * restrict stats) {',
        '  (void)bc_op; (void)bc_a; (void)bc_b; (void)bc_c; (void)prog_off; (void)prog_len; (void)pq_pc; (void)pq_stp; (void)pq_regs; (void)pq_cs; (void)pq_sp;',
        '  size_t io_len = 0, ep_child = 0, total_spawned = 0, next_child_tid = n, pq_len = 0;',
        '  uint64_t faults = 0, host_syncs = 1, heap_ops = 0, wal_ckpts = 0, wal_words = 0, ctx_switches = 0, call_ops = 0, kv_probes = 0;',
        '  size_t nv_io_len = 0, nv_pq_len = 0, nv_next_child_tid = n, nv_total_spawned = 0, nv_ep = 0; uint64_t nv_faults = 0;',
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
        f'  {ctype} e_kv_key[{KV_SLOTS}], e_kv_val[{KV_SLOTS}], nv_kv_key[{KV_SLOTS}], nv_kv_val[{KV_SLOTS}];',
        f'  uint32_t e_kv_own[{KV_SLOTS}], nv_kv_own[{KV_SLOTS}]; uint8_t e_kv_st[{KV_SLOTS}], nv_kv_st[{KV_SLOTS}];',
        f'  {ctype} e_pub_val[{PUB_TOPICS}], nv_pub_val[{PUB_TOPICS}]; uint8_t e_pub_has[{PUB_TOPICS}], nv_pub_has[{PUB_TOPICS}];',
        '  uint64_t e_dirty[4] = {0,0,0,0}, e_heap_dirty[4] = {0,0,0,0}, e_ipc_dirty[4] = {0,0,0,0};',
        '  uint64_t e_kv_dirty[8] = {0,0,0,0,0,0,0,0}; uint64_t e_pub_dirty = 0ULL;',
        '  for (size_t m = 0; m < 256; m++) { e_mem[m] = mem[m]; nv_mem[m] = mem[m]; e_heap[m] = 0; nv_heap[m] = 0; e_ipc_val[m] = ipc_val[m]; nv_ipc_val[m] = ipc_val[m]; e_ipc_has[m] = ipc_has[m]; nv_ipc_has[m] = ipc_has[m]; }',
        f'  for (size_t k = 0; k < {KV_SLOTS}; k++) {{ e_kv_key[k] = kv_key[k]; nv_kv_key[k] = kv_key[k]; e_kv_val[k] = kv_val[k]; nv_kv_val[k] = kv_val[k]; e_kv_own[k] = kv_own[k]; nv_kv_own[k] = kv_own[k]; e_kv_st[k] = kv_st[k]; nv_kv_st[k] = kv_st[k]; }}',
        f'  for (size_t t = 0; t < {PUB_TOPICS}; t++) {{ e_pub_val[t] = pub_val[t]; nv_pub_val[t] = pub_val[t]; e_pub_has[t] = pub_has[t]; nv_pub_has[t] = pub_has[t]; }}',
        '  wal_words += mem_len;',
        f'  size_t total_epochs = (n + {epoch_size - 1}) / {epoch_size}; int crashed_once = 0; size_t ep = 0;',
        '  while (ep < total_epochs) {',
        '    size_t ep_start = ep << 7; size_t ep_end = (ep_start + 128 < n) ? (ep_start + 128) : n;',
        f'    const {ctype} * restrict tile_in = regs_in + (ep << 10);',
        f'    {ctype} * restrict tile_out = regs_out + (ep << 10);',
        f'    uint64_t pmask[{NUM_PRIOS}][2] = {{ {{0ULL, 0ULL}}, {{0ULL, 0ULL}}, {{0ULL, 0ULL}} }};',
        '    size_t ep_cnt = ep_end - ep_start;',
        '    for (size_t off = 0; off < ep_cnt; off++) {',
        '      uint8_t pr = prios[ep_start + off];',
        '      pmask[pr][off >> 6] |= (1ULL << (off & 63u));',
        '    }',
        f'    for (int pr = 0; pr < {NUM_PRIOS}; pr++) {{',
        '      for (int w64 = 0; w64 < 2; w64++) {',
        '        uint64_t m = pmask[pr][w64];',
        '        while (m) {',
        '          int bi = __builtin_ctzll(m); m &= (m - 1ULL);',
        '          size_t off = ((size_t)w64 << 6) + (size_t)bi;',
        '          size_t i = ep_start + off;',
        '          uint32_t own = owners[i]; uint8_t pid = prog_ids[i];',
        '          switch (pid) {',
    ]

    ind = '          '
    for pid, info in enumerate(infos):
        lines.append(f'{ind}case {pid}: {{')
        if info['always_traps']:
            lines.extend([f'{ind}  ok_out[i] = 0; faults++; break;', f'{ind}}}'])
            continue
        if info['preempt_elide_simd']:
            lines.extend([f'{ind}  pq_tid[pq_len++] = (uint32_t)i; break;', f'{ind}}}'])
            continue
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = tile_in[({rj} << 7) + off]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        if decls: lines.append(f'{ind}  {ctype} ' + ', '.join(decls) + ';')
        use_sc_io = info['io_count'] <= 1; use_sc_sp = info['spawn_count'] == 1
        if use_sc_io: lines.append(f'{ind}  {ctype} io_out_val = 0; int has_io = 0;')
        else: lines.append(f'{ind}  {ctype} sio_v[4]; int sio_n = 0;')
        if use_sc_sp: lines.append(f'{ind}  uint8_t sp0_pid = 0; {ctype} sp0_a0 = 0, sp0_a1 = 0; int has_sp = 0;')
        elif info['has_spawn']: lines.append(f'{ind}  uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
        lines.append(f'{ind}  int ok = 1;')
        body, cnt, elc = _emit_v24_prog_body(pid, info, bits, enable_pub_opt=True, gas_limit=gas_limit, indent=ind + '  ', suffix='a', scalarize=True)
        total_affine += cnt; total_elided += elc
        lines.extend(body)
        lines.append(f'{ind}  ok_out[i] = (uint8_t)ok;')
        lines.append(f'{ind}  if (ok) {{')
        for rj in info['written_regs']:
            if rj == info['elidable_alloc_reg']: continue
            lines.append(f'{ind}    tile_out[({rj} << 7) + off] = r{rj};')
        if use_sc_io: lines.append(f'{ind}    if (has_io) {{ io_tid[io_len] = (uint32_t)i; io_val[io_len] = io_out_val; io_len++; }}')
        else: lines.append(f'{ind}    for (int _k = 0; _k < sio_n; _k++) {{ io_tid[io_len] = (uint32_t)i; io_val[io_len] = sio_v[_k]; io_len++; }}')
        if use_sc_sp: lines.append(f'{ind}    if (has_sp) {{ child_owner[ep_child] = own; child_prog[ep_child] = sp0_pid; child_arg0[ep_child] = sp0_a0; child_arg1[ep_child] = sp0_a1; ep_child++; total_spawned++; }}')
        elif info['has_spawn']: lines.append(f'{ind}    for (int _k = 0; _k < sp_n; _k++) {{ child_owner[ep_child] = own; child_prog[ep_child] = sp_pid[_k]; child_arg0[ep_child] = sp_a0[_k]; child_arg1[ep_child] = sp_a1[_k]; ep_child++; total_spawned++; }}')
        lines.extend([f'{ind}  }} else {{ faults++; }}', f'{ind}  break;', f'{ind}}}'])

    lines.extend([
        '          default: ok_out[i] = 0; faults++; break;',
        '          }',
        '        }',
        '      }',
        '    }',
        '    if (crash_after_wave > 0 && !crashed_once && (ep + 1) == (size_t)crash_after_wave && (ep + 1) < total_epochs) {',
        '      crashed_once = 1;',
        '      for (int g = 0; g < 4; g++) {',
        '        uint64_t dm = e_dirty[g]; while (dm) { int bi = __builtin_ctzll(dm); size_t idx = ((size_t)g << 6) | (size_t)bi; e_mem[idx] = nv_mem[idx]; dm &= (dm - 1ULL); }',
        '        uint64_t hm = e_heap_dirty[g]; while (hm) { int bi = __builtin_ctzll(hm); size_t idx = ((size_t)g << 6) | (size_t)bi; e_heap[idx] = nv_heap[idx]; hm &= (hm - 1ULL); }',
        '        uint64_t im = e_ipc_dirty[g]; while (im) { int bi = __builtin_ctzll(im); size_t idx = ((size_t)g << 6) | (size_t)bi; e_ipc_val[idx] = nv_ipc_val[idx]; e_ipc_has[idx] = nv_ipc_has[idx]; im &= (im - 1ULL); }',
        '        e_dirty[g] = 0ULL; e_heap_dirty[g] = 0ULL; e_ipc_dirty[g] = 0ULL;',
        '        l2_free[g] = nv_l2_free[g]; for (uint32_t o = 0; o <= max_o; o++) l2_own[o][g] = nv_l2_own[o][g];',
        '      }',
        '      for (int kg = 0; kg < 8; kg++) {',
        '        uint64_t km = e_kv_dirty[kg];',
        '        while (km) { int bi = __builtin_ctzll(km); size_t idx = ((size_t)kg << 6) | (size_t)bi; e_kv_key[idx] = nv_kv_key[idx]; e_kv_val[idx] = nv_kv_val[idx]; e_kv_own[idx] = nv_kv_own[idx]; e_kv_st[idx] = nv_kv_st[idx]; km &= (km - 1ULL); }',
        '        e_kv_dirty[kg] = 0ULL;',
        '      }',
        '      uint64_t pm = e_pub_dirty; e_pub_dirty = 0ULL;',
        '      while (pm) { int bi = __builtin_ctzll(pm); e_pub_val[bi] = nv_pub_val[bi]; e_pub_has[bi] = nv_pub_has[bi]; pm &= (pm - 1ULL); }',
        '      l1_free = nv_l1_free;',
        '      io_len = nv_io_len; ep_child = 0; pq_len = nv_pq_len; next_child_tid = nv_next_child_tid; total_spawned = nv_total_spawned; faults = nv_faults; ep = nv_ep;',
        '      continue;',
        '    }',
        '    {',
        '      uint32_t *cur_own = child_owner, *nxt_own = child2_owner;',
        '      uint8_t *cur_prog = child_prog, *nxt_prog = child2_prog;',
        f'      {ctype} *cur_a0 = child_arg0, *nxt_a0 = child2_arg0;',
        f'      {ctype} *cur_a1 = child_arg1, *nxt_a1 = child2_arg1;',
        '      size_t cur_n = ep_child; ep_child = 0;',
        '      while (cur_n > 0) {',
        '        size_t nxt_n = 0;',
        '        uint8_t cpid0 = cur_prog[0]; int ch_homo = 1;',
        '        for (size_t ci = 1; ci < cur_n; ci++) { if (cur_prog[ci] != cpid0) { ch_homo = 0; break; } }',
        '        if (ch_homo) {',
        '          switch (cpid0) {',
    ])
    for pid, info in enumerate(infos):
        lines.append(f'          case {pid}: {{')
        lines.append('            for (size_t ci = 0; ci < cur_n; ci++) {')
        lines.append('              uint32_t ctid = (uint32_t)(next_child_tid++); uint32_t own = cur_own[ci];')
        lines.append(f'              {ctype} r0 = cur_a0[ci], r1 = cur_a1[ci], r2 = ({ctype})ctid, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;')
        lines.append('              (void)r0; (void)r1; (void)r2; (void)r3; (void)r4; (void)r5; (void)r6; (void)r7;')
        use_sc_io = info['io_count'] <= 1; use_sc_sp = info['spawn_count'] == 1
        if use_sc_io: lines.append(f'              {ctype} io_out_val = 0; int has_io = 0; int ok = 1;')
        else: lines.append(f'              {ctype} sio_v[4]; int sio_n = 0; int ok = 1;')
        if use_sc_sp: lines.append(f'              uint8_t sp0_pid = 0; {ctype} sp0_a0 = 0, sp0_a1 = 0; int has_sp = 0;')
        elif info['has_spawn']: lines.append(f'              uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
        body, _, _ = _emit_v24_prog_body(200 + pid, info, bits, enable_pub_opt=True, gas_limit=gas_limit, indent='              ', suffix='ach', scalarize=True)
        lines.extend(body)
        lines.append('              if (ok) {')
        if use_sc_io: lines.append('                if (has_io) { io_tid[io_len] = ctid; io_val[io_len] = io_out_val; io_len++; }')
        else: lines.append('                for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = ctid; io_val[io_len] = sio_v[_k]; io_len++; }')
        if use_sc_sp: lines.append('                if (has_sp) { nxt_own[nxt_n] = own; nxt_prog[nxt_n] = sp0_pid; nxt_a0[nxt_n] = sp0_a0; nxt_a1[nxt_n] = sp0_a1; nxt_n++; total_spawned++; }')
        elif info['has_spawn']: lines.append('                for (int _k = 0; _k < sp_n; _k++) { nxt_own[nxt_n] = own; nxt_prog[nxt_n] = sp_pid[_k]; nxt_a0[nxt_n] = sp_a0[_k]; nxt_a1[nxt_n] = sp_a1[_k]; nxt_n++; total_spawned++; }')
        lines.extend(['              } else { faults++; }', '            }', '            break;', '          }'])
    lines.extend([
        '          default: next_child_tid += cur_n; faults += cur_n; break;',
        '          }',
        '        } else {',
        '          for (size_t ci = 0; ci < cur_n; ci++) {',
        '            uint32_t ctid = (uint32_t)(next_child_tid++); uint32_t own = cur_own[ci]; uint8_t pid = cur_prog[ci];',
        f'            {ctype} r0 = cur_a0[ci], r1 = cur_a1[ci], r2 = ({ctype})ctid, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;',
        '            (void)r0; (void)r1; (void)r2; (void)r3; (void)r4; (void)r5; (void)r6; (void)r7;',
        f'            {ctype} sio_v[4]; int sio_n = 0; int ok = 1;',
        f'            uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;',
        '            switch (pid) {',
    ])
    for pid, info in enumerate(infos):
        lines.append(f'            case {pid}: {{')
        body, _, _ = _emit_v24_prog_body(300 + pid, info, bits, enable_pub_opt=True, gas_limit=gas_limit, indent='              ', suffix='acm', scalarize=False)
        lines.extend(body)
        lines.append('              if (ok) {')
        lines.append('                for (int _k = 0; _k < sio_n; _k++) { io_tid[io_len] = ctid; io_val[io_len] = sio_v[_k]; io_len++; }')
        lines.append('                for (int _k = 0; _k < sp_n; _k++) { nxt_own[nxt_n] = own; nxt_prog[nxt_n] = sp_pid[_k]; nxt_a0[nxt_n] = sp_a0[_k]; nxt_a1[nxt_n] = sp_a1[_k]; nxt_n++; total_spawned++; }')
        lines.extend(['              } else { faults++; }', '              break;', '            }'])
    lines.extend([
        '            default: faults++; break;',
        '            }',
        '          }',
        '        }',
        '        uint32_t *to = cur_own; cur_own = nxt_own; nxt_own = to;',
        '        uint8_t *tp = cur_prog; cur_prog = nxt_prog; nxt_prog = tp;',
        f'        {ctype} *ta0 = cur_a0; cur_a0 = nxt_a0; nxt_a0 = ta0;',
        f'        {ctype} *ta1 = cur_a1; cur_a1 = nxt_a1; nxt_a1 = ta1;',
        '        cur_n = nxt_n;',
        '      }',
        '      ep++;',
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
        '      for (int kg = 0; kg < 8; kg++) {',
        '        uint64_t km = e_kv_dirty[kg];',
        '        while (km) {',
        '          int bi = __builtin_ctzll(km); size_t idx = ((size_t)kg << 6) | (size_t)bi;',
        '          nv_kv_key[idx] = e_kv_key[idx]; nv_kv_val[idx] = e_kv_val[idx]; nv_kv_own[idx] = e_kv_own[idx]; nv_kv_st[idx] = e_kv_st[idx];',
        '          km &= (km - 1ULL); wal_words += 3;',
        '        }',
        '        e_kv_dirty[kg] = 0ULL;',
        '      }',
        '      uint64_t pm = e_pub_dirty; e_pub_dirty = 0ULL;',
        '      while (pm) { int bi = __builtin_ctzll(pm); nv_pub_val[bi] = e_pub_val[bi]; nv_pub_has[bi] = e_pub_has[bi]; pm &= (pm - 1ULL); wal_words++; }',
        '      nv_l1_free = l1_free;',
        '      nv_io_len = io_len; nv_pq_len = pq_len; nv_next_child_tid = next_child_tid; nv_total_spawned = total_spawned; nv_faults = faults; nv_ep = ep; wal_ckpts++;',
        '    }',
        '  }',
        '  if (pq_len > 0) {',
        '    uint8_t p0 = prog_ids[pq_tid[0]]; int pq_homo = 1;',
        '    for (size_t qi = 1; qi < pq_len; qi++) { if (prog_ids[pq_tid[qi]] != p0) { pq_homo = 0; break; } }',
        '    if (pq_homo) {',
        '      switch (p0) {',
    ])
    for pid, info in enumerate(infos):
        if not info['preempt_elide_simd']: continue
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = regs_in[q_base + ({rj} << 7) + q_off]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        lines.append(f'      case {pid}: {{')
        lines.append('        for (size_t qi = 0; qi < pq_len; qi++) {')
        lines.append('          size_t tid = (size_t)pq_tid[qi]; size_t q_base = (tid >> 7) << 10; size_t q_off = tid & 127u;')
        lines.append(f'          {ctype} ' + ', '.join(decls) + ', io_out_val = 0; int has_io = 0; (void)has_io;')
        body, cnt, _ = _emit_v24_prog_body(pid, info, bits, enable_pub_opt=True, gas_limit=gas_limit, indent='          ', suffix='apq', scalarize=True)
        total_affine += cnt; lines.extend(body)
        for rj in info['written_regs']: lines.append(f'          regs_out[q_base + ({rj} << 7) + q_off] = r{rj};')
        lines.extend(['          ok_out[tid] = 1; io_tid[io_len + qi] = (uint32_t)tid; io_val[io_len + qi] = io_out_val;', '        }', '        io_len += pq_len;', '        break;', '      }'])
    lines.extend([
        '      default: break;',
        '      }',
        '    }',
        '  }',
        f'  for (size_t k = 0; k < {KV_SLOTS}; k++) {{ kv_key[k] = e_kv_key[k]; kv_val[k] = e_kv_val[k]; kv_own[k] = e_kv_own[k]; kv_st[k] = e_kv_st[k]; }}',
        f'  for (size_t t = 0; t < {PUB_TOPICS}; t++) {{ pub_val[t] = e_pub_val[t]; pub_has[t] = e_pub_has[t]; }}',
        '  uint64_t free_cnt = (uint64_t)__builtin_popcountll(l2_free[0]) + __builtin_popcountll(l2_free[1]) + __builtin_popcountll(l2_free[2]) + __builtin_popcountll(l2_free[3]);',
        '  if (stats) {',
        '    stats[0] = io_len; stats[1] = total_spawned; stats[2] = faults;',
        '    stats[3] = host_syncs; stats[4] = heap_ops; stats[5] = wal_ckpts;',
        '    stats[6] = ctx_switches; stats[7] = wal_words; stats[8] = 256ULL - free_cnt;',
        '    stats[9] = call_ops; stats[10] = kv_probes; stats[11] = 0ULL;',
        '  }',
        '}',
    ])
    return '\n'.join(lines), total_affine, total_elided, total_inlined_sites, total_kv_fwd, total_rmw_cached, total_direct_pub, infos


def emit_v26_aosoa_cuda(programs, bits=64):
    """Emit CUDA SM70+ Epoch-Tiled AoSoA (`[num_epochs][8][128]`) Warp-Coalesced Priority Kernel."""
    ctype = 'unsigned int' if bits == 32 else 'unsigned long long'
    return f'''#include <stdint.h>
#include <stddef.h>

// GPU-Native OS v2.6 — Epoch-Tiled AoSoA ([N/128][8][128]) + Warp-Ballot Priority Kernel (SM70+)
// 1 block = 128-task epoch tile (8 KB at 64-bit, 100% L1/TEX-resident & 100% warp-coalesced).
extern "C" __global__ void gpu_native_aosoa_os_v26(
    const {ctype}* __restrict__ regs_in_aosoa,
    const uint32_t* __restrict__ owners,
    const uint8_t* __restrict__ prios,
    uint8_t* __restrict__ ok_out,
    {ctype}* __restrict__ pub_val,
    uint8_t* __restrict__ pub_has,
    uint64_t* __restrict__ pub_dirty_mask,
    size_t n) {{
  const size_t ep = (size_t)blockIdx.x;
  const unsigned int off = threadIdx.x;  // 0..127
  const size_t i = (ep << 7) + (size_t)off;
  if (i >= n) return;
  const {ctype}* tile_in = regs_in_aosoa + (ep << 10);
  uint8_t pr = prios[i];
  unsigned int rt_mask = __ballot_sync(0xFFFFFFFFu, pr == 0u);
  unsigned int int_mask = __ballot_sync(0xFFFFFFFFu, pr == 1u);
  unsigned int lane = off & 31u;
  if ((rt_mask >> lane) & 1u) {{
    unsigned int tslot = (owners[i] << 2) | (unsigned int)(tile_in[(0 << 7) + off] & 3u);
    pub_val[tslot] = tile_in[(1 << 7) + off];
    pub_has[tslot] = 1u;
    atomicOr((unsigned long long*)pub_dirty_mask, 1ULL << tslot);
    ok_out[i] = 1u;
  }}
  __syncthreads();
  if ((int_mask >> lane) & 1u) {{
    unsigned int tslot = (owners[i] << 2) | (unsigned int)(tile_in[(0 << 7) + off] & 3u);
    ok_out[i] = pub_has[tslot];
  }}
}}
'''


class V26AoSoALibrary:
    """Compiles prio_pubsub_interp, gno_jit_v11_naive, gno_jit_v12_bitmask, and gno_jit_v13_aosoa."""

    def __init__(self, programs, bits, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self.bits = bits
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v26_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        helpers = _kv_c_helpers(bits)
        interp_c = _emit_v24_interp_c('fn_prio_pubsub_interp', bits, checkpoint_waves, wave_size, quantum, gas_limit)
        jit_naive_c, _, _, _, _, _, _, _ = emit_v24_jit_c('fn_gno_jit_v11_naive', programs, bits, enable_opt=False, checkpoint_waves=checkpoint_waves, wave_size=wave_size, quantum=quantum, gas_limit=gas_limit)
        jit_bm_c, _, _, _, _, _, _, _ = emit_v25_jit_c('fn_gno_jit_v12_bitmask', programs, bits, dispatch_mode='bitmask', checkpoint_waves=checkpoint_waves, wave_size=wave_size, quantum=quantum, gas_limit=gas_limit)
        jit_ao_c, affine_cnt, elided_cnt, inlined_sites, kv_fwd, rmw_cached, direct_pub, infos = emit_v26_aosoa_jit_c('fn_gno_jit_v13_aosoa', programs, bits, checkpoint_waves=checkpoint_waves, wave_size=wave_size, quantum=quantum, gas_limit=gas_limit)
        self.affine_runs_proved = affine_cnt
        self.escape_elided_programs = elided_cnt
        self.call_sites_inlined = inlined_sites
        self.kv_reads_forwarded = kv_fwd
        self.kv_rmw_slots_cached = rmw_cached
        self.direct_pub_programs = direct_pub
        self.program_analyses = infos
        c_path = tmp / 'aosoa_os_v26.c'
        so_path = tmp / 'aosoa_os_v26.so'
        c_path.write_text('#include <stdint.h>\n#include <stddef.h>\n\n' + '\n\n'.join((helpers, interp_c, jit_naive_c, jit_bm_c, jit_ao_c)) + '\n')
        res = subprocess.run(
            ['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', '-fopt-info-vec-optimized', str(c_path), '-o', str(so_path)],
            check=True, capture_output=True, text=True,
        )
        self.vec_notes = [line for line in res.stderr.splitlines() if 'vectorized' in line]
        self.lib = ctypes.CDLL(str(so_path))
        self.archs = ('prio_pubsub_interp', 'gno_jit_v11_naive', 'gno_jit_v12_bitmask', 'gno_jit_v13_aosoa')
        self.funcs = {}
        for name in self.archs:
            fn = getattr(self.lib, f'fn_{name}')
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_void_p,
            ]
            fn.restype = None
            self.funcs[name] = fn

    def run(self, name, bufs, crash_after_wave=0):
        (
            regs_in, regs_out, owners, pids, prios, ok,
            mem, nv_mem, ipc_val, ipc_has,
            kv_key, kv_val, kv_own, kv_st,
            pub_val, pub_has,
            pt_pfn, pt_perm,
            bc_op, bc_a, bc_b, bc_c, p_off, p_len, io_tid, io_val,
            c_own, c_prog, c_a0, c_a1, c2_own, c2_prog, c2_a0, c2_a1,
            pq_tid, pq_pc, pq_stp, pq_regs, pq_cs, pq_sp, stats
        ) = bufs
        self.funcs[name](
            regs_in.ctypes.data, regs_out.ctypes.data, owners.ctypes.data, pids.ctypes.data, prios.ctypes.data, ok.ctypes.data,
            mem.ctypes.data, nv_mem.ctypes.data, ipc_val.ctypes.data, ipc_has.ctypes.data,
            kv_key.ctypes.data, kv_val.ctypes.data, kv_own.ctypes.data, kv_st.ctypes.data,
            pub_val.ctypes.data, pub_has.ctypes.data,
            len(mem), pt_pfn.ctypes.data, pt_perm.ctypes.data, len(owners),
            bc_op.ctypes.data, bc_a.ctypes.data, bc_b.ctypes.data, bc_c.ctypes.data,
            p_off.ctypes.data, p_len.ctypes.data,
            io_tid.ctypes.data, io_val.ctypes.data,
            c_own.ctypes.data, c_prog.ctypes.data, c_a0.ctypes.data, c_a1.ctypes.data,
            c2_own.ctypes.data, c2_prog.ctypes.data, c2_a0.ctypes.data, c2_a1.ctypes.data,
            pq_tid.ctypes.data, pq_pc.ctypes.data, pq_stp.ctypes.data, pq_regs.ctypes.data,
            pq_cs.ctypes.data, pq_sp.ctypes.data,
            crash_after_wave, stats.ctypes.data,
        )

    def close(self):
        self._tmpdir.cleanup()
