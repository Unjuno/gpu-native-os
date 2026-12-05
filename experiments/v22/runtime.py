"""v2.2: Vectorized/Warp-Coalesced Chunked Dirty-WAL & Zero-Probe Same-Key KVFS (`gno_jit_v9`).

Solves the exact L1-resident scalar bit-scan bottleneck discovered in v2.1 (`gno_jit_v8`) from
first principles:
1. 16-Slot Cache-Line / Warp-Aligned Chunked Dirty-WAL (`uint32_t e_kv_chunk_dirty`, 32 chunks x 16 slots):
   - Replaces v2.1's scalar per-slot `uint64_t[8]` + `__builtin_ctzll` scattered flush loop with
     a single 32-bit chunk bitmap (`e_kv_chunk_dirty |= 1u << (slot >> 4)`).
   - At checkpoint/rollback, each dirty chunk flushes 16 contiguous slots via a fixed-bound loop
     that GCC auto-vectorizes to AVX-512 (and maps 1-to-1 to coalesced warp transactions on SM70+ GPUs),
     skipping clean chunks while eliminating scalar scatter overhead.
2. Static Same-Key Read-Modify-Write Slot-Caching (`prove_kv_rmw_slot_reuse_v22`):
   - When a `KV_PUT(r_key, r_val)` is strictly dominated by a `KV_GET(_, r_key)` on the same unmodified
     key register (with no intervening `KV_DEL` or potentially-faulting op after `KV_PUT`), `gno_jit_v9`
     caches the resolved slot index from `KV_GET` and commits `e_kv_val[_rmw_slot] = r_val` directly in
     O(1) — eliminating the second hash computation, second probe loop, AND shadow buffer staging!
3. Unified with all v1.4–v2.1 proofs + CUDA SM70+ Warp-Coalesced Chunked-WAL emitter (`emit_v22_kvfs_cuda`).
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

_v21_spec = importlib.util.spec_from_file_location('v21_runtime', str(Path(__file__).resolve().parents[1] / 'v21' / 'runtime.py'))
_v21 = importlib.util.module_from_spec(_v21_spec)
_v21_spec.loader.exec_module(_v21)

ProcessTask = _v14.ProcessTask
_split_basic_blocks_and_affine_runs = _v14._split_basic_blocks_and_affine_runs
compile_gno_v21 = _v21.compile_gno_v21
build_v21_kvfs_programs = _v21.build_v21_kvfs_programs
build_2level_page_tables = _v21.build_2level_page_tables
v21_os_reference = _v21.v21_os_reference
pack_v21_buffers = _v21.pack_v21_buffers
extract_kv_items = _v21.extract_kv_items
analyze_program_v21 = _v21.analyze_program_v21
_kv_c_helpers = _v21._kv_c_helpers
_emit_v21_interp_c = _v21._emit_v21_interp_c
emit_v21_jit_c = _v21.emit_v21_jit_c
MEM_WORDS = _v21.MEM_WORDS
KV_SLOTS = _v21.KV_SLOTS
KV_MASK = _v21.KV_MASK
KV_CHUNK_SHIFT = 4
KV_CHUNK_SIZE = 16
KV_NUM_CHUNKS = KV_SLOTS // KV_CHUNK_SIZE


def _written_reg_v22(op, a, b):
    if op in ('SET', 'MOV', 'ADD', 'SUB', 'ADDI', 'MULI', 'XOR', 'ANDI', 'SHR', 'LOAD', 'SYS_ALLOC', 'HLOAD', 'SYS_IPC_RECV', 'KV_GET'):
        return a
    if op in ('XADD', 'CAS'):
        return b
    return None


def analyze_program_v22(orig_prog, quantum=24, gas_limit=96):
    """Extend v2.1 static analysis with Same-Key RMW Slot-Reuse & Fault-Free Direct-Commit KV proof."""
    info = analyze_program_v21(orig_prog, quantum=quantum, gas_limit=gas_limit, enable_kv_opt=True)
    eff_prog = info['effective_prog']
    info['rmw_slot_reuse_pairs'] = {}  # put_pc -> get_pc
    info['direct_kv_commit'] = False

    if info['always_traps'] or any(op in ('JZ', 'JNZ', 'JMP', 'CALL', 'RET', 'KV_DEL') for op, _, _, _ in eff_prog):
        return info

    # 1. Check if straight-line KV_PUT is strictly dominated by KV_GET on same unmodified key reg
    #    AND no potentially-faulting op executes AFTER the KV_PUT (sound direct-commit ACID proof).
    last_get_by_kreg = {}  # kreg -> get_pc
    validated_heap_regs = set()
    rmw_pairs = {}
    first_put_pc = None

    for pc, (op, a, b, _) in enumerate(eff_prog):
        if op == 'HLOAD':
            validated_heap_regs.add(b)
        elif op == 'KV_GET':
            last_get_by_kreg[b] = pc
            w = a
            last_get_by_kreg = {kr: gpc for kr, gpc in last_get_by_kreg.items() if kr != w}
            validated_heap_regs.discard(w)
            continue
        elif op == 'KV_PUT':
            if first_put_pc is None:
                first_put_pc = pc
            if a in last_get_by_kreg:
                rmw_pairs[pc] = last_get_by_kreg[a]
            continue
        w = _written_reg_v22(op, a, b)
        if w is not None:
            last_get_by_kreg = {kr: gpc for kr, gpc in last_get_by_kreg.items() if kr != w}
            validated_heap_regs.discard(w)

    if first_put_pc is not None and rmw_pairs:
        # Verify ZERO potentially-faulting instructions after first_put_pc
        safe_after = True
        for pc in range(first_put_pc + 1, len(eff_prog)):
            op, a, b, _ = eff_prog[pc]
            if op in ('LOAD', 'STORE', 'XADD', 'CAS', 'SYS_ALLOC', 'SYS_FREE', 'KV_GET', 'KV_DEL', 'SYS_IPC_SEND', 'SYS_IPC_RECV'):
                safe_after = False
                break
            if op == 'HSTORE' and a not in validated_heap_regs:
                safe_after = False
                break
            if op == 'HLOAD' and b not in validated_heap_regs:
                safe_after = False
                break
        if safe_after and info['gas_safe']:
            info['rmw_slot_reuse_pairs'] = rmw_pairs
            info['direct_kv_commit'] = True

    return info


def _emit_v22_prog_body(pid, info, bits, gas_limit=96, indent='          ', suffix='', scalarize=True):
    """Emit zero-spill C11 body for v2.2 (`gno_jit_v9`: chunked dirty-WAL + RMW slot-caching + direct commit)."""
    ctype = _c_type(bits)
    if info['always_traps']:
        return [f'{indent}ok = 0;'], 0, 0

    prog = info['effective_prog']
    elide_reg = info['elidable_alloc_reg']
    elided_cnt = 1 if elide_reg is not None else 0
    rmw_pairs = info['rmw_slot_reuse_pairs']
    rmw_get_pcs = set(rmw_pairs.values())
    direct_kv = info['direct_kv_commit']
    targets, segs = _split_basic_blocks_and_affine_runs(prog)
    for op, a, _, _ in prog:
        if op == 'JMP':
            targets.add(a)

    need_gas = not info['gas_safe']
    needs_shadow = (info['writes_mem'] > 1) or (info['has_branch'] and info['writes_mem'] > 0)
    has_ipc_send = any(op == 'SYS_IPC_SEND' for op, _, _, _ in prog)
    uses_real_heap = info['has_heap'] and (elide_reg is None)
    needs_kv_shadow = info['has_kv_write'] and (not direct_kv)
    use_scalar_io = scalarize and (info['io_count'] <= 1)
    use_scalar_spawn = scalarize and (info['spawn_count'] == 1)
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
    if needs_kv_shadow:
        lines.append(f'{indent}{ctype} skv_k[4], skv_v[4]; uint8_t skv_del[4]; int skv_n = 0;')
    for gpc in sorted(rmw_get_pcs):
        lines.append(f'{indent}int rmw_slot_{gpc} = -1;')

    lbl = lambda pc: f'L9_p{pid}{suffix}_{pc}'
    fail_lbl = f'L9_end_{pid}{suffix}'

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
                    if not ok: raise AssertionError(f'v22 affine proof failed: {ce}')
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

    if any(op == 'JMP' for op, _, _, _ in prog):
        segs = [('OP', i, ins) for i, ins in enumerate(prog)]

    for kind, pc, payload in segs:
        if pc in targets: lines.append(f'{indent}{lbl(pc)}:')
        if kind == 'AFFINE':
            ok, ce = verify_affine_basis(payload, bits)
            if not ok: raise AssertionError(f'v22 affine proof failed: {ce}')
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
            elif op == 'JMP': lines.append(f'{indent}goto {lbl(a)};')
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
            elif op == 'KV_GET':
                lines.append(f'{indent}{{ {ctype} _key = r{b}; int _f = 0; {ctype} _v = 0;')
                if needs_kv_shadow:
                    lines.append(f'{indent}  for (int _k = skv_n - 1; _k >= 0; _k--) if (skv_k[_k] == _key) {{ if (skv_del[_k]) _f = -1; else {{ _v = skv_v[_k]; _f = 1; }} kv_probes++; break; }}')
                lines.append(f'{indent}  if (_f == 0) {{ int _sl = kv_find_slot_{bits}(e_kv_key, e_kv_own, e_kv_st, own, _key, &kv_probes); if (_sl >= 0) {{ _v = e_kv_val[_sl]; _f = 1;' + (f' rmw_slot_{pc} = _sl;' if pc in rmw_get_pcs else '') + ' } }')
                lines.append(f'{indent}  if (_f != 1) {{ ok = 0; goto {fail_lbl}; }} r{a} = _v; }}')
            elif op == 'KV_PUT':
                if direct_kv and (pc in rmw_pairs):
                    gpc = rmw_pairs[pc]
                    lines.append(f'{indent}e_kv_val[rmw_slot_{gpc}] = r{b}; e_kv_chunk_dirty |= (1u << ((unsigned)rmw_slot_{gpc} >> {KV_CHUNK_SHIFT}));')
                elif direct_kv:
                    lines.append(f'{indent}{{ int _sl = kv_upsert_slot_{bits}(e_kv_key, e_kv_val, e_kv_own, e_kv_st, own, r{a}, r{b}, &kv_probes); if (_sl >= 0) e_kv_chunk_dirty |= (1u << ((unsigned)_sl >> {KV_CHUNK_SHIFT})); }}')
                else:
                    lines.append(f'{indent}skv_k[skv_n] = r{a}; skv_v[skv_n] = r{b}; skv_del[skv_n] = 0; skv_n++;')
            elif op == 'KV_DEL':
                lines.append(f'{indent}{{ {ctype} _key = r{a}; int _ex = 0;')
                lines.append(f'{indent}  for (int _k = skv_n - 1; _k >= 0; _k--) if (skv_k[_k] == _key) {{ _ex = skv_del[_k] ? -1 : 1; break; }}')
                lines.append(f'{indent}  if (_ex == 0) {{ int _sl = kv_find_slot_{bits}(e_kv_key, e_kv_own, e_kv_st, own, _key, &kv_probes); if (_sl >= 0) _ex = 1; }}')
                lines.append(f'{indent}  if (_ex != 1) {{ ok = 0; goto {fail_lbl}; }} skv_k[skv_n] = _key; skv_v[skv_n] = 0; skv_del[skv_n] = 1; skv_n++; }}')
            elif op == 'SYS_IO':
                if use_scalar_io: lines.append(f'{indent}io_out_val = r{a}; has_io = 1;')
                else: lines.append(f'{indent}sio_v[sio_n++] = r{a};')
            elif op == 'SYS_SPAWN':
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
    if needs_kv_shadow:
        lines.append(f'{indent}if (ok) {{ for (int _k = 0; _k < skv_n; _k++) {{ int _sl = -1; if (skv_del[_k]) {{ _sl = kv_find_slot_{bits}(e_kv_key, e_kv_own, e_kv_st, own, skv_k[_k], &kv_probes); if (_sl >= 0) e_kv_st[_sl] = 2u; }} else {{ _sl = kv_upsert_slot_{bits}(e_kv_key, e_kv_val, e_kv_own, e_kv_st, own, skv_k[_k], skv_v[_k], &kv_probes); }} if (_sl >= 0) e_kv_chunk_dirty |= (1u << ((unsigned)_sl >> {KV_CHUNK_SHIFT})); }} }}')
    return lines, affine_proved, elided_cnt


def emit_v22_jit_c(func_name, programs, bits, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96, max_owners=16):
    """Emit unified v2.2 Persistent KVFS JIT (`gno_jit_v9`)."""
    ctype = _c_type(bits)
    infos = [analyze_program_v22(p, quantum=quantum, gas_limit=gas_limit) for p in programs]
    trap_bm = sum((1 << pid) for pid, inf in enumerate(infos) if inf['always_traps'])
    elide_bm = sum((1 << pid) for pid, inf in enumerate(infos) if inf['preempt_elide_simd'])
    total_affine, total_elided = 0, 0
    total_inlined_sites = sum(inf['call_sites_inlined'] for inf in infos)
    total_kv_fwd = sum(inf['kv_forwarded'] for inf in infos)
    total_rmw_cached = sum(len(inf['rmw_slot_reuse_pairs']) for inf in infos)

    lines = [
        f'void {func_name}(',
        f'    const {ctype} * restrict regs_in, {ctype} * restrict regs_out,',
        '    const uint32_t * restrict owners, const uint8_t * restrict prog_ids, uint8_t * restrict ok_out,',
        f'    {ctype} * restrict mem, {ctype} * restrict nv_mem,',
        f'    {ctype} * restrict ipc_val, uint8_t * restrict ipc_has,',
        f'    {ctype} * restrict kv_key, {ctype} * restrict kv_val, uint32_t * restrict kv_own, uint8_t * restrict kv_st,',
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
        f'  {ctype} e_kv_key[{KV_SLOTS}], e_kv_val[{KV_SLOTS}], nv_kv_key[{KV_SLOTS}], nv_kv_val[{KV_SLOTS}];',
        f'  uint32_t e_kv_own[{KV_SLOTS}], nv_kv_own[{KV_SLOTS}]; uint8_t e_kv_st[{KV_SLOTS}], nv_kv_st[{KV_SLOTS}];',
        '  uint64_t e_dirty[4] = {0,0,0,0}, e_heap_dirty[4] = {0,0,0,0}, e_ipc_dirty[4] = {0,0,0,0};',
        '  uint32_t e_kv_chunk_dirty = 0u;',
        '  for (size_t m = 0; m < 256; m++) { e_mem[m] = mem[m]; nv_mem[m] = mem[m]; e_heap[m] = 0; nv_heap[m] = 0; e_ipc_val[m] = ipc_val[m]; nv_ipc_val[m] = ipc_val[m]; e_ipc_has[m] = ipc_has[m]; nv_ipc_has[m] = ipc_has[m]; }',
        f'  for (size_t k = 0; k < {KV_SLOTS}; k++) {{ e_kv_key[k] = kv_key[k]; nv_kv_key[k] = kv_key[k]; e_kv_val[k] = kv_val[k]; nv_kv_val[k] = kv_val[k]; e_kv_own[k] = kv_own[k]; nv_kv_own[k] = kv_own[k]; e_kv_st[k] = kv_st[k]; nv_kv_st[k] = kv_st[k]; }}',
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

    for pid, info in enumerate(infos):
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
        body, cnt, elc = _emit_v22_prog_body(pid, info, bits, gas_limit=gas_limit, indent='          ', suffix='h', scalarize=True)
        total_affine += cnt; total_elided += elc
        lines.extend(body)
        lines.append('          ok_out[i] = (uint8_t)ok;')
        lines.append('          if (ok) {')
        for rj in info['written_regs']:
            if rj == info['elidable_alloc_reg']: continue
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
    for pid, info in enumerate(infos):
        lines.append(f'        case {pid}: {{')
        if info['always_traps']: lines.extend(['          ok_out[i] = 0; faults++; break;', '        }']); continue
        if info['preempt_elide_simd']: lines.extend(['          pq_tid[pq_len++] = (uint32_t)i; break;', '        }']); continue
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = regs_in[{rj} * n + i]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        if decls: lines.append(f'          {ctype} ' + ', '.join(decls) + ';')
        lines.append(f'          {ctype} sio_v[4]; int sio_n = 0;')
        if info['has_spawn']: lines.append(f'          uint8_t sp_pid[4]; {ctype} sp_a0[4], sp_a1[4]; int sp_n = 0;')
        lines.append('          int ok = 1;')
        body, _, _ = _emit_v22_prog_body(pid, info, bits, gas_limit=gas_limit, indent='          ', suffix='m', scalarize=False)
        lines.extend(body)
        lines.append('          ok_out[i] = (uint8_t)ok;')
        lines.append('          if (ok) {')
        for rj in info['written_regs']:
            if rj == info['elidable_alloc_reg']: continue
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
        body, _, _ = _emit_v22_prog_body(200 + pid, info, bits, gas_limit=gas_limit, indent='              ', suffix='ch', scalarize=True)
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
        body, _, _ = _emit_v22_prog_body(300 + pid, info, bits, gas_limit=gas_limit, indent='              ', suffix='cm', scalarize=False)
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
        '      uint32_t cd = e_kv_chunk_dirty; e_kv_chunk_dirty = 0u;',
        '      while (cd) {',
        '        int ch = __builtin_ctz(cd); size_t base = (size_t)ch << 4;',
        '        for (size_t k = 0; k < 16; k++) {',
        '          size_t idx = base + k;',
        '          kv_key[idx] = e_kv_key[idx]; kv_val[idx] = e_kv_val[idx]; kv_own[idx] = e_kv_own[idx]; kv_st[idx] = e_kv_st[idx];',
        '          nv_kv_key[idx] = e_kv_key[idx]; nv_kv_val[idx] = e_kv_val[idx]; nv_kv_own[idx] = e_kv_own[idx]; nv_kv_st[idx] = e_kv_st[idx];',
        '        }',
        '        wal_words += 48; cd &= (cd - 1u);',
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
        '      uint32_t cd = e_kv_chunk_dirty; e_kv_chunk_dirty = 0u;',
        '      while (cd) {',
        '        int ch = __builtin_ctz(cd); size_t base = (size_t)ch << 4;',
        '        for (size_t k = 0; k < 16; k++) {',
        '          size_t idx = base + k;',
        '          e_kv_key[idx] = nv_kv_key[idx]; e_kv_val[idx] = nv_kv_val[idx]; e_kv_own[idx] = nv_kv_own[idx]; e_kv_st[idx] = nv_kv_st[idx];',
        '        }',
        '        cd &= (cd - 1u);',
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
    for pid, info in enumerate(infos):
        if not info['preempt_elide_simd']: continue
        all_r = sorted(set(info['read_regs']) | set(info['written_regs']))
        decls = [f'r{rj} = regs_in[{rj} * n + tid]' if rj in info['read_regs'] else f'r{rj} = 0' for rj in all_r]
        lines.append(f'      case {pid}: {{')
        lines.append('        for (size_t qi = 0; qi < pq_len; qi++) {')
        lines.append('          size_t tid = (size_t)pq_tid[qi];')
        lines.append(f'          {ctype} ' + ', '.join(decls) + ', io_out_val = 0; int has_io = 0; (void)has_io;')
        body, cnt, _ = _emit_v22_prog_body(pid, info, bits, gas_limit=gas_limit, indent='          ', suffix='pq', scalarize=True)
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
        '    stats[9] = call_ops; stats[10] = kv_probes;',
        '  }',
        '}',
    ])
    return '\n'.join(lines), total_affine, total_elided, total_inlined_sites, total_kv_fwd, total_rmw_cached, infos


def emit_v22_kvfs_cuda(programs, bits=64):
    """Emit CUDA SM70+ Warp-Coalesced 16-Slot Chunked Dirty-WAL KVFS Kernel."""
    ctype = 'unsigned int' if bits == 32 else 'unsigned long long'
    return f'''#include <stdint.h>
#include <stddef.h>

// GPU-Native OS v2.2 — Warp-Coalesced 16-Slot Chunked Dirty-WAL KVFS Kernel (SM70+)
extern "C" __global__ void gpu_native_chunked_kvfs_os_v22(
    const {ctype}* __restrict__ regs_in_soa,
    const uint32_t* __restrict__ owners,
    const uint8_t* __restrict__ prog_ids,
    uint8_t* __restrict__ ok_out,
    {ctype}* __restrict__ kv_key,
    {ctype}* __restrict__ kv_val,
    {ctype}* __restrict__ nv_kv_val,
    size_t n) {{
  __shared__ unsigned int s_chunk_dirty;
  const unsigned int tid = threadIdx.x;
  if (tid == 0u) s_chunk_dirty = 0u;
  __syncthreads();
  size_t i = (size_t)blockIdx.x * blockDim.x + tid;
  if (i < n && prog_ids[i] == 2u) {{
    unsigned int own = owners[i];
    {ctype} key = regs_in_soa[0 * n + i];
    unsigned int slot = (unsigned int)((((unsigned long long)key * 2654435761ULL) ^ ((unsigned long long)own << 7)) & {KV_MASK}u);
    kv_key[slot] = key; kv_val[slot] = regs_in_soa[2 * n + i];
    atomicOr(&s_chunk_dirty, 1u << (slot >> 4));
    ok_out[i] = 1u;
  }}
  __syncthreads();
  // Warp-coalesced 16-slot chunked WAL flush: 16 lanes flush 1 dirty chunk in parallel!
  unsigned int cd = s_chunk_dirty;
  while (cd) {{
    unsigned int ch = (unsigned int)(__ffs((int)cd) - 1);
    if (tid < 16u) {{
      unsigned int idx = (ch << 4) | tid;
      nv_kv_val[idx] = kv_val[idx];
    }}
    cd &= (cd - 1u);
  }}
}}
'''


class V22ChunkedKVFSLibrary:
    """Compiles kvfs_interp, gno_jit_v8 (v2.1 baseline), and gno_jit_v9 (v2.2 chunked WAL + RMW slot-cache)."""

    def __init__(self, programs, bits, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96):
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required')
        self.bits = bits
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v22_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        helpers = _kv_c_helpers(bits)
        interp_c = _emit_v21_interp_c('fn_kvfs_interp', bits, checkpoint_waves, wave_size, quantum, gas_limit)
        jit8_c, _, _, _, _, _ = emit_v21_jit_c('fn_gno_jit_v8', programs, bits, checkpoint_waves, wave_size, quantum, gas_limit, enable_kv_opt=True)
        jit9_c, affine_cnt, elided_cnt, inlined_sites, kv_fwd, rmw_cached, infos = emit_v22_jit_c('fn_gno_jit_v9', programs, bits, checkpoint_waves, wave_size, quantum, gas_limit)
        self.affine_runs_proved = affine_cnt
        self.escape_elided_programs = elided_cnt
        self.call_sites_inlined = inlined_sites
        self.kv_reads_forwarded = kv_fwd
        self.kv_rmw_slots_cached = rmw_cached
        self.program_analyses = infos
        c_path = tmp / 'chunked_kvfs_v22.c'
        so_path = tmp / 'chunked_kvfs_v22.so'
        c_path.write_text('#include <stdint.h>\n#include <stddef.h>\n\n' + '\n\n'.join((helpers, interp_c, jit8_c, jit9_c)) + '\n')
        res = subprocess.run(
            ['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', '-fopt-info-vec-optimized', str(c_path), '-o', str(so_path)],
            check=True, capture_output=True, text=True,
        )
        self.vec_notes = [line for line in res.stderr.splitlines() if 'vectorized' in line]
        self.lib = ctypes.CDLL(str(so_path))
        self.archs = ('kvfs_interp', 'gno_jit_v8', 'gno_jit_v9')
        self.funcs = {}
        for name in self.archs:
            fn = getattr(self.lib, f'fn_{name}')
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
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
            regs_in, regs_out, owners, pids, ok, mem, nv_mem, ipc_val, ipc_has,
            kv_key, kv_val, kv_own, kv_st, pt_pfn, pt_perm,
            bc_op, bc_a, bc_b, bc_c, p_off, p_len, io_tid, io_val,
            c_own, c_prog, c_a0, c_a1, c2_own, c2_prog, c2_a0, c2_a1,
            pq_tid, pq_pc, pq_stp, pq_regs, pq_cs, pq_sp, stats
        ) = bufs
        self.funcs[name](
            regs_in.ctypes.data, regs_out.ctypes.data, owners.ctypes.data, pids.ctypes.data, ok.ctypes.data,
            mem.ctypes.data, nv_mem.ctypes.data, ipc_val.ctypes.data, ipc_has.ctypes.data,
            kv_key.ctypes.data, kv_val.ctypes.data, kv_own.ctypes.data, kv_st.ctypes.data,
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
