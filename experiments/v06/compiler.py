"""v06: Exact modular algebraic IR, affine basis prover, and native C11 (AoS/SoA + tiled scan) codegen."""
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

from machine import AFFINE, REGS, matrix
from transactions import Task, READ, WRITE, validate, reference


@dataclass(frozen=True)
class CompilePlan:
    layout: str = 'soa'          # 'aos' or 'soa'
    tile_size: int = 256         # L1-cache tile size for SoA/AoS loops
    fusion: str = 'full'         # 'none', 'half', 'full'
    split_scan: bool = True      # phase-split SIMD prefix/suffix + O(n) scan for single-XADD
    live_io: bool = True         # load/store only live registers (dead-register I/O elimination)


VALID_LAYOUTS = ('aos', 'soa')
VALID_TILES = (32, 64, 128, 256, 512, 1024, 4096)
VALID_FUSIONS = ('none', 'half', 'full')
VALID_UNROLLS = (1, 2, 4)


def validate_plan(plan):
    if (
        plan.layout not in VALID_LAYOUTS
        or plan.tile_size not in VALID_TILES
        or plan.fusion not in VALID_FUSIONS
        or type(plan.split_scan) is not bool
        or type(plan.live_io) is not bool
    ):
        raise ValueError(f'invalid CompilePlan: {plan}')


def affine_runs_v04(code):
    """Return maximal contiguous (start, end) spans of AFFINE opcodes in v04 4-tuple code."""
    runs = []
    start = None
    for i, (op, *_) in enumerate(code):
        if op in AFFINE and start is None:
            start = i
        elif op not in AFFINE and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(code)))
    return runs


def partition_code(code, fusion):
    """Partition code into a sequence of ('affine', ops_slice) or ('op', inst) IR nodes."""
    if fusion == 'none':
        return tuple(('op', inst) for inst in code)
    runs = {s: e for s, e in affine_runs_v04(code)}
    ir = []
    i = 0
    while i < len(code):
        if i in runs:
            e = runs[i]
            if fusion == 'half' and (e - i) >= 4:
                mid = (i + e) // 2
                ir.append(('affine', code[i:mid]))
                ir.append(('affine', code[mid:e]))
            else:
                ir.append(('affine', code[i:e]))
            i = e
        else:
            ir.append(('op', code[i]))
            i += 1
    return tuple(ir)


def affine_to_sparse_terms(ops, bits):
    """Collapse an affine op sequence into exact sparse modular linear combinations over Z/(2^bits)."""
    mat = matrix(tuple(x[:3] for x in ops), bits)
    eye = np.eye(REGS + 1, dtype=mat.dtype)
    changed = [int(r) for r in np.flatnonzero(np.any(mat != eye, axis=1))]
    assert REGS not in changed, 'homogeneous coordinate must remain invariant'
    terms = []
    for dst in changed:
        row_terms = []
        for src in range(REGS):
            coeff = int(mat[dst, src])
            if coeff != 0:
                row_terms.append((src, coeff))
        const = int(mat[dst, REGS])
        terms.append((dst, tuple(row_terms), const))
    return tuple(terms)


def verify_affine_basis(ops, bits):
    """Mathematical equivalence proof over Z/(2^bits) via all 9 affine basis states {0, e_0..e_7}.

    Because any affine map f: (Z/2^w)^8 -> (Z/2^w)^8 is uniquely determined by f(0) and f(e_j),
    exact agreement on these 9 states proves equivalence for all 2^(8*bits) register inputs.
    """
    mask = (1 << bits) - 1
    sparse = affine_to_sparse_terms(ops, bits)
    basis = [[0] * REGS] + [[1 if j == k else 0 for j in range(REGS)] for k in range(REGS)]
    for vec in basis:
        # Independent scalar evaluation
        r_ref = list(vec)
        for op, a, b, _ in ops:
            if op == 'SET':
                r_ref[a] = b
            elif op == 'MOV':
                r_ref[a] = r_ref[b]
            elif op == 'ADD':
                r_ref[a] = (r_ref[a] + r_ref[b]) & mask
            elif op == 'SUB':
                r_ref[a] = (r_ref[a] - r_ref[b]) & mask
            elif op == 'ADDI':
                r_ref[a] = (r_ref[a] + b) & mask
            elif op == 'MULI':
                r_ref[a] = (r_ref[a] * b) & mask
            else:
                raise ValueError(f'non-affine op: {op}')

        # Sparse collapsed evaluation
        r_opt = list(vec)
        updates = {}
        for dst, row_terms, const in sparse:
            acc = const
            for src, coeff in row_terms:
                acc = (acc + coeff * r_opt[src]) & mask
            updates[dst] = acc
        for dst, val in updates.items():
            r_opt[dst] = val

        if r_ref != r_opt:
            return False, (vec, r_ref, r_opt)
    return True, None



def _used_and_written_regs(code):
    """Conservative exact set of registers read or written by a v04 transaction."""
    read_regs = set()
    written_regs = set()
    for op, a, b, c in code:
        if op == 'SET':
            written_regs.add(a)
        elif op == 'MOV':
            read_regs.add(b)
            written_regs.add(a)
        elif op in ('ADD', 'SUB', 'XOR'):
            read_regs.add(a)
            read_regs.add(b)
            written_regs.add(a)
        elif op in ('ADDI', 'MULI', 'ANDI'):
            read_regs.add(a)
            written_regs.add(a)
        elif op == 'LOAD':
            read_regs.add(b)
            written_regs.add(a)
        elif op == 'STORE':
            read_regs.add(a)
            read_regs.add(b)
        elif op == 'XADD':
            read_regs.add(a)
            read_regs.add(b)
            written_regs.add(b)
        elif op == 'CAS':
            read_regs.add(a)
            read_regs.add(b)
            read_regs.add(c)
            written_regs.add(b)
    # Any register read OR written is loaded if read; only written_regs ever need writeback.
    # For safety in affine blocks, load any register in read_regs | written_regs.
    live_load = sorted(read_regs | written_regs)
    live_store = sorted(written_regs)
    return live_load, live_store

def _is_single_xadd(code):
    memops = [(i, op) for i, (op, *_) in enumerate(code) if op in ('LOAD', 'STORE', 'XADD', 'CAS')]
    return (len(memops) == 1 and memops[0][1] == 'XADD'), (memops[0][0] if memops else -1)


def _c_type(bits):
    return 'uint32_t' if bits == 32 else 'uint64_t'


def _c_lit(val, bits):
    return f'{val}u' if bits == 32 else f'{val}ULL'


def _emit_ir_reg_ops(ir, bits, prefix='r'):
    """Emit C statements operating on scalar register variables r0..r7."""
    ctype = _c_type(bits)
    lines = []
    tmp_id = 0
    for kind, payload in ir:
        if kind == 'affine':
            ok, ce = verify_affine_basis(payload, bits)
            if not ok:
                raise AssertionError(f'affine basis proof failed: {ce}')
            sparse = affine_to_sparse_terms(payload, bits)
            if not sparse:
                continue
            tmps = []
            for dst, row_terms, const in sparse:
                parts = []
                for src, coeff in row_terms:
                    if coeff == 1:
                        parts.append(f'{prefix}{src}')
                    else:
                        parts.append(f'({_c_lit(coeff, bits)} * {prefix}{src})')
                if const != 0 or not parts:
                    parts.append(_c_lit(const, bits))
                expr = ' + '.join(parts)
                tname = f't_{tmp_id}_{dst}'
                lines.append(f'    {ctype} {tname} = ({ctype})({expr});')
                tmps.append((dst, tname))
            for dst, tname in tmps:
                lines.append(f'    {prefix}{dst} = {tname};')
            tmp_id += 1
        else:
            op, a, b, c = payload
            if op == 'SET':
                lines.append(f'    {prefix}{a} = {_c_lit(b, bits)};')
            elif op == 'MOV':
                lines.append(f'    {prefix}{a} = {prefix}{b};')
            elif op == 'ADD':
                lines.append(f'    {prefix}{a} = ({ctype})({prefix}{a} + {prefix}{b});')
            elif op == 'SUB':
                lines.append(f'    {prefix}{a} = ({ctype})({prefix}{a} - {prefix}{b});')
            elif op == 'ADDI':
                lines.append(f'    {prefix}{a} = ({ctype})({prefix}{a} + {_c_lit(b, bits)});')
            elif op == 'MULI':
                lines.append(f'    {prefix}{a} = ({ctype})({prefix}{a} * {_c_lit(b, bits)});')
            elif op == 'XOR':
                lines.append(f'    {prefix}{a} ^= {prefix}{b};')
            elif op == 'ANDI':
                lines.append(f'    {prefix}{a} &= {_c_lit(b, bits)};')
            else:
                raise ValueError(f'unexpected memory op in pure register section: {op}')
    return lines


def emit_c_kernel(func_name, code, bits, plan):
    """Generate a self-contained C11 kernel implementing exact v04 transaction semantics."""
    validate_plan(plan)
    ctype = _c_type(bits)
    is_xadd, xadd_pos = _is_single_xadd(code)
    use_split_scan = plan.split_scan and is_xadd

    lines = []
    if plan.layout == 'aos':
        sig = (
            f'void {func_name}({ctype} * restrict regs, const uint32_t * restrict owners, '
            f'uint8_t * restrict ok_out, {ctype} * restrict mem, size_t mem_len, '
            f'const uint8_t * restrict acl, size_t n)'
        )
    else:
        # SoA: regs is REGS * n contiguous array, register j at regs[j * n + i]
        sig = (
            f'void {func_name}({ctype} * restrict regs, const uint32_t * restrict owners, '
            f'uint8_t * restrict ok_out, {ctype} * restrict mem, size_t mem_len, '
            f'const uint8_t * restrict acl, size_t n)'
        )

    lines.append(sig + ' {')

    if use_split_scan:
        # Phase-split tiled execution:
        # Phase 1: pure prefix register ops across tile (vectorizable!)
        # Phase 2: O(tile) ACL check + exact ordered XADD update on mem (zero replays, zero sort!)
        # Phase 3: pure suffix register ops across tile (vectorizable!), preserving initial regs on fault
        _, addr_reg, val_reg, _ = code[xadd_pos]
        pre_ir = partition_code(code[:xadd_pos], plan.fusion)
        post_ir = partition_code(code[xadd_pos + 1:], plan.fusion)
        tile = plan.tile_size

        lines.append(f'  {ctype} tile_r[{REGS}][{tile}];')
        lines.append(f'  uint8_t tile_ok[{tile}];')
        lines.append(f'  for (size_t base = 0; base < n; base += {tile}) {{')
        lines.append(f'    size_t len = (n - base < {tile}) ? (n - base) : {tile};')

        # Phase 1: load & compute prefix into L1-resident SoA tile buffer
        lines.append('    for (size_t k = 0; k < len; k++) {')
        lines.append('      size_t i = base + k;')
        load_regs, store_regs = _used_and_written_regs(code) if plan.live_io else (list(range(REGS)), list(range(REGS)))
        if plan.layout == 'aos':
            for j in load_regs:
                lines.append(f'      {ctype} r{j} = regs[i * {REGS} + {j}];')
        else:
            for j in load_regs:
                lines.append(f'      {ctype} r{j} = regs[{j} * n + i];')
        for ln in _emit_ir_reg_ops(pre_ir, bits):
            lines.append('  ' + ln)
        for j in load_regs:
            lines.append(f'      tile_r[{j}][k] = r{j};')
        lines.append('    }')

        # Phase 2: exact ACL check + ordered modular XADD (segmented prefix sum in O(tile))
        lines.append('    for (size_t k = 0; k < len; k++) {')
        lines.append('      size_t i = base + k;')
        lines.append(f'      {ctype} addr = tile_r[{addr_reg}][k];')
        lines.append('      uint32_t own = owners[i];')
        lines.append('      if (addr >= mem_len || (acl[(size_t)own * mem_len + (size_t)addr] & 3u) != 3u) {')
        lines.append('        tile_ok[k] = 0;')
        lines.append('      } else {')
        lines.append('        tile_ok[k] = 1;')
        lines.append('        {0} old = mem[(size_t)addr];'.format(ctype))
        lines.append(f'        mem[(size_t)addr] = ({ctype})(old + tile_r[{val_reg}][k]);')
        lines.append(f'        tile_r[{val_reg}][k] = old;')
        lines.append('      }')
        lines.append('    }')

        # Phase 3: suffix register ops & commit back only for valid tasks
        lines.append('    for (size_t k = 0; k < len; k++) {')
        lines.append('      size_t i = base + k;')
        lines.append('      uint8_t good = tile_ok[k];')
        lines.append('      ok_out[i] = good;')
        lines.append('      if (!good) continue;')
        for j in load_regs:
            lines.append(f'      {ctype} r{j} = tile_r[{j}][k];')
        for ln in _emit_ir_reg_ops(post_ir, bits):
            lines.append('  ' + ln)
        if plan.layout == 'aos':
            for j in store_regs:
                lines.append(f'      regs[i * {REGS} + {j}] = r{j};')
        else:
            for j in store_regs:
                lines.append(f'      regs[{j} * n + i] = r{j};')
        lines.append('    }')
        lines.append('  }')
        lines.append('}')
        return '\n'.join(lines)

    # General transactional kernel (supports arbitrary LOAD, STORE, XADD, CAS, multiple memory ops, rollback)
    ir = partition_code(code, plan.fusion)
    max_writes = sum(1 for op, *_ in code if op in ('STORE', 'XADD', 'CAS'))
    has_mem = any(op in ('LOAD', 'STORE', 'XADD', 'CAS') for op, *_ in code)

    load_regs, store_regs = _used_and_written_regs(code) if plan.live_io else (list(range(REGS)), list(range(REGS)))
    lines.append('  for (size_t i = 0; i < n; i++) {')
    if plan.layout == 'aos':
        for j in load_regs:
            lines.append(f'    {ctype} r{j} = regs[i * {REGS} + {j}];')
    else:
        for j in load_regs:
            lines.append(f'    {ctype} r{j} = regs[{j} * n + i];')
    if has_mem:
        lines.append('    uint32_t own = owners[i];')
        lines.append('    const uint8_t *own_acl = acl + (size_t)own * mem_len;')
    if max_writes > 0:
        lines.append(f'    size_t w_addr[{max_writes}];')
        lines.append(f'    {ctype} w_val[{max_writes}];')
        lines.append('    int w_cnt = 0;')
    lines.append('    uint8_t good = 1;')

    tmp_id = 0
    for kind, payload in ir:
        if kind == 'affine':
            ok, ce = verify_affine_basis(payload, bits)
            if not ok:
                raise AssertionError(f'affine basis proof failed: {ce}')
            sparse = affine_to_sparse_terms(payload, bits)
            if not sparse:
                continue
            tmps = []
            for dst, row_terms, const in sparse:
                parts = []
                for src, coeff in row_terms:
                    parts.append(f'r{src}' if coeff == 1 else f'({_c_lit(coeff, bits)} * r{src})')
                if const != 0 or not parts:
                    parts.append(_c_lit(const, bits))
                tname = f't_{tmp_id}_{dst}'
                lines.append(f'    {ctype} {tname} = ({ctype})({" + ".join(parts)});')
                tmps.append((dst, tname))
            for dst, tname in tmps:
                lines.append(f'    r{dst} = {tname};')
            tmp_id += 1
        else:
            op, a, b, c = payload
            if op in ('SET', 'MOV', 'ADD', 'SUB', 'ADDI', 'MULI', 'XOR', 'ANDI'):
                lines.extend(_emit_ir_reg_ops([('op', payload)], bits))
            else:
                addr_expr = f'r{b}' if op == 'LOAD' else f'r{a}'
                need = READ if op == 'LOAD' else WRITE if op == 'STORE' else (READ | WRITE)
                lines.append(f'    {{ {ctype} addr = {addr_expr};')
                lines.append(f'      if (addr >= mem_len || (own_acl[(size_t)addr] & {need}u) != {need}u) {{ good = 0; goto tx_done; }}')
                if op == 'STORE':
                    lines.append(f'      int found = 0; for (int wi = 0; wi < w_cnt; wi++) {{ if (w_addr[wi] == (size_t)addr) {{ w_val[wi] = r{b}; found = 1; break; }} }}')
                    lines.append(f'      if (!found) {{ w_addr[w_cnt] = (size_t)addr; w_val[w_cnt] = r{b}; w_cnt++; }}')
                else:
                    if max_writes > 0:
                        lines.append(f'      {ctype} old = mem[(size_t)addr];')
                        lines.append('      for (int wi = 0; wi < w_cnt; wi++) { if (w_addr[wi] == (size_t)addr) { old = w_val[wi]; break; } }')
                    else:
                        lines.append(f'      {ctype} old = mem[(size_t)addr];')
                    if op == 'LOAD':
                        lines.append(f'      r{a} = old;')
                    elif op == 'XADD':
                        lines.append(f'      {ctype} nv = ({ctype})(old + r{b});')
                        lines.append(f'      int found = 0; for (int wi = 0; wi < w_cnt; wi++) {{ if (w_addr[wi] == (size_t)addr) {{ w_val[wi] = nv; found = 1; break; }} }}')
                        lines.append('      if (!found) { w_addr[w_cnt] = (size_t)addr; w_val[w_cnt] = nv; w_cnt++; }')
                        lines.append(f'      r{b} = old;')
                    elif op == 'CAS':
                        lines.append(f'      if (old == r{b}) {{')
                        lines.append(f'        int found = 0; for (int wi = 0; wi < w_cnt; wi++) {{ if (w_addr[wi] == (size_t)addr) {{ w_val[wi] = r{c}; found = 1; break; }} }}')
                        lines.append(f'        if (!found) {{ w_addr[w_cnt] = (size_t)addr; w_val[w_cnt] = r{c}; w_cnt++; }}')
                        lines.append('      }')
                        lines.append(f'      r{b} = old;')
                lines.append('    }')

    lines.append('  tx_done:')
    lines.append('    ok_out[i] = good;')
    lines.append('    if (good) {')
    if max_writes > 0:
        lines.append('      for (int wi = 0; wi < w_cnt; wi++) mem[w_addr[wi]] = w_val[wi];')
    if plan.layout == 'aos':
        for j in store_regs:
            lines.append(f'      regs[i * {REGS} + {j}] = r{j};')
    else:
        for j in store_regs:
            lines.append(f'      regs[{j} * n + i] = r{j};')
    lines.append('    }')
    lines.append('  }')
    lines.append('}')
    return '\n'.join(lines)


class CompiledLibrary:
    """Compiles a batch of C11 kernels into a temporary shared library and exposes fast ctypes callers."""

    def __init__(self, kernels_spec, extra_flags=()):
        """kernels_spec: list of (name, code, bits, plan)."""
        if not shutil.which('gcc'):
            raise RuntimeError('gcc is required for native compilation')
        self._tmpdir = tempfile.TemporaryDirectory(prefix='.gno_v06_', dir=str(Path(__file__).resolve().parent))
        tmp = Path(self._tmpdir.name)
        src_lines = ['#include <stdint.h>', '#include <stddef.h>']
        self.meta = {}
        for name, code, bits, plan in kernels_spec:
            src_lines.append(emit_c_kernel(name, code, bits, plan))
            self.meta[name] = (bits, plan)
        c_path = tmp / 'kernels.c'
        so_path = tmp / 'kernels.so'
        c_path.write_text('\n\n'.join(src_lines) + '\n')
        self.flags = ['-O3', '-march=native', '-fPIC', '-shared', '-std=c11', *extra_flags]
        subprocess.run(['gcc', *self.flags, str(c_path), '-o', str(so_path)], check=True)
        self.lib = ctypes.CDLL(str(so_path))
        self.funcs = {}
        for name in self.meta:
            fn = getattr(self.lib, name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            fn.restype = None
            self.funcs[name] = fn

    def run(self, name, regs_buf, owners_buf, ok_buf, mem_buf, acl_buf):
        n = len(owners_buf)
        mem_len = len(mem_buf)
        self.funcs[name](
            regs_buf.ctypes.data,
            owners_buf.ctypes.data,
            ok_buf.ctypes.data,
            mem_buf.ctypes.data,
            mem_len,
            acl_buf.ctypes.data,
            n,
        )

    def close(self):
        self._tmpdir.cleanup()


def pack_buffers(bits, memory, rights, tasks, layout):
    """Pack Python task list into contiguous NumPy arrays for native execution."""
    dtype = np.dtype('uint' + str(bits))
    n = len(tasks)
    if layout == 'aos':
        regs = np.array([t.regs for t in tasks], dtype=dtype, order='C')
    else:
        regs_aos = np.array([t.regs for t in tasks], dtype=dtype, order='C')
        regs = np.ascontiguousarray(regs_aos.T)
    owners = np.array([t.owner for t in tasks], dtype=np.uint32)
    ok = np.zeros(n, dtype=np.uint8)
    mem = np.array(memory, dtype=dtype)
    acl = np.ascontiguousarray(np.array(rights, dtype=np.uint8))
    return regs, owners, ok, mem, acl


def unpack_result(regs, ok, mem, layout):
    n = len(ok)
    if layout == 'aos':
        rows = regs.tolist()
    else:
        rows = regs.T.tolist()
    outcomes = tuple((bool(ok[i]), tuple(rows[i])) for i in range(n))
    return tuple(map(int, mem.tolist())), outcomes
