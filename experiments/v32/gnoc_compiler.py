"""GNO-C High-Level GPU-Native Compiler & Independent AST Reference Interpreter.

Supported GNO-C syntax (exact 32-bit unsigned modular arithmetic):
  - `let x = <expr>;` / `x = <expr>;`
  - Expressions: `tid`, hex/dec integers, variables, `+`, `-`, `*`, `&`, `|`, `^`, `<<`, `>>`, `<`, `==`, `(...)`
  - Counted loops: `for i in 0..4 { ... }` (compile-time unrolled for zero loop-control divergence)
  - Predicated conditionals: `if (<cond>) { ... } else { ... }` (lowered to branchless `SEL`!)
  - `return <expr>;` (writes final lane output into `r0`)

Provides BOTH:
  1. `eval_gnoc_ast_reference(source, n_tasks)`: Pure-Python AST interpreter (zero shared code with
     bytecode/C11) serving as the independent correctness oracle!
  2. `compile_gnoc_to_gnob32(source)`: Lowers GNO-C AST -> `GNB2` predicated bytecode (16 regs).
"""
import hashlib
import re
import struct
import numpy as np

from experiments.v31.runtime import (
    GNO_OP_ADD,
    GNO_OP_HALT,
    GNO_OP_MOVI,
    GNO_OP_MUL,
    GNO_OP_SHL,
    GNO_OP_SHR,
    GNO_OP_SUB,
    GNO_OP_TID,
    GNO_OP_XOR,
)

GNO_OP_AND   = 9
GNO_OP_OR    = 10
GNO_OP_CMPLT = 11
GNO_OP_CMPEQ = 12
GNO_OP_SEL   = 13

_TOKEN_RE = re.compile(
    r'\s*(?:(//[^\n]*|#[^\n]*)|'
    r'(0x[0-9a-fA-F]+|\d+)|'
    r'(==|<<|>>|\.\.)|'
    r'([A-Za-z_][A-Za-z0-9_]*)|'
    r'([{}();=+\-*&|^<]))'
)


def tokenize(src: str):
    toks = []
    pos = 0
    while pos < len(src):
        m = _TOKEN_RE.match(src, pos)
        if not m:
            if src[pos].isspace():
                pos += 1
                continue
            raise SyntaxError(f'Unexpected char {src[pos]!r} at {pos}')
        pos = m.end()
        if m.group(1):
            continue
        elif m.group(2):
            toks.append(('NUM', int(m.group(2), 0) & 0xFFFFFFFF))
        elif m.group(3):
            toks.append(('OP', m.group(3)))
        elif m.group(4):
            w = m.group(4)
            if w in ('let', 'if', 'else', 'for', 'in', 'return'):
                toks.append(('KW', w))
            else:
                toks.append(('ID', w))
        elif m.group(5):
            toks.append(('SYM', m.group(5)))
    toks.append(('EOF', ''))
    return toks


class _Parser:
    def __init__(self, toks):
        self.toks = toks
        self.i = 0

    def peek(self):
        return self.toks[self.i]

    def eat(self, kind=None, val=None):
        t = self.toks[self.i]
        if kind and t[0] != kind:
            raise SyntaxError(f'Expected {kind}, got {t}')
        if val is not None and t[1] != val:
            raise SyntaxError(f'Expected {val!r}, got {t}')
        self.i += 1
        return t

    def parse_program(self):
        stmts = []
        while self.peek()[0] != 'EOF':
            stmts.append(self.parse_stmt())
        return stmts

    def parse_block(self):
        self.eat('SYM', '{')
        stmts = []
        while self.peek() != ('SYM', '}'):
            stmts.append(self.parse_stmt())
        self.eat('SYM', '}')
        return stmts

    def parse_stmt(self):
        tk, tv = self.peek()
        if tk == 'KW' and tv == 'let':
            self.eat('KW', 'let')
            name = self.eat('ID')[1]
            self.eat('SYM', '=')
            expr = self.parse_expr()
            self.eat('SYM', ';')
            return ('assign', name, expr)
        if tk == 'KW' and tv == 'return':
            self.eat('KW', 'return')
            expr = self.parse_expr()
            self.eat('SYM', ';')
            return ('return', expr)
        if tk == 'KW' and tv == 'if':
            self.eat('KW', 'if')
            self.eat('SYM', '(')
            cond = self.parse_expr()
            self.eat('SYM', ')')
            then_b = self.parse_block()
            else_b = []
            if self.peek() == ('KW', 'else'):
                self.eat('KW', 'else')
                else_b = self.parse_block()
            return ('if', cond, then_b, else_b)
        if tk == 'KW' and tv == 'for':
            self.eat('KW', 'for')
            var = self.eat('ID')[1]
            self.eat('KW', 'in')
            lo = self.eat('NUM')[1]
            self.eat('OP', '..')
            hi = self.eat('NUM')[1]
            body = self.parse_block()
            return ('for', var, lo, hi, body)
        if tk == 'ID':
            name = self.eat('ID')[1]
            self.eat('SYM', '=')
            expr = self.parse_expr()
            self.eat('SYM', ';')
            return ('assign', name, expr)
        raise SyntaxError(f'Unexpected token in statement: {self.peek()}')

    def parse_expr(self):
        return self._parse_cmp()

    def _parse_cmp(self):
        left = self._parse_bitor()
        while self.peek()[1] in ('<', '=='):
            op = self.eat()[1]
            right = self._parse_bitor()
            left = ('bin', op, left, right)
        return left

    def _parse_bitor(self):
        left = self._parse_bitxor()
        while self.peek() == ('SYM', '|'):
            self.eat()
            left = ('bin', '|', left, self._parse_bitxor())
        return left

    def _parse_bitxor(self):
        left = self._parse_bitand()
        while self.peek() == ('SYM', '^'):
            self.eat()
            left = ('bin', '^', left, self._parse_bitand())
        return left

    def _parse_bitand(self):
        left = self._parse_shift()
        while self.peek() == ('SYM', '&'):
            self.eat()
            left = ('bin', '&', left, self._parse_shift())
        return left

    def _parse_shift(self):
        left = self._parse_add()
        while self.peek()[1] in ('<<', '>>'):
            op = self.eat()[1]
            left = ('bin', op, left, self._parse_add())
        return left

    def _parse_add(self):
        left = self._parse_mul()
        while self.peek()[1] in ('+', '-'):
            op = self.eat()[1]
            left = ('bin', op, left, self._parse_mul())
        return left

    def _parse_mul(self):
        left = self._parse_atom()
        while self.peek() == ('SYM', '*'):
            self.eat()
            left = ('bin', '*', left, self._parse_atom())
        return left

    def _parse_atom(self):
        tk, tv = self.peek()
        if tk == 'NUM':
            self.eat()
            return ('num', tv)
        if tk == 'ID':
            self.eat()
            return ('var', tv)
        if tk == 'SYM' and tv == '(':
            self.eat('SYM', '(')
            e = self.parse_expr()
            self.eat('SYM', ')')
            return e
        raise SyntaxError(f'Unexpected token in expr: {self.peek()}')


def parse_gnoc(source: str):
    return _Parser(tokenize(source)).parse_program()


def _eval_expr(node, env):
    tag = node[0]
    if tag == 'num':
        return node[1] & 0xFFFFFFFF
    if tag == 'var':
        return env[node[1]] & 0xFFFFFFFF
    _, op, a, b = node
    va = _eval_expr(a, env)
    vb = _eval_expr(b, env)
    if op == '+':  return (va + vb) & 0xFFFFFFFF
    if op == '-':  return (va - vb) & 0xFFFFFFFF
    if op == '*':  return (va * vb) & 0xFFFFFFFF
    if op == '&':  return (va & vb) & 0xFFFFFFFF
    if op == '|':  return (va | vb) & 0xFFFFFFFF
    if op == '^':  return (va ^ vb) & 0xFFFFFFFF
    if op == '<<': return (va << (vb & 31)) & 0xFFFFFFFF
    if op == '>>': return (va >> (vb & 31)) & 0xFFFFFFFF
    if op == '<':  return 1 if va < vb else 0
    if op == '==': return 1 if va == vb else 0
    raise ValueError(f'Unknown op: {op}')


def _eval_stmts(stmts, env):
    for st in stmts:
        tag = st[0]
        if tag == 'assign':
            env[st[1]] = _eval_expr(st[2], env)
        elif tag == 'return':
            env['__ret__'] = _eval_expr(st[1], env)
        elif tag == 'if':
            _, cond, tb, eb = st
            if _eval_expr(cond, env) != 0:
                _eval_stmts(tb, env)
            else:
                _eval_stmts(eb, env)
        elif tag == 'for':
            _, var, lo, hi, body = st
            for iv in range(lo, hi):
                env[var] = iv & 0xFFFFFFFF
                _eval_stmts(body, env)


def eval_gnoc_ast_reference(source: str, n_tasks: int = 4096):
    """Independent scalar Python AST reference oracle (exact 32-bit unsigned semantics)."""
    ast = parse_gnoc(source)
    out = np.zeros(n_tasks, dtype=np.uint32)
    r0_sum = 0
    r0_xor = 0
    for tid in range(n_tasks):
        env = {'tid': tid & 0xFFFFFFFF, '__ret__': tid & 0xFFFFFFFF}
        _eval_stmts(ast, env)
        v = env['__ret__'] & 0xFFFFFFFF
        out[tid] = v
        r0_sum = (r0_sum + v) & 0xFFFFFFFF
        r0_xor = (r0_xor ^ v) & 0xFFFFFFFF
    return {
        'n_tasks': n_tasks,
        'r0_sum': r0_sum,
        'r0_xor': r0_xor,
        'sample_r0': [int(out[i]) for i in range(min(4, n_tasks))],
        'r0_sha256': hashlib.sha256(out.tobytes()).hexdigest(),
    }


class _Codegen:
    def __init__(self):
        self.insts = []
        self.vars = {}
        self.next_var = 1
        self.temp_base = 11

    def _get_var_reg(self, name: str) -> int:
        if name not in self.vars:
            if self.next_var >= self.temp_base:
                raise RuntimeError('Too many local variables (max 10)')
            self.vars[name] = self.next_var
            self.next_var += 1
        return self.vars[name]

    def _emit_expr(self, node, dst: int, scratch: int, const_env: dict):
        tag = node[0]
        if tag == 'num':
            self.insts.append((GNO_OP_MOVI, dst, 0, 0, node[1] & 0xFFFFFFFF))
            return
        if tag == 'var':
            name = node[1]
            if name == 'tid':
                self.insts.append((GNO_OP_TID, dst, 0, 0, 0))
            elif name in const_env:
                self.insts.append((GNO_OP_MOVI, dst, 0, 0, const_env[name] & 0xFFFFFFFF))
            else:
                r = self._get_var_reg(name)
                if r != dst:
                    self.insts.append((GNO_OP_OR, dst, r, r, 0))
            return
        _, op, a, b = node
        if op in ('<<', '>>') and b[0] == 'num':
            self._emit_expr(a, dst, scratch, const_env)
            opcode = GNO_OP_SHL if op == '<<' else GNO_OP_SHR
            self.insts.append((opcode, dst, dst, 0, b[1] & 31))
            return
        ra = dst
        rb = scratch
        if rb >= 16:
            raise RuntimeError('Expression nesting too deep for 16 registers')
        self._emit_expr(a, ra, scratch + 1, const_env)
        self._emit_expr(b, rb, scratch + 1, const_env)
        op_map = {
            '+':  GNO_OP_ADD,
            '-':  GNO_OP_SUB,
            '*':  GNO_OP_MUL,
            '&':  GNO_OP_AND,
            '|':  GNO_OP_OR,
            '^':  GNO_OP_XOR,
            '<':  GNO_OP_CMPLT,
            '==': GNO_OP_CMPEQ,
        }
        if op not in op_map:
            raise SyntaxError(f'Shift amount must be constant in v3.2: {op}')
        self.insts.append((op_map[op], dst, ra, rb, 0))

    def _emit_stmts(self, stmts, const_env: dict):
        for st in stmts:
            tag = st[0]
            if tag == 'assign':
                reg = self._get_var_reg(st[1])
                self._emit_expr(st[2], reg, self.temp_base, const_env)
            elif tag == 'return':
                self._emit_expr(st[1], 0, self.temp_base, const_env)
            elif tag == 'for':
                _, var, lo, hi, body = st
                for iv in range(lo, hi):
                    sub_env = dict(const_env)
                    sub_env[var] = iv & 0xFFFFFFFF
                    self._emit_stmts(body, sub_env)
            elif tag == 'if':
                _, cond, tb, eb = st
                pred_reg = self.temp_base
                self._emit_expr(cond, pred_reg, self.temp_base + 1, const_env)
                then_map = {s[1]: s[2] for s in tb if s[0] == 'assign'}
                else_map = {s[1]: s[2] for s in eb if s[0] == 'assign'}
                touched = list(dict.fromkeys(list(then_map.keys()) + list(else_map.keys())))
                for vname in touched:
                    vreg = self._get_var_reg(vname)
                    rt = self.temp_base + 1
                    re_ = self.temp_base + 2
                    if vname in then_map:
                        self._emit_expr(then_map[vname], rt, self.temp_base + 3, const_env)
                    else:
                        self.insts.append((GNO_OP_OR, rt, vreg, vreg, 0))
                    if vname in else_map:
                        self._emit_expr(else_map[vname], re_, self.temp_base + 3, const_env)
                    else:
                        self.insts.append((GNO_OP_OR, re_, vreg, vreg, 0))
                    self.insts.append((GNO_OP_SEL, vreg, rt, re_, pred_reg))


def compile_gnoc_to_gnob32(source: str) -> bytes:
    """Compile GNO-C high-level source -> GNB2 predicated bytecode."""
    ast = parse_gnoc(source)
    cg = _Codegen()
    cg._emit_stmts(ast, {})
    cg.insts.append((GNO_OP_HALT, 0, 0, 0, 0))
    out = bytearray(b'GNB2')
    out.extend(struct.pack('<I', len(cg.insts)))
    for op, rd, ra, rb, imm in cg.insts:
        out.extend(struct.pack('<BBBBI', op, rd, ra, rb, imm))
    return bytes(out)


def decode_gnb2(bytecode: bytes):
    if len(bytecode) < 8 or bytecode[:4] != b'GNB2':
        raise ValueError('Invalid GNB2 executable magic')
    n_insts = struct.unpack('<I', bytecode[4:8])[0]
    insts = []
    off = 8
    for _ in range(n_insts):
        insts.append(struct.unpack('<BBBBI', bytecode[off:off + 8]))
        off += 8
    return insts
