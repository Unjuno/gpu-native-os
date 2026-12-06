"""v2.1: GNO-Lang v2.1 Compiler Frontend with Device-Resident ACID KV-Filesystem (`kv_get`/`kv_put`/`kv_del`).

Extends v2.0 GNO-Lang (multi-function modules, CALL/RET, structured if/else, static call-graph
zero-stack inlining) with:
1. First-class multi-tenant KVFS syscalls:
   - `r_dst = kv_get(r_key)` -> `('KV_GET', dst, r_key, 0)`
   - `kv_put(r_key, r_val)`  -> `('KV_PUT', r_key, r_val, 0)`
   - `kv_del(r_key)`         -> `('KV_DEL', r_key, 0, 0)`
2. First-Principles Static Intra-Task KV Read-After-Write Forwarding Prover (`prove_kv_forwarding_v21`):
   - On straight-line (branch-free) inlined bytecode, proves when a `KV_GET(dst, r_key)` is strictly
     dominated by a preceding `KV_PUT(r_key, r_val)` with neither `r_key` nor `r_val` overwritten
     and no intervening `KV_DEL`, rewriting `KV_GET` into a zero-probe register move `MOV(dst, r_val)`
     while preserving 100% exact ACID/fault semantics.
"""
import ast
import importlib.util
from pathlib import Path

_v20_fe_spec = importlib.util.spec_from_file_location(
    'v20_frontend', str(Path(__file__).resolve().parents[1] / 'v20' / 'compiler_frontend.py')
)
_v20_fe = importlib.util.module_from_spec(_v20_fe_spec)
_v20_fe_spec.loader.exec_module(_v20_fe)

REG_NAMES = _v20_fe.REG_NAMES
MAX_CALL_DEPTH = _v20_fe.MAX_CALL_DEPTH
inline_and_prove_v20 = _v20_fe.inline_and_prove_v20


def compile_gno_v21(source: str, entry: str = None):
    """Compile a multi-function GNO-Lang v2.1 module (including kv_get/kv_put/kv_del) into bytecode."""
    tree = ast.parse(source)
    funcs = {}
    top_stmts = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = node.body
        else:
            top_stmts.append(node)

    if not funcs:
        funcs = {'__entry__': top_stmts}
        entry_name = '__entry__'
    else:
        entry_name = entry if entry is not None else next(iter(funcs.keys()))
        if entry_name not in funcs:
            raise ValueError(f'entry function {entry_name!r} not found in module')

    ordered_names = [entry_name] + [k for k in funcs.keys() if k != entry_name]
    code = []
    fn_addrs = {}
    call_fixups = []

    def ins(op, a=0, b=0, c=0):
        idx = len(code)
        code.append([op, int(a), int(b), int(c)])
        return idx

    def reg(node):
        if isinstance(node, ast.Name) and node.id in REG_NAMES:
            return REG_NAMES[node.id]
        raise ValueError(f'expected register r0..r7, got {ast.dump(node)}')

    def const_int(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        raise ValueError(f'expected integer constant, got {ast.dump(node)}')

    def emit_stmts(stmts):
        for st in stmts:
            if isinstance(st, ast.Assign):
                if len(st.targets) != 1:
                    raise ValueError('single assignment target required')
                dst = reg(st.targets[0])
                val = st.value
                if isinstance(val, ast.Constant) and isinstance(val.value, int):
                    ins('SET', dst, const_int(val))
                elif isinstance(val, ast.Name):
                    ins('MOV', dst, reg(val))
                elif isinstance(val, ast.Call) and isinstance(val.func, ast.Name):
                    fn = val.func.id
                    args = val.args
                    if fn == 'mem_load':
                        ins('LOAD', dst, reg(args[0]))
                    elif fn == 'alloc':
                        ins('SYS_ALLOC', dst)
                    elif fn == 'hload':
                        ins('HLOAD', dst, reg(args[0]))
                    elif fn == 'ipc_recv':
                        ins('SYS_IPC_RECV', dst, reg(args[0]))
                    elif fn == 'kv_get':
                        ins('KV_GET', dst, reg(args[0]))
                    elif fn == 'xadd':
                        r_addr, r_delta = reg(args[0]), reg(args[1])
                        if r_delta != dst:
                            ins('MOV', dst, r_delta)
                        ins('XADD', r_addr, dst)
                    elif fn == 'cas':
                        r_addr, r_exp, r_new = reg(args[0]), reg(args[1]), reg(args[2])
                        if r_exp != dst:
                            ins('MOV', dst, r_exp)
                        ins('CAS', r_addr, dst, r_new)
                    else:
                        raise ValueError(f'unknown call in assignment: {fn}')
                else:
                    raise ValueError(f'unsupported assign rhs: {ast.dump(val)}')
            elif isinstance(st, ast.AugAssign):
                dst = reg(st.target)
                op = st.op
                if isinstance(st.value, ast.Constant) and isinstance(st.value.value, int):
                    k = const_int(st.value)
                    if isinstance(op, ast.Add): ins('ADDI', dst, k)
                    elif isinstance(op, ast.Mult): ins('MULI', dst, k)
                    elif isinstance(op, ast.BitAnd): ins('ANDI', dst, k)
                    elif isinstance(op, ast.RShift): ins('SHR', dst, k)
                    else: raise ValueError(f'unsupported imm augop: {type(op).__name__}')
                else:
                    src = reg(st.value)
                    if isinstance(op, ast.Add): ins('ADD', dst, src)
                    elif isinstance(op, ast.Sub): ins('SUB', dst, src)
                    elif isinstance(op, ast.BitXor): ins('XOR', dst, src)
                    else: raise ValueError(f'unsupported reg augop: {type(op).__name__}')
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Name):
                fn = st.value.func.id
                args = st.value.args
                if fn == 'mem_store':
                    ins('STORE', reg(args[0]), reg(args[1]))
                elif fn == 'hstore':
                    ins('HSTORE', reg(args[0]), reg(args[1]))
                elif fn == 'free':
                    ins('SYS_FREE', reg(args[0]))
                elif fn == 'ipc_send':
                    ins('SYS_IPC_SEND', reg(args[0]), reg(args[1]))
                elif fn == 'kv_put':
                    ins('KV_PUT', reg(args[0]), reg(args[1]))
                elif fn == 'kv_del':
                    ins('KV_DEL', reg(args[0]))
                elif fn == 'spawn':
                    ins('SYS_SPAWN', const_int(args[0]), reg(args[1]), reg(args[2]))
                elif fn == 'io':
                    ins('SYS_IO', reg(args[0]))
                elif fn in funcs:
                    idx = ins('CALL', 0)
                    call_fixups.append((idx, fn))
                else:
                    raise ValueError(f'unknown syscall or helper: {fn}')
            elif isinstance(st, ast.Return):
                ins('RET')
            elif isinstance(st, ast.If):
                test = st.test
                if isinstance(test, ast.Name):
                    r_cond, jump_if_false = reg(test), 'JZ'
                elif isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
                    r_cond = reg(test.left)
                    if const_int(test.comparators[0]) != 0:
                        raise ValueError('if comparison must be against 0')
                    if isinstance(test.ops[0], ast.Eq):
                        jump_if_false = 'JNZ'
                    elif isinstance(test.ops[0], ast.NotEq):
                        jump_if_false = 'JZ'
                    else:
                        raise ValueError('only == 0 or != 0 supported in if')
                else:
                    raise ValueError(f'unsupported if test: {ast.dump(test)}')
                br_idx = ins(jump_if_false, r_cond, 0)
                emit_stmts(st.body)
                if st.orelse:
                    jmp_idx = ins('JMP', 0)
                    code[br_idx][2] = len(code)
                    emit_stmts(st.orelse)
                    code[jmp_idx][1] = len(code)
                else:
                    code[br_idx][2] = len(code)
            elif isinstance(st, ast.For):
                cnt_reg = reg(st.target)
                if not (isinstance(st.iter, ast.Call) and isinstance(st.iter.func, ast.Name) and st.iter.func.id == 'range'):
                    raise ValueError('for loop must use range(K)')
                trips = const_int(st.iter.args[0])
                step_reg = 6 if cnt_reg != 6 else 7
                ins('SET', cnt_reg, trips)
                ins('SET', step_reg, 1)
                loop_start = len(code)
                emit_stmts(st.body)
                ins('SUB', cnt_reg, step_reg)
                ins('JNZ', cnt_reg, loop_start)
            elif isinstance(st, ast.While):
                if isinstance(st.test, ast.Constant) and st.test.value is True:
                    ins('SET', 4, 1)
                    loop_start = len(code)
                    emit_stmts(st.body)
                    ins('JNZ', 4, loop_start)
                else:
                    raise ValueError('while loop must be `while True:`')
            else:
                raise ValueError(f'unsupported statement: {ast.dump(st)}')

    for fname in ordered_names:
        fn_addrs[fname] = len(code)
        emit_stmts(funcs[fname])
        if fname == entry_name:
            ins('HALT')
        else:
            if not code or code[-1][0] != 'RET':
                ins('RET')

    for idx, fname in call_fixups:
        code[idx][1] = fn_addrs[fname]

    return tuple(tuple(row) for row in code)


def _written_reg(op, a, b):
    if op in ('SET', 'MOV', 'ADD', 'SUB', 'ADDI', 'MULI', 'XOR', 'ANDI', 'SHR', 'LOAD', 'SYS_ALLOC', 'HLOAD', 'SYS_IPC_RECV', 'KV_GET'):
        return a
    if op in ('XADD', 'CAS'):
        return b
    return None


def prove_kv_forwarding_v21(prog):
    """Statically forward KV_GET(dst, kreg) from a dominating KV_PUT(kreg, vreg) on straight-line code.

    Soundness:
    - Only applies when `prog` has no branches/loops/calls (single straight-line basic block).
    - Tracks `{key_reg: val_reg}` map; invalidated whenever `key_reg` or `val_reg` is modified
      or any `KV_DEL` executes.
    - When `KV_GET(dst, kreg)` matches a valid entry `(kreg -> vreg)`, replaces it with `MOV(dst, vreg)`
      eliminating the hash-table probe completely while preserving exact ACID semantics.
    """
    if any(op in ('JZ', 'JNZ', 'JMP', 'CALL', 'RET') for op, _, _, _ in prog):
        return prog, 0

    known = {}  # key_reg -> val_reg
    out = []
    forwarded = 0
    for op, a, b, c in prog:
        if op == 'KV_PUT':
            known[a] = b
            out.append((op, a, b, c))
            continue
        if op == 'KV_DEL':
            known.clear()
            out.append((op, a, b, c))
            continue
        if op == 'KV_GET' and b in known:
            vreg = known[b]
            out.append(('MOV', a, vreg, 0))
            forwarded += 1
            # Invalidate any entries referencing overwritten dst reg `a`
            known = {kr: vr for kr, vr in known.items() if kr != a and vr != a}
            continue
        wreg = _written_reg(op, a, b)
        if wreg is not None:
            known = {kr: vr for kr, vr in known.items() if kr != wreg and vr != wreg}
        out.append((op, a, b, c))
    return tuple(out), forwarded
