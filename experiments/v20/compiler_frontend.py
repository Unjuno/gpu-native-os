"""v2.0: Composable High-Level GPU-Native OS Language (`GNO-Lang v2.0`).

Extends v1.9 GNO-Lang with:
1. Composable helper functions (`def helper(): ...`) compiled to `CALL`/`RET` bytecode with
   hardware-bounded call stack (max depth = 8; stack overflow traps cleanly).
2. Structured `if rX == 0:` / `if rX != 0:` / `else:` conditionals compiled to `JZ`/`JNZ`/`JMP`.
3. First-Principles Static Call-Graph Prover & Zero-Stack Inliner (`inline_and_prove_v20`):
   - Statically proves call-graph acyclicity & bounded depth <= 8;
   - Statically detects guaranteed unconditional recursion (`def bomb(): bomb()`) as O(1) trap;
   - Statically inlines acyclic helpers at compile time, eliminating 100% of runtime `CALL`/`RET`
     stack-frame operations and exposing cross-call affine runs for 9-vector affine-basis fusion.
"""
import ast

REG_NAMES = {f'r{i}': i for i in range(8)}
MAX_CALL_DEPTH = 8


def compile_gno_module(source: str, entry: str = None):
    """Compile a multi-function GNO-Lang v2.0 module into a flat (op, a, b, c) bytecode tuple.

    `entry` is placed at pc=0 followed by `HALT`; helper functions follow after `HALT` and
    terminate with `RET`.
    """
    tree = ast.parse(source)
    funcs = {}
    top_stmts = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = node.body
        else:
            top_stmts.append(node)

    if not funcs:
        # Single-script compatibility mode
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
                # Supports `if rX:` / `if rX != 0:` / `if rX == 0:` with optional `else:`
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


def compile_gno_lang(source: str):
    return compile_gno_module(source)


def inline_and_prove_v20(prog, max_depth=MAX_CALL_DEPTH):
    """First-principles static call-graph prover & zero-stack inliner.

    Returns a dict:
      - `has_calls`: bool
      - `inlined_ok`: bool (True if all CALL/RET statically inlined with proven bounded depth)
      - `always_stack_overflow`: bool (True if guaranteed unconditional infinite recursion proved)
      - `inlined_prog`: flattened bytecode tuple (or original `prog` if not inlined)
      - `static_call_sites_inlined`: int
      - `call_overhead_steps`: int (exact CALL+RET step overhead on straight-line path for gas equivalence)
    """
    has_calls = any(op in ('CALL', 'RET') for op, _, _, _ in prog)
    if not has_calls:
        return dict(
            has_calls=False, inlined_ok=False, always_stack_overflow=False,
            inlined_prog=prog, static_call_sites_inlined=0, call_overhead_steps=0,
        )

    # Identify function ranges: entry [0..first HALT], and each CALL target [t..next RET]
    halt_pc = next((i for i, (op, _, _, _) in enumerate(prog) if op == 'HALT'), len(prog))
    targets = sorted({a for op, a, _, _ in prog if op == 'CALL'})
    fn_bounds = {0: (0, halt_pc)}
    for t in targets:
        if t == 0:
            continue
        if t < len(prog):
            ret_pc = next((i for i in range(t, len(prog)) if prog[i][0] == 'RET'), None)
            if ret_pc is None:
                return dict(
                    has_calls=True, inlined_ok=False, always_stack_overflow=False,
                    inlined_prog=prog, static_call_sites_inlined=0, call_overhead_steps=0,
                )
            fn_bounds[t] = (t, ret_pc)

    # Check for guaranteed unconditional recursion from entry (straight-line before any branch)
    visited_uncond = []
    cur_fn = 0
    while True:
        visited_uncond.append(cur_fn)
        lo, hi = fn_bounds[cur_fn]
        next_call = None
        has_branch_before = False
        for pc in range(lo, hi):
            op, a, _, _ = prog[pc]
            if op in ('JZ', 'JNZ', 'JMP'):
                has_branch_before = True
                break
            if op == 'CALL':
                next_call = a
                break
        if has_branch_before or next_call is None:
            break
        if next_call in visited_uncond:
            return dict(
                has_calls=True, inlined_ok=False, always_stack_overflow=True,
                inlined_prog=prog, static_call_sites_inlined=0, call_overhead_steps=0,
            )
        if next_call not in fn_bounds:
            break
        cur_fn = next_call

    # Recursive acyclic inliner with branch-target relocation
    out = []
    call_sites_inlined = 0

    def expand_fn(fn_start, active_stack):
        nonlocal call_sites_inlined
        if fn_start in active_stack or len(active_stack) > max_depth or fn_start not in fn_bounds:
            return False
        lo, hi = fn_bounds[fn_start]
        # Map original pc in [lo..hi] -> emitted pc in `out`
        pc_map = {}
        local_fixups = []
        for pc in range(lo, hi):
            pc_map[pc] = len(out)
            op, a, b, c = prog[pc]
            if op == 'CALL':
                call_sites_inlined += 1
                if not expand_fn(a, active_stack | {fn_start}):
                    return False
            elif op == 'RET':
                # Early return inside helper not supported for simple flat inline
                return False
            elif op in ('JZ', 'JNZ'):
                if not (lo <= b <= hi):
                    return False
                emit_idx = len(out)
                out.append([op, a, b, c])
                local_fixups.append((emit_idx, 2, b))
            elif op == 'JMP':
                if not (lo <= a <= hi):
                    return False
                emit_idx = len(out)
                out.append([op, a, b, c])
                local_fixups.append((emit_idx, 1, a))
            else:
                out.append([op, a, b, c])
        pc_map[hi] = len(out)
        for emit_idx, field_i, orig_tgt in local_fixups:
            out[emit_idx][field_i] = pc_map[orig_tgt]
        return True

    if not expand_fn(0, set()):
        return dict(
            has_calls=True, inlined_ok=False, always_stack_overflow=False,
            inlined_prog=prog, static_call_sites_inlined=0, call_overhead_steps=0,
        )
    out.append(['HALT', 0, 0, 0])
    return dict(
        has_calls=True, inlined_ok=True, always_stack_overflow=False,
        inlined_prog=tuple(tuple(row) for row in out),
        static_call_sites_inlined=call_sites_inlined,
        call_overhead_steps=2 * call_sites_inlined,
    )
