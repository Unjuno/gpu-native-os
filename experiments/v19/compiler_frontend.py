"""v1.9: High-Level Structured OS Language (`GNO-Lang`) -> GPU-Native OS Bytecode Compiler.

Allows users to write arbitrary OS services in readable, structured high-level syntax (parsed via
Python's `ast`) instead of hand-crafted bytecode tuples, compiling directly to v1.9 OS bytecode
that is subsequently analyzed by the formal affine prover, static preemption-elision prover,
and temporal-safe escape-analysis prover.
"""
import ast

REG_NAMES = {f'r{i}': i for i in range(8)}


def compile_gno_lang(source: str):
    """Compile a high-level GNO-Lang function/script into a tuple of (op, a, b, c) OS bytecode."""
    tree = ast.parse(source)
    body = tree.body
    if len(body) == 1 and isinstance(body[0], ast.FunctionDef):
        body = body[0].body

    code = []
    ins = lambda op, a=0, b=0, c=0: code.append((op, int(a), int(b), int(c)))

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
                        # r_dst = xadd(r_addr, r_dst)
                        r_addr, r_delta = reg(args[0]), reg(args[1])
                        if r_delta != dst:
                            ins('MOV', dst, r_delta)
                        ins('XADD', r_addr, dst)
                    elif fn == 'cas':
                        # r_dst = cas(r_addr, r_exp, r_new)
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
                else:
                    raise ValueError(f'unknown syscall: {fn}')
            elif isinstance(st, ast.For):
                # `for r4 in range(6):` using r6 as step=1 -> emits canonical bounded JNZ loop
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

    emit_stmts(body)
    ins('HALT')
    return tuple(code)
