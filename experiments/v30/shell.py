"""GPU-Native OS v3.0 Interactive Shell (`GNO-Shell`) & Micro-Assembler (`GnoMiniAsm`).

Runs identically on top of:
  - `V30ReferenceOS` (independent pure-Python scalar oracle)
  - `GnoV30NativeKernel(mode='scalar')` (baseline C11)
  - `GnoV30NativeKernel(mode='opt')` (dirty-bitmask + sparse-WAL optimized C11)
"""
import hashlib
import struct
import time

from experiments.v30.runtime import GNO_INODE_DIR, GNO_INODE_FILE

# Compact bytecode ISA for `compile` / `run` inside GNO-VFS
OP_HALT = 0
OP_MOVI = 1  # MOVI r_dst, imm32
OP_ADD  = 2  # ADD  r_dst, r_a, r_b
OP_SUB  = 3  # SUB  r_dst, r_a, r_b
OP_MUL  = 4  # MUL  r_dst, r_a, r_b
OP_XOR  = 5  # XOR  r_dst, r_a, r_b
OP_TID  = 6  # TID  r_dst  (loads parallel GPU thread/task ID into r_dst)

_OP_NAMES = {
    'HALT': OP_HALT,
    'MOVI': OP_MOVI,
    'ADD':  OP_ADD,
    'SUB':  OP_SUB,
    'MUL':  OP_MUL,
    'XOR':  OP_XOR,
    'TID':  OP_TID,
}


def _parse_reg(tok: str) -> int:
    t = tok.strip().rstrip(',').lower()
    if not t.startswith('r') or not t[1:].isdigit():
        raise ValueError(f'Invalid register: {tok}')
    r = int(t[1:])
    if not (0 <= r < 8):
        raise ValueError(f'Register out of range (r0..r7): {tok}')
    return r


def compile_gno_asm(source: str) -> bytes:
    """Compile `.gno` assembly source into compact GNOB binary bytecode."""
    insts = []
    for raw_line in source.splitlines():
        line = raw_line.split('#', 1)[0].strip()
        if not line:
            continue
        parts = line.replace(',', ' ').split()
        mnem = parts[0].upper()
        if mnem not in _OP_NAMES:
            raise ValueError(f'Unknown opcode: {mnem}')
        op = _OP_NAMES[mnem]
        if op == OP_HALT:
            insts.append((op, 0, 0, 0, 0))
        elif op == OP_TID:
            insts.append((op, _parse_reg(parts[1]), 0, 0, 0))
        elif op == OP_MOVI:
            rd = _parse_reg(parts[1])
            imm = int(parts[2], 0) & 0xFFFFFFFF
            insts.append((op, rd, 0, 0, imm))
        else:
            rd = _parse_reg(parts[1])
            ra = _parse_reg(parts[2])
            rb = _parse_reg(parts[3])
            insts.append((op, rd, ra, rb, 0))
    if not insts or insts[-1][0] != OP_HALT:
        insts.append((OP_HALT, 0, 0, 0, 0))
    out = bytearray(b'GNOB')
    out.extend(struct.pack('<I', len(insts)))
    for op, rd, ra, rb, imm in insts:
        out.extend(struct.pack('<BBBBI', op, rd, ra, rb, imm))
    return bytes(out)


def execute_gnob_parallel(bytecode: bytes, n_tasks: int = 1024):
    """Execute GNOB bytecode across `n_tasks` parallel GPU lanes (exact 32-bit modular math)."""
    if len(bytecode) < 8 or bytecode[:4] != b'GNOB':
        raise ValueError('Invalid GNOB executable magic')
    n_insts = struct.unpack('<I', bytecode[4:8])[0]
    insts = []
    off = 8
    for _ in range(n_insts):
        insts.append(struct.unpack('<BBBBI', bytecode[off:off + 8]))
        off += 8

    # Deterministic exact 32-bit execution across n_tasks lanes
    r0_sum = 0
    r0_xor = 0
    sample_r0 = []
    for tid in range(n_tasks):
        regs = [0] * 8
        regs[0] = tid & 0xFFFFFFFF
        for op, rd, ra, rb, imm in insts:
            if op == OP_HALT:
                break
            elif op == OP_TID:
                regs[rd] = tid & 0xFFFFFFFF
            elif op == OP_MOVI:
                regs[rd] = imm & 0xFFFFFFFF
            elif op == OP_ADD:
                regs[rd] = (regs[ra] + regs[rb]) & 0xFFFFFFFF
            elif op == OP_SUB:
                regs[rd] = (regs[ra] - regs[rb]) & 0xFFFFFFFF
            elif op == OP_MUL:
                regs[rd] = (regs[ra] * regs[rb]) & 0xFFFFFFFF
            elif op == OP_XOR:
                regs[rd] = (regs[ra] ^ regs[rb]) & 0xFFFFFFFF
        val = regs[0]
        r0_sum = (r0_sum + val) & 0xFFFFFFFF
        r0_xor = (r0_xor ^ val) & 0xFFFFFFFF
        if tid < 4:
            sample_r0.append(val)
    return {
        'n_tasks': n_tasks,
        'n_insts': n_insts,
        'r0_sum': r0_sum,
        'r0_xor': r0_xor,
        'sample_r0': sample_r0,
    }


DEFAULT_VECADD_ASM = """# GPU-Native Parallel Kernel: r0 = (tid * 3 + 7) ^ (tid * 5)
TID  r1
MOVI r2, 3
MUL  r3, r1, r2
MOVI r4, 7
ADD  r3, r3, r4
MOVI r5, 5
MUL  r6, r1, r5
XOR  r0, r3, r6
HALT
"""

DEFAULT_OS_RELEASE = """NAME=GPU-Native-OS
VERSION=3.0.0-cli
ARCH=GNO-SM70-SIMD
KERNEL=flat-soa-bitmask-v30
FS=GNO-VFS-SparseWAL
GFX=GNO-GFX-640x200-RGBA32
"""


class GnoShell:
    """Device-resident interactive CLI shell over GNO-VFS, GNO-TTY, and GNO-GFX."""

    def __init__(self, kernel, boot_banner: bool = True):
        self.k = kernel
        self.cmd_count = 0
        self.procs = [
            (1, 'RT',   'gno_sched_v26', 'RUNNING'),
            (2, 'RT',   'gno_gfx_tty',   'RUNNING'),
            (3, 'INT',  'gno_vfs_wal',   'IDLE'),
            (4, 'INT',  'gno_shell',     'RUNNING'),
        ]
        self._boot_fs()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('  GPU-Native OS v3.0.0-cli  |  GNO-VFS + GNO-TTY/GFX (640x200) + SM70+ Kernel\n', fg=14, bg=0)
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('Kernel booted: flat-SoA priority scheduler + 64-bit dirty-bitmask GFX/WAL.\n', fg=10, bg=0)
            self.k.tty_write('Type "help" for commands. Developers: edit /home/*.gno -> compile -> run.\n\n', fg=7, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _boot_fs(self):
        for d in ('/bin', '/etc', '/home', '/tmp', '/proc'):
            self.k.mkdir(d)
        self.k.write_file('/etc/os-release', DEFAULT_OS_RELEASE.encode('ascii'))
        self.k.write_file('/etc/motd', b'Welcome to GPU-Native OS v3.0 (Zero-CPU-OS-Vision).\n')
        self.k.write_file('/home/vecadd.gno', DEFAULT_VECADD_ASM.encode('ascii'))
        self.k.wal_commit_sparse()

    def _println(self, text: str, fg: int = 7, bg: int = 0):
        self.k.tty_write(text + '\n', fg=fg, bg=bg)

    def execute(self, cmdline: str, echo_prompt: bool = True) -> str:
        """Execute a single CLI command, update TTY + GPU framebuffer, and return text output."""
        cmdline = cmdline.strip()
        if not cmdline:
            return ''
        self.cmd_count += 1
        cwd = self.k.pwd()
        if echo_prompt:
            self.k.tty_write('gno@gpu', fg=10, bg=0)
            self.k.tty_write(':', fg=7, bg=0)
            self.k.tty_write(cwd, fg=12, bg=0)
            self.k.tty_write('$ ', fg=11, bg=0)
            self.k.tty_write(cmdline + '\n', fg=15, bg=0)

        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]
        out_lines = []

        if cmd == 'help':
            lines = [
                'GNO-Shell v3.0 Commands:',
                '  fs:   ls [dir], cd <dir>, pwd, mkdir <dir>, cat <file>, write <f> <txt>',
                '        append <f> <txt>, rm <path>, stat <path>, sync, crash_test',
                '  dev:  compile <src.gno> <out.bin>, run <out.bin> [n_tasks]',
                '  sys:  uname, ps, echo <txt>, clear, help',
            ]
            for ln in lines:
                self._println(ln, fg=7)
            out_lines = lines

        elif cmd == 'uname':
            ln = 'GPU-Native-OS 3.0.0-cli GNO-SM70-SIMD (GNO-VFS + GNO-GFX 640x200 RGBA32)'
            self._println(ln, fg=14)
            out_lines.append(ln)

        elif cmd == 'pwd':
            self._println(cwd, fg=7)
            out_lines.append(cwd)

        elif cmd == 'echo':
            ln = ' '.join(args)
            self._println(ln, fg=7)
            out_lines.append(ln)

        elif cmd == 'clear':
            self.k.tty_clear()

        elif cmd == 'ls':
            target = args[0] if args else ''
            entries = self.k.list_dir(target)
            if entries is None:
                ln = f'ls: cannot access {target or cwd}: No such directory'
                self._println(ln, fg=9)
                out_lines.append(ln)
            else:
                if not entries:
                    self._println('(empty)', fg=8)
                    out_lines.append('(empty)')
                else:
                    for ino_id, itype, size, flags, name in entries:
                        kind = 'DIR ' if itype == GNO_INODE_DIR else ('BIN ' if flags & 1 else 'FILE')
                        color = 12 if itype == GNO_INODE_DIR else (10 if flags & 1 else 7)
                        ln = f'  [{ino_id:03d}] {kind} {size:5d}B  {name}'
                        self._println(ln, fg=color)
                        out_lines.append(ln)

        elif cmd == 'mkdir':
            if not args:
                ln = 'usage: mkdir <path>'
                self._println(ln, fg=3)
            else:
                rc = self.k.mkdir(args[0])
                if rc < 0:
                    ln = f'mkdir: failed ({rc}) for {args[0]}'
                    self._println(ln, fg=9)
                else:
                    ln = f'created dir {args[0]} (inode {rc})'
                    self._println(ln, fg=10)
            out_lines.append(ln)

        elif cmd == 'cd':
            target = args[0] if args else '/home'
            nid = self.k.resolve_path(target)
            if nid < 0:
                ln = f'cd: no such directory: {target}'
                self._println(ln, fg=9)
                out_lines.append(ln)
            else:
                self.k.cwd_inode = nid
                ln = self.k.pwd()
                out_lines.append(ln)

        elif cmd == 'cat':
            if not args:
                ln = 'usage: cat <path>'
                self._println(ln, fg=3)
                out_lines.append(ln)
            else:
                data = self.k.read_file(args[0])
                if data is None:
                    ln = f'cat: {args[0]}: No such file'
                    self._println(ln, fg=9)
                    out_lines.append(ln)
                else:
                    txt = data.decode('ascii', errors='replace').rstrip('\n')
                    for line in txt.splitlines() or ['']:
                        self._println(line, fg=7)
                        out_lines.append(line)

        elif cmd in ('write', 'append'):
            if len(args) < 2:
                ln = f'usage: {cmd} <path> <text...>'
                self._println(ln, fg=3)
            else:
                path = args[0]
                payload = (' '.join(args[1:]) + '\n').encode('ascii', errors='replace')
                rc = self.k.write_file(path, payload, append=(cmd == 'append'))
                if rc < 0:
                    ln = f'{cmd}: failed ({rc}) on {path}'
                    self._println(ln, fg=9)
                else:
                    ln = f'wrote {rc} bytes to {path}'
                    self._println(ln, fg=10)
            out_lines.append(ln)

        elif cmd == 'rm':
            if not args:
                ln = 'usage: rm <path>'
                self._println(ln, fg=3)
            else:
                rc = self.k.unlink(args[0])
                if rc < 0:
                    ln = f'rm: cannot remove {args[0]} (rc={rc})'
                    self._println(ln, fg=9)
                else:
                    ln = f'removed {args[0]}'
                    self._println(ln, fg=10)
            out_lines.append(ln)

        elif cmd == 'stat':
            if not args:
                ln = 'usage: stat <path>'
                self._println(ln, fg=3)
            else:
                nid = self.k.resolve_path(args[0])
                if nid < 0:
                    ln = f'stat: {args[0]}: not found'
                    self._println(ln, fg=9)
                else:
                    data = self.k.read_file(args[0])
                    kind = 'FILE' if data is not None else 'DIR'
                    sz = len(data) if data is not None else len(self.k.list_dir(args[0]) or [])
                    ln = f'inode={nid} type={kind} size={sz} path={args[0]}'
                    self._println(ln, fg=14)
            out_lines.append(ln)

        elif cmd == 'sync':
            wb = self.k.wal_commit_sparse()
            ln = f'WAL checkpoint committed: {wb} bytes written (sha={self.k.vfs_sha256()[:12]})'
            self._println(ln, fg=10)
            out_lines.append(ln)

        elif cmd == 'crash_test':
            self.k.wal_commit_sparse()
            before = self.k.vfs_sha256()
            self.k.simulate_crash_and_recover()
            after = self.k.vfs_sha256()
            ok = (before == after)
            ln = f'CRASH+WAL RECOVERY: {"PASS" if ok else "FAIL"} (sha={after[:12]})'
            self._println(ln, fg=10 if ok else 9)
            out_lines.append(ln)

        elif cmd == 'compile':
            if len(args) < 2:
                ln = 'usage: compile <src.gno> <out.bin>'
                self._println(ln, fg=3)
            else:
                src = self.k.read_file(args[0])
                if src is None:
                    ln = f'compile: source not found: {args[0]}'
                    self._println(ln, fg=9)
                else:
                    try:
                        blob = compile_gno_asm(src.decode('ascii'))
                        rc = self.k.write_file(args[1], blob, append=False, flags=1)
                        ln = f'compiled {args[0]} -> {args[1]} ({rc}B, executable)'
                        self._println(ln, fg=10)
                    except Exception as exc:
                        ln = f'compile error: {exc}'
                        self._println(ln, fg=9)
            out_lines.append(ln)

        elif cmd == 'run':
            if not args:
                ln = 'usage: run <bin_path> [n_tasks]'
                self._println(ln, fg=3)
            else:
                blob = self.k.read_file(args[0])
                n_tasks = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 1024
                if blob is None:
                    ln = f'run: executable not found: {args[0]}'
                    self._println(ln, fg=9)
                else:
                    try:
                        res = execute_gnob_parallel(blob, n_tasks=n_tasks)
                        ln = (f'EXEC {args[0]}: {res["n_tasks"]} tasks, '
                              f'r0_sum=0x{res["r0_sum"]:08x}, r0_xor=0x{res["r0_xor"]:08x}, '
                              f'r0[0..3]={res["sample_r0"]}')
                        self._println(ln, fg=14)
                        self.k.write_file('/proc/last_run', (ln + '\n').encode('ascii'))
                    except Exception as exc:
                        ln = f'run error: {exc}'
                        self._println(ln, fg=9)
            out_lines.append(ln)

        elif cmd == 'ps':
            hdr = '  PID  PRIO  TASK             STATE'
            self._println(hdr, fg=11)
            out_lines.append(hdr)
            for pid, prio, name, state in self.procs:
                ln = f'  {pid:<4d} {prio:<5s} {name:<16s} {state}'
                self._println(ln, fg=7)
                out_lines.append(ln)

        else:
            ln = f'gno-sh: command not found: {cmd} (try "help")'
            self._println(ln, fg=9)
            out_lines.append(ln)

        self.k.gfx_rasterize(dirty_only=True)
        return '\n'.join(out_lines)
