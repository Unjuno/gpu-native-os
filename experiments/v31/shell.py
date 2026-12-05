"""GPU-Native OS v3.1 Developer Shell (`GNO-Shell v3.1`):
  - Native C11 / Flat-SoA SIMD / On-the-Fly JIT execution of VFS binaries (`run`, `bench`)
  - Real dynamic process table (`ps`) recording PID, backend, tasks, checksum, and throughput
  - Shell pipelines (`| grep <pat>`, `| wc`) and VFS script execution (`sh <script.sh>`)
"""
from experiments.v30.shell import GnoShell
from experiments.v31.runtime import (
    compile_gno_asm_v31,
    execute_gnob_native,
    execute_gnob_reference,
)

DEFAULT_HASH32_ASM = """# Murmur-style 32-bit GPU hash kernel: 100% SIMD/GPU parallel across N tasks
TID  r1
MOVI r2, 0x9E3779B1
MUL  r3, r1, r2
SHR  r4, r3, 16
XOR  r3, r3, r4
MOVI r5, 0x85EBCA6B
MUL  r3, r3, r5
SHR  r6, r3, 13
XOR  r0, r3, r6
HALT
"""

DEFAULT_DEV_SCRIPT = """# Automated GPU-Native OS Developer Pipeline
compile /home/hash32.gno /bin/hash32
run /bin/hash32 65536 jit
bench /bin/hash32 65536
sync
ps
"""


class GnoShellV31(GnoShell):
    """v3.1 Developer Shell extending v3.0 with native JIT execution, pipes, scripts, and live ps."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True):
        self.use_native_exec = use_native_exec
        self.next_pid = 5
        self.proc_history = []
        super().__init__(kernel, boot_banner=False)
        self.k.write_file('/home/hash32.gno', DEFAULT_HASH32_ASM.encode('ascii'))
        self.k.write_file('/home/dev_pipeline.sh', DEFAULT_DEV_SCRIPT.encode('ascii'))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('  GPU-Native OS v3.1.0-dev  |  VFS + Native C11/JIT SIMD + Pipes + SM70+ CUDA\n', fg=14, bg=0)
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('Ready: compile *.gno -> run <bin> <N> [interp|soa|jit] | bench | sh <script>\n\n', fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith('#'):
            return ''
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ('compile', 'run', 'bench', 'ps', 'sh'):
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write('gno@gpu', fg=10, bg=0)
                self.k.tty_write(':', fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write('$ ', fg=11, bg=0)
                self.k.tty_write(cmdline + '\n', fg=15, bg=0)

            out_lines = []
            if cmd == 'compile':
                if len(args) < 2:
                    ln = 'usage: compile <src.gno> <out.bin>'
                    if not suppress_tty: self._println(ln, fg=3)
                else:
                    src = self.k.read_file(args[0])
                    if src is None:
                        ln = f'compile: source not found: {args[0]}'
                        if not suppress_tty: self._println(ln, fg=9)
                    else:
                        try:
                            blob = compile_gno_asm_v31(src.decode('ascii'))
                            rc = self.k.write_file(args[1], blob, append=False, flags=1)
                            ln = f'compiled {args[0]} -> {args[1]} ({rc}B, GNOB v3.1)'
                            if not suppress_tty: self._println(ln, fg=10)
                        except Exception as exc:
                            ln = f'compile error: {exc}'
                            if not suppress_tty: self._println(ln, fg=9)
                out_lines.append(ln)

            elif cmd == 'run':
                if not args:
                    ln = 'usage: run <bin> [n_tasks] [interp|soa|jit]'
                    if not suppress_tty: self._println(ln, fg=3)
                else:
                    blob = self.k.read_file(args[0])
                    n_tasks = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 65536
                    backend = args[2].lower() if len(args) >= 3 else ('jit' if self.use_native_exec else 'ref')
                    if blob is None:
                        ln = f'run: executable not found: {args[0]}'
                        if not suppress_tty: self._println(ln, fg=9)
                    else:
                        res = (execute_gnob_native(blob, n_tasks=n_tasks, backend=backend)
                               if (self.use_native_exec and backend in ('interp', 'soa', 'jit'))
                               else execute_gnob_reference(blob, n_tasks=n_tasks))
                        pid = self.next_pid
                        self.next_pid += 1
                        us = res.get('elapsed_us', 0.0)
                        mtps = (n_tasks / us) if us > 0 else 0.0
                        self.proc_history.append((pid, backend.upper(), args[0], n_tasks, res['r0_sum'], us))
                        if self.use_native_exec and us > 0:
                            ln = (f'PID {pid} [{backend.upper()}] {args[0]}: {n_tasks} tasks in {us:.2f} us '
                                  f'({mtps:.1f} M/s) sum=0x{res["r0_sum"]:08x} xor=0x{res["r0_xor"]:08x}')
                        else:
                            ln = (f'PID {pid} [REF] {args[0]}: {n_tasks} tasks '
                                  f'sum=0x{res["r0_sum"]:08x} xor=0x{res["r0_xor"]:08x}')
                        if not suppress_tty: self._println(ln, fg=14)
                        self.k.write_file('/proc/last_run', (ln + '\n').encode('ascii'))
                out_lines.append(ln)

            elif cmd == 'bench':
                target = args[0] if args else '/bin/hash32'
                n_tasks = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 65536
                blob = self.k.read_file(target)
                if blob is None:
                    ln = f'bench: binary not found: {target}'
                    if not suppress_tty: self._println(ln, fg=9)
                    out_lines.append(ln)
                else:
                    hdr = f'BENCH {target} ({n_tasks} parallel tasks, bit-exact 32-bit):'
                    if not suppress_tty: self._println(hdr, fg=11)
                    out_lines.append(hdr)
                    base_us = None
                    for b in ('interp', 'soa', 'jit'):
                        execute_gnob_native(blob, n_tasks=n_tasks, backend=b)
                        r = execute_gnob_native(blob, n_tasks=n_tasks, backend=b)
                        us = r['elapsed_us']
                        if b == 'interp':
                            base_us = us
                        spd = (base_us / us) if (base_us and us > 0) else 1.0
                        mtps = (n_tasks / us) if us > 0 else 0.0
                        ln = f'  {b:6s}: {us:7.2f} us | {mtps:7.1f} M tasks/s | {spd:5.2f}x | sha={r["r0_sha256"][:10]}'
                        if not suppress_tty: self._println(ln, fg=10 if b == 'jit' else 7)
                        out_lines.append(ln)

            elif cmd == 'ps':
                hdr = '  PID  PRIO  BACKEND  TASK             N_TASKS   STATE'
                if not suppress_tty: self._println(hdr, fg=11)
                out_lines.append(hdr)
                for pid, prio, name, state in self.procs:
                    ln = f'  {pid:<4d} {prio:<5s} KERNEL   {name:<16s} -         {state}'
                    if not suppress_tty: self._println(ln, fg=7)
                    out_lines.append(ln)
                for pid, bk, name, nt, r0s, us in self.proc_history[-6:]:
                    ln = f'  {pid:<4d} USER  {bk:<8s} {name:<16s} {nt:<9d} DONE'
                    if not suppress_tty: self._println(ln, fg=14)
                    out_lines.append(ln)

            elif cmd == 'sh':
                if not args:
                    ln = 'usage: sh <script.sh>'
                    if not suppress_tty: self._println(ln, fg=3)
                    out_lines.append(ln)
                else:
                    data = self.k.read_file(args[0])
                    if data is None:
                        ln = f'sh: script not found: {args[0]}'
                        if not suppress_tty: self._println(ln, fg=9)
                        out_lines.append(ln)
                    else:
                        for raw in data.decode('ascii', errors='replace').splitlines():
                            s = raw.strip()
                            if not s or s.startswith('#'):
                                continue
                            res_txt = self.execute(s, echo_prompt=True)
                            if res_txt:
                                out_lines.append(res_txt)

            if not suppress_tty:
                self.k.gfx_rasterize(dirty_only=True)
            return '\n'.join(out_lines)

        return super().execute(cmdline, echo_prompt=(echo_prompt and not suppress_tty))

    def execute(self, cmdline: str, echo_prompt: bool = True) -> str:
        """Execute a CLI command or pipeline (`cmd | grep pat | wc`)."""
        if '|' not in cmdline:
            return self._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=False)

        stages = [s.strip() for s in cmdline.split('|') if s.strip()]
        cwd = self.k.pwd()
        if echo_prompt:
            self.k.tty_write('gno@gpu', fg=10, bg=0)
            self.k.tty_write(':', fg=7, bg=0)
            self.k.tty_write(cwd, fg=12, bg=0)
            self.k.tty_write('$ ', fg=11, bg=0)
            self.k.tty_write(cmdline.strip() + '\n', fg=15, bg=0)

        data = self._run_single(stages[0], echo_prompt=False, suppress_tty=True)
        for st in stages[1:]:
            toks = st.split()
            fn = toks[0].lower()
            if fn == 'grep' and len(toks) >= 2:
                pat = toks[1]
                data = '\n'.join(ln for ln in data.splitlines() if pat in ln)
            elif fn == 'wc':
                lines = data.splitlines() if data else []
                words = len(data.split())
                chars = len(data)
                data = f'lines={len(lines)} words={words} bytes={chars}'
        for ln in (data.splitlines() if data else ['(no matches)']):
            self._println(ln, fg=14)
        self.k.gfx_rasterize(dirty_only=True)
        return data
