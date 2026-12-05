"""GPU-Native OS v3.2 Developer Shell (`GNO-Shell v3.2`) with built-in `cc` GNO-C compiler."""
from experiments.v31.shell import GnoShellV31
from experiments.v32.gnoc_compiler import compile_gnoc_to_gnob32
from experiments.v32.runtime import execute_gnb2_native

DEFAULT_COLLATZ_GNOC = """// GNO-C: 4-step Collatz-Hash with data-dependent branching (lowered to branchless SEL)
let x = (tid * 0x9E3779B1) ^ 0x5A5A5A5A;
for step in 0..4 {
    let odd = x & 1;
    if (odd == 1) {
        x = x * 3 + 1;
    } else {
        x = x >> 1;
    }
    x = x ^ (step * 0x10101);
}
return x;
"""

DEFAULT_CLAMP_GNOC = """// GNO-C: Piecewise branchless clamp + bitmix
let v = (tid * 73 + 19) & 0xFFFF;
if (v < 16384) {
    v = v * 5 + 11;
} else {
    v = (v >> 2) ^ 0xBEEF;
}
return v;
"""

DEFAULT_V32_SCRIPT = """# GNO-C High-Level Developer Workflow
cc /home/collatz.gnoc /bin/collatz
run /bin/collatz 65536 jit
bench /bin/collatz 65536
sync
ps
"""


class GnoShellV32(GnoShellV31):
    """v3.2 Shell adding `cc <src.gnoc> <out.bin>` and transparent GNB2 execution in `run`/`bench`."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec)
        self.k.write_file('/home/collatz.gnoc', DEFAULT_COLLATZ_GNOC.encode('ascii'))
        self.k.write_file('/home/clamp.gnoc', DEFAULT_CLAMP_GNOC.encode('ascii'))
        self.k.write_file('/home/gnoc_demo.sh', DEFAULT_V32_SCRIPT.encode('ascii'))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('  GPU-Native OS v3.2.0-gnoc | GNO-C Compiler (if/else SEL + for) + SM70+ CUDA\n', fg=14, bg=0)
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('Ready: cc <src.gnoc> <bin> -> run <bin> <N> [interp|soa|jit] | bench | sh\n\n', fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith('#'):
            return ''
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd == 'cc':
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write('gno@gpu', fg=10, bg=0)
                self.k.tty_write(':', fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write('$ ', fg=11, bg=0)
                self.k.tty_write(cmdline + '\n', fg=15, bg=0)
            if len(args) < 2:
                ln = 'usage: cc <src.gnoc> <out.bin>'
                if not suppress_tty: self._println(ln, fg=3)
            else:
                src = self.k.read_file(args[0])
                if src is None:
                    ln = f'cc: source not found: {args[0]}'
                    if not suppress_tty: self._println(ln, fg=9)
                else:
                    try:
                        blob = compile_gnoc_to_gnob32(src.decode('ascii'))
                        rc = self.k.write_file(args[1], blob, append=False, flags=1)
                        n_insts = (rc - 8) // 8
                        ln = f'cc: compiled {args[0]} -> {args[1]} ({rc}B, {n_insts} predicated ops)'
                        if not suppress_tty: self._println(ln, fg=10)
                    except Exception as exc:
                        ln = f'cc error: {exc}'
                        if not suppress_tty: self._println(ln, fg=9)
            if not suppress_tty:
                self.k.gfx_rasterize(dirty_only=True)
            return ln

        if cmd in ('run', 'bench') and args:
            blob = self.k.read_file(args[0])
            if blob is not None and blob[:4] == b'GNB2':
                self.cmd_count += 1
                cwd = self.k.pwd()
                if echo_prompt and not suppress_tty:
                    self.k.tty_write('gno@gpu', fg=10, bg=0)
                    self.k.tty_write(':', fg=7, bg=0)
                    self.k.tty_write(cwd, fg=12, bg=0)
                    self.k.tty_write('$ ', fg=11, bg=0)
                    self.k.tty_write(cmdline + '\n', fg=15, bg=0)
                n_tasks = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 65536
                if cmd == 'run':
                    bk = args[2].lower() if len(args) >= 3 else 'jit'
                    r = execute_gnb2_native(blob, n_tasks=n_tasks, backend=bk)
                    pid = self.next_pid
                    self.next_pid += 1
                    us = r['elapsed_us']
                    mtps = (n_tasks / us) if us > 0 else 0.0
                    self.proc_history.append((pid, f'C-{bk.upper()}', args[0], n_tasks, r['r0_sum'], us))
                    ln = (f'PID {pid} [GNOC-{bk.upper()}] {args[0]}: {n_tasks} tasks in {us:.2f} us '
                          f'({mtps:.1f} M/s) sum=0x{r["r0_sum"]:08x}')
                    if not suppress_tty: self._println(ln, fg=14)
                    self.k.write_file('/proc/last_run', (ln + '\n').encode('ascii'))
                    if not suppress_tty: self.k.gfx_rasterize(dirty_only=True)
                    return ln
                else:
                    out_lines = [f'BENCH GNO-C {args[0]} ({n_tasks} tasks, branchless predicated):']
                    if not suppress_tty: self._println(out_lines[0], fg=11)
                    base_us = None
                    for b in ('interp', 'soa', 'jit'):
                        execute_gnb2_native(blob, n_tasks=n_tasks, backend=b)
                        r = execute_gnb2_native(blob, n_tasks=n_tasks, backend=b)
                        us = r['elapsed_us']
                        if b == 'interp': base_us = us
                        spd = (base_us / us) if (base_us and us > 0) else 1.0
                        mtps = (n_tasks / us) if us > 0 else 0.0
                        ln = f'  {b:6s}: {us:7.2f} us | {mtps:7.1f} M/s | {spd:5.2f}x | sha={r["r0_sha256"][:10]}'
                        if not suppress_tty: self._println(ln, fg=10 if b == 'jit' else 7)
                        out_lines.append(ln)
                    if not suppress_tty: self.k.gfx_rasterize(dirty_only=True)
                    return '\n'.join(out_lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
