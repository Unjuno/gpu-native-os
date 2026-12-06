"""GPU-Native OS v3.3 Developer Shell (`GNO-Shell v3.3`) with Multi-Process IPC DAG (`dag`)."""
from experiments.v32.shell import GnoShellV32
from experiments.v33.runtime import compile_gnoc_v33, execute_dag_native

DEFAULT_STAGE1_PRODUCER = """// Stage 1 Producer: generates 32-bit mixed hash stream
let h = (tid * 0x9E3779B1) ^ 0xA5A5A5A5;
h = h ^ (h >> 16);
h = h * 0x85EBCA6B;
return h ^ (h >> 13);
"""

DEFAULT_STAGE2_CONSUMER = """// Stage 2 Consumer: reads `in0` directly from Stage 1's GPU IPC pipe
let x = in0;
for r in 0..2 {
    if ((x & 1) == 1) {
        x = (x * 3 + 1) ^ (r + 17);
    } else {
        x = (x >> 1) ^ 0x5555;
    }
}
return x;
"""

DEFAULT_V33_SCRIPT = """# Zero-Copy Multi-Process GPU IPC Pipeline Demo
cc /home/producer.gnoc /bin/producer
cc /home/consumer.gnoc /bin/consumer
dag /bin/producer /bin/consumer 65536
sync
ps
"""


class GnoShellV33(GnoShellV32):
    """v3.3 Shell supporting `in0` in `cc` and `dag <binA> <binB> [n_tasks]`."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec)
        self.k.write_file('/home/producer.gnoc', DEFAULT_STAGE1_PRODUCER.encode('ascii'))
        self.k.write_file('/home/consumer.gnoc', DEFAULT_STAGE2_CONSUMER.encode('ascii'))
        self.k.write_file('/home/ipc_demo.sh', DEFAULT_V33_SCRIPT.encode('ascii'))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('  GPU-Native OS v3.3.0-ipc  |  GNO-IPC Zero-Copy Pipes + Fused Multi-Proc DAG\n', fg=14, bg=0)
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('Ready: cc <src.gnoc> <bin> -> dag <binA> <binB> <N> | run | bench | sh\n\n', fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith('#'):
            return ''
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd == 'cc' and len(args) >= 2:
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write('gno@gpu', fg=10, bg=0)
                self.k.tty_write(':', fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write('$ ', fg=11, bg=0)
                self.k.tty_write(cmdline + '\n', fg=15, bg=0)
            src = self.k.read_file(args[0])
            if src is None:
                ln = f'cc: source not found: {args[0]}'
                if not suppress_tty: self._println(ln, fg=9)
            else:
                try:
                    blob = compile_gnoc_v33(src.decode('ascii'))
                    rc = self.k.write_file(args[1], blob, append=False, flags=1)
                    ln = f'cc: compiled {args[0]} -> {args[1]} ({rc}B, {(rc - 8)//8} ops)'
                    if not suppress_tty: self._println(ln, fg=10)
                except Exception as exc:
                    ln = f'cc error: {exc}'
                    if not suppress_tty: self._println(ln, fg=9)
            if not suppress_tty: self.k.gfx_rasterize(dirty_only=True)
            return ln

        if cmd == 'dag':
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write('gno@gpu', fg=10, bg=0)
                self.k.tty_write(':', fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write('$ ', fg=11, bg=0)
                self.k.tty_write(cmdline + '\n', fg=15, bg=0)
            if len(args) < 2:
                ln = 'usage: dag <binA> <binB> [n_tasks]'
                if not suppress_tty: self._println(ln, fg=3)
                return ln
            ba = self.k.read_file(args[0])
            bb = self.k.read_file(args[1])
            n_tasks = int(args[2]) if len(args) >= 3 and args[2].isdigit() else 65536
            if ba is None or bb is None:
                ln = f'dag: binary not found ({args[0]} | {args[1]})'
                if not suppress_tty: self._println(ln, fg=9)
                return ln
            out_lines = [f'GNO-IPC DAG {args[0]} | {args[1]} ({n_tasks} tasks, bit-exact 32-bit):']
            if not suppress_tty: self._println(out_lines[0], fg=11)
            base_us = None
            last_res = None
            for mode in ('staged_copy', 'zero_copy_soa', 'fused_jit'):
                execute_dag_native(ba, bb, n_tasks=n_tasks, mode=mode)
                r = execute_dag_native(ba, bb, n_tasks=n_tasks, mode=mode)
                last_res = r
                us = r['elapsed_us']
                if mode == 'staged_copy': base_us = us
                spd = (base_us / us) if (base_us and us > 0) else 1.0
                mtps = (n_tasks / us) if us > 0 else 0.0
                ln = (f'  {mode:13s}: {us:7.2f} us | {mtps:7.1f} M/s | {spd:6.2f}x | '
                      f'ipc={r["ipc_bytes_moved"]:6d}B | sha={r["r0_sha256"][:8]}')
                if not suppress_tty: self._println(ln, fg=10 if mode == 'fused_jit' else 7)
                out_lines.append(ln)
            pid = self.next_pid
            self.next_pid += 1
            self.proc_history.append((pid, 'IPC-DAG', f'{args[0]}|{args[1]}'[:16], n_tasks, last_res['r0_sum'], last_res['elapsed_us']))
            if not suppress_tty: self.k.gfx_rasterize(dirty_only=True)
            return '\n'.join(out_lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
