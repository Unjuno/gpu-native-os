"""GPU-Native OS v3.6 Shell (`GNO-Shell v3.6`) with `nproc` & Multi-Core `dag_mp`."""
import os

from experiments.v35.shell import GnoShellV35
from experiments.v36.runtime import execute_nstage_mp


DEFAULT_V36_SCRIPT = """# 1,048,576-Task Multi-Core / Multi-SM Scaling Benchmark
nproc
cc /home/producer.gnoc /bin/s1
cc /home/consumer.gnoc /bin/s2
cc /home/scorer.gnoc /bin/s3
dag_mp /bin/s1 /bin/s2 /bin/s3 1048576
ps
"""


class GnoShellV36(GnoShellV35):
    """v3.6 Shell adding `nproc` and `dag_mp <b1> <b2> [b3..] <n_tasks>`."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True,
                 boot_image_bytes: bytes = None):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec,
                         boot_image_bytes=boot_image_bytes)
        self.k.write_file('/home/mp_demo.sh', DEFAULT_V36_SCRIPT.encode('ascii'))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('  GPU-Native OS v3.6.0-mp  |  Persistent Multi-SM Worker Pool + C11 GNO-FSIMG\n', fg=14, bg=0)
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('Ready: nproc | dag_mp <b1> <b2> [b3..] <N> | dag_n | cc | edit | save_img\n\n', fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith('#'):
            return ''
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ('nproc', 'dag_mp'):
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write('gno@gpu', fg=10, bg=0)
                self.k.tty_write(':', fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write('$ ', fg=11, bg=0)
                self.k.tty_write(cmdline + '\n', fg=15, bg=0)

            avail = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
            if cmd == 'nproc':
                ln = f'online_workers={avail} (persistent lock-free pthread SM pool)'
                if not suppress_tty: self._println(ln, fg=14)
                if not suppress_tty: self.k.gfx_rasterize(dirty_only=True)
                return ln

            if len(args) < 2:
                ln = 'usage: dag_mp <bin1> <bin2> [bin3...] [n_tasks]'
                if not suppress_tty: self._println(ln, fg=3)
                return ln
            if args[-1].isdigit():
                n_tasks = int(args[-1])
                bin_paths = args[:-1]
            else:
                n_tasks = 1048576
                bin_paths = args
            blobs = []
            for bp in bin_paths:
                b = self.k.read_file(bp)
                if b is None:
                    ln = f'dag_mp: binary not found: {bp}'
                    if not suppress_tty: self._println(ln, fg=9)
                    return ln
                blobs.append(b)
            out_lines = [f'GNO-MP ({len(blobs)} stages, {n_tasks} tasks, 0B DRAM, 1T vs {avail}T):']
            if not suppress_tty: self._println(out_lines[0], fg=11)
            t_list = [1] if avail == 1 else [1, avail]
            base_us = None
            last_res = None
            for nt in t_list:
                execute_nstage_mp(blobs, n_tasks=n_tasks, n_threads=nt)
                r = execute_nstage_mp(blobs, n_tasks=n_tasks, n_threads=nt)
                last_res = r
                us = r['elapsed_us']
                if nt == 1: base_us = us
                spd = (base_us / us) if (base_us and us > 0) else 1.0
                mtps = (n_tasks / us) if us > 0 else 0.0
                ln = f'  {nt:2d}T worker pool: {us:7.2f} us | {mtps:7.1f} M/s | {spd:4.2f}x scaling | sum=0x{r["r0_sum"]:08x}'
                if not suppress_tty: self._println(ln, fg=10 if nt == avail else 7)
                out_lines.append(ln)
            pid = self.next_pid
            self.next_pid += 1
            self.proc_history.append((pid, f'MP-{avail}T', f'{len(blobs)}stg:{bin_paths[0].rsplit("/", 1)[-1]}'[:16],
                                      n_tasks, last_res['r0_sum'], last_res['elapsed_us']))
            if not suppress_tty: self.k.gfx_rasterize(dirty_only=True)
            return '\n'.join(out_lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
