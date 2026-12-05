"""GPU-Native OS v3.4 Developer Shell (`GNO-Shell v3.4`) with N-Stage Collective DAG (`dag_n`)."""
from experiments.v33.shell import (
    DEFAULT_STAGE1_PRODUCER,
    DEFAULT_STAGE2_CONSUMER,
    GnoShellV33,
)
from experiments.v34.runtime import execute_nstage_native

DEFAULT_STAGE3_SCORER = """// Stage 3 Scorer: predicated threshold filter -> 0 or bounded score (for SUM/MIN/MAX/COUNT_NZ)
let y = in0 & 0xFFFF;
if (y < 32768) {
    y = 0;
} else {
    y = (y - 32768) ^ 0x1357;
}
return y;
"""

DEFAULT_V34_SCRIPT = """# 3-Stage Zero-Materialization GPU Collective Pipeline
cc /home/producer.gnoc /bin/s1_gen
cc /home/consumer.gnoc /bin/s2_mix
cc /home/scorer.gnoc /bin/s3_score
dag_n /bin/s1_gen /bin/s2_mix /bin/s3_score 65536
sync
ps
"""


class GnoShellV34(GnoShellV33):
    """v3.4 Shell adding `dag_n <bin1> <bin2> [bin3 ...] <n_tasks>` with 5 collective reductions."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec)
        self.k.write_file('/home/scorer.gnoc', DEFAULT_STAGE3_SCORER.encode('ascii'))
        self.k.write_file('/home/nstage_demo.sh', DEFAULT_V34_SCRIPT.encode('ascii'))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('  GPU-Native OS v3.4.0-dag | N-Stage Zero-Materialization Collective Reductions\n', fg=14, bg=0)
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('Ready: cc *.gnoc -> dag_n <b1> <b2> [b3..] <N> | dag | run | bench | sh\n\n', fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith('#'):
            return ''
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd == 'dag_n':
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write('gno@gpu', fg=10, bg=0)
                self.k.tty_write(':', fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write('$ ', fg=11, bg=0)
                self.k.tty_write(cmdline + '\n', fg=15, bg=0)
            if len(args) < 2:
                ln = 'usage: dag_n <bin1> <bin2> [bin3...] [n_tasks]'
                if not suppress_tty: self._println(ln, fg=3)
                return ln
            if args[-1].isdigit():
                n_tasks = int(args[-1])
                bin_paths = args[:-1]
            else:
                n_tasks = 65536
                bin_paths = args
            blobs = []
            for bp in bin_paths:
                b = self.k.read_file(bp)
                if b is None:
                    ln = f'dag_n: binary not found: {bp}'
                    if not suppress_tty: self._println(ln, fg=9)
                    return ln
                blobs.append(b)
            pipe_label = ' | '.join(bp.rsplit('/', 1)[-1] for bp in bin_paths)
            out_lines = [f'GNO-DAG ({len(blobs)} stages: {pipe_label}, {n_tasks} tasks):']
            if not suppress_tty: self._println(out_lines[0], fg=11)
            base_us = None
            last_res = None
            for mode in ('staged_copy', 'zero_copy_soa', 'fused_reduce_jit'):
                execute_nstage_native(blobs, n_tasks=n_tasks, mode=mode)
                r = execute_nstage_native(blobs, n_tasks=n_tasks, mode=mode)
                last_res = r
                us = r['elapsed_us']
                if mode == 'staged_copy': base_us = us
                spd = (base_us / us) if (base_us and us > 0) else 1.0
                mtps = (n_tasks / us) if us > 0 else 0.0
                ln = (f'  {mode:16s}: {us:7.2f} us | {mtps:7.1f} M/s | {spd:6.2f}x | '
                      f'dram={r["dram_bytes_moved"]:7d}B')
                if not suppress_tty: self._println(ln, fg=10 if mode == 'fused_reduce_jit' else 7)
                out_lines.append(ln)
            agg = (f'  REDUCE: sum=0x{last_res["r0_sum"]:08x} xor=0x{last_res["r0_xor"]:08x} '
                   f'min={last_res["r0_min"]} max={last_res["r0_max"]} nz={last_res["r0_count_nz"]}')
            if not suppress_tty: self._println(agg, fg=14)
            out_lines.append(agg)
            pid = self.next_pid
            self.next_pid += 1
            self.proc_history.append((pid, 'DAG-N', f'{len(blobs)}stg:{bin_paths[0].rsplit("/", 1)[-1]}'[:16],
                                      n_tasks, last_res['r0_sum'], last_res['elapsed_us']))
            if not suppress_tty: self.k.gfx_rasterize(dirty_only=True)
            return '\n'.join(out_lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
