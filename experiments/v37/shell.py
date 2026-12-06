"""GPU-Native OS v3.7 Shell (`GNO-Shell v3.7`) with `sched`, `sched_bench`, `top`, and `shm`."""
import os

from experiments.v36.shell import GnoShellV36


DEFAULT_V37_SCRIPT = """# GPU-Native OS v3.7: Tile-Granular Preemptive Multi-Tenant Scheduler + GNO-SHM
sched
cc /home/clamp.gnoc /bin/rt_ui
cc /home/producer.gnoc /bin/bg_s1
cc /home/consumer.gnoc /bin/bg_s2
cc /home/scorer.gnoc /bin/bg_s3
sched_bench 2097152 4096 4096
shm
"""


class GnoShellV37(GnoShellV36):
    """v3.7 Shell adding `sched` / `top`, `sched_bench`, and `shm`."""

    def __init__(
        self,
        kernel,
        boot_banner: bool = True,
        use_native_exec: bool = True,
        boot_image_bytes: bytes = None,
    ):
        super().__init__(
            kernel,
            boot_banner=False,
            use_native_exec=use_native_exec,
            boot_image_bytes=boot_image_bytes,
        )
        self.k.write_file("/home/sched_demo.sh", DEFAULT_V37_SCRIPT.encode("ascii"))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v3.7.0-sched | Preemptive Tile Scheduler + Zero-Copy GNO-SHM\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: sched | top | sched_bench [bg] [rt] [Q] | shm | dag_mp | cc | save_img\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("sched", "top", "sched_bench", "shm"):
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write("gno@gpu", fg=10, bg=0)
                self.k.tty_write(":", fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write("$ ", fg=11, bg=0)
                self.k.tty_write(cmdline + "\n", fg=15, bg=0)

            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd in ("sched", "top"):
                lines = [
                    f"GNO-SCHED: 32-slot lock-free bitmask (4 prio bands x 8 slots) | workers={avail}",
                    "  P0[0..7]=RT/Interactive | P1[8..15]=High | P2[16..23]=Normal | P3[24..31]=BG",
                ]
                st = getattr(self.k, "_last_sched_stats", None)
                if st:
                    lines.append(
                        f"  last={st['mode']} P0={st['p0']['turnaround_us']:.2f}us "
                        f"P3={st['p3']['turnaround_us']:.2f}us preempts={st['p3_preemptions']}"
                    )
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty:
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            if cmd == "shm":
                if args:
                    ch = self.k.shm_read(args[0])
                    if ch is None:
                        ln = f"shm: channel not found: {args[0]}"
                        if not suppress_tty:
                            self._println(ln, fg=9)
                        return ln
                    ln = (
                        f"shm/{ch['name']}: prio=P{ch['prio']} N={ch['n_tasks']} "
                        f"sum=0x{ch['sum']:08x} xor=0x{ch['xor']:08x} "
                        f"lat={ch['turnaround_us']:.2f}us gen={ch['seq_gen']}"
                    )
                    if not suppress_tty:
                        self._println(ln, fg=10)
                        self.k.gfx_rasterize(dirty_only=True)
                    return ln
                chans = self.k.shm_list()
                if not chans:
                    ln = "GNO-SHM: (empty)"
                    if not suppress_tty:
                        self._println(ln, fg=7)
                        self.k.gfx_rasterize(dirty_only=True)
                    return ln
                lines = [f"GNO-SHM channels ({len(chans)} active, 0B VFS I/O):"]
                for ch in chans:
                    lines.append(
                        f"  {ch['name']:14s} P{ch['prio']} N={ch['n_tasks']:7d} "
                        f"sum=0x{ch['sum']:08x} lat={ch['turnaround_us']:7.2f}us"
                    )
                for i, ln in enumerate(lines):
                    if not suppress_tty:
                        self._println(ln, fg=11 if i == 0 else 10)
                if not suppress_tty:
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            bg_tasks = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 2_097_152
            rt_tasks = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 4_096
            quantum = int(args[2]) if len(args) >= 3 and args[2].isdigit() else 4_096

            p0_blob = self.k.read_file("/bin/rt_ui")
            p3_blobs = [
                self.k.read_file("/bin/bg_s1"),
                self.k.read_file("/bin/bg_s2"),
                self.k.read_file("/bin/bg_s3"),
            ]
            if p0_blob is None or any(b is None for b in p3_blobs):
                ln = "sched_bench: compile /bin/rt_ui and /bin/bg_s{1,2,3} first"
                if not suppress_tty:
                    self._println(ln, fg=9)
                return ln

            self.k.run_sched_scenario([p0_blob], p3_blobs, mode="fifo", bg_tasks=bg_tasks, rt_tasks=rt_tasks, quantum=quantum, publish_shm=False)
            r_fifo = self.k.run_sched_scenario([p0_blob], p3_blobs, mode="fifo", bg_tasks=bg_tasks, rt_tasks=rt_tasks, quantum=quantum, publish_shm=True)
            self.k.run_sched_scenario([p0_blob], p3_blobs, mode="preemptive", bg_tasks=bg_tasks, rt_tasks=rt_tasks, quantum=quantum, publish_shm=False)
            r_pre = self.k.run_sched_scenario([p0_blob], p3_blobs, mode="preemptive", bg_tasks=bg_tasks, rt_tasks=rt_tasks, quantum=quantum, publish_shm=True)

            spd = (r_fifo["p0"]["turnaround_us"] / r_pre["p0"]["turnaround_us"]) if r_pre["p0"]["turnaround_us"] > 0 else 1.0
            exact = (r_fifo["p0"]["sum"] == r_pre["p0"]["sum"] and r_fifo["p3"]["sum"] == r_pre["p3"]["sum"])
            lines = [
                f"GNO-SCHED Bench (P3={bg_tasks} vs P0={rt_tasks} @25%, Q={quantum}, {avail}T):",
                f"  FIFO (HoL blocked): P0={r_fifo['p0']['turnaround_us']:7.2f}us | makespan={r_fifo['makespan_us']:7.2f}us",
                f"  GNO-SCHED Preempt : P0={r_pre['p0']['turnaround_us']:7.2f}us | makespan={r_pre['makespan_us']:7.2f}us | {spd:5.1f}x P0 speedup",
                f"  Bit-exact={exact} | preempts={r_pre['p3_preemptions']} | P0 sum=0x{r_pre['p0']['sum']:08x} P3 sum=0x{r_pre['p3']['sum']:08x}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    fg = 11 if i == 0 else (10 if i == 2 else 7)
                    self._println(ln, fg=fg)
            pid = self.next_pid
            self.next_pid += 1
            self.proc_history.append((pid, f"SCHED-{avail}T", "P0+P3-preempt", bg_tasks + rt_tasks, r_pre["p3"]["sum"], r_pre["makespan_us"]))
            if not suppress_tty:
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
