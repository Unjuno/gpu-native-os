"""GPU-Native OS v3.9 Shell (`GNO-Shell v3.9`) with `ifconfig`, `netstat`, `ping`, and `net_bench`."""
import os

from experiments.v38.shell import GnoShellV38


DEFAULT_V39_SCRIPT = """# GPU-Native OS v3.9: Zero-Copy Flat-SoA Networking Dataplane (GNO-NET)
ifconfig
ping 10.0.0.1 3
net_bench 1048576
netstat
"""


class GnoShellV39(GnoShellV38):
    """v3.9 Shell adding `ifconfig`, `netstat`, `ping`, and `net_bench`."""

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
        self.k.write_file("/home/net_demo.sh", DEFAULT_V39_SCRIPT.encode("ascii"))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v3.9.0-net   | Zero-Copy Flat-SoA GPUDirect Dataplane (GNO-NET)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: ifconfig | netstat | ping <ip> | net_bench [N] | mm_bench | sched_bench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("ifconfig", "netstat", "ping", "net_bench"):
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write("gno@gpu", fg=10, bg=0)
                self.k.tty_write(":", fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write("$ ", fg=11, bg=0)
                self.k.tty_write(cmdline + "\n", fg=15, bg=0)

            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd in ("ifconfig", "netstat"):
                lines = [
                    "gno0: flags=UP,GPUDIRECT_RDMA,ZERO_COPY_SOA mtu 1500 inet 10.0.0.1/8",
                    f"  RX packets={self.k._net_rx_total} dropped={self.k._net_drop_total} workers={avail} sk_buff=0B",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty:
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            if cmd == "ping":
                ip = args[0] if len(args) >= 1 else "10.0.0.1"
                cnt = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 3
                rtts = self.k.ping_loopback(ip, count=cnt)
                avg_us = sum(rtts) / max(len(rtts), 1)
                ln = f"PING {ip} (gno0 zero-copy ring): {cnt} pkts, avg_rtt={avg_us:.3f}us (min={min(rtts):.3f}us)"
                if not suppress_tty:
                    self._println(ln, fg=10)
                    self.k.gfx_rasterize(dirty_only=True)
                return ln

            n_pkts = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 1_048_576
            self.k.run_net_bench("aos_scalar_branch", n_packets=n_pkts)
            r_aos = self.k.run_net_bench("aos_scalar_branch", n_packets=n_pkts)
            self.k.run_net_bench("soa_predicated_1t", n_packets=n_pkts)
            r_s1 = self.k.run_net_bench("soa_predicated_1t", n_packets=n_pkts)
            self.k.run_net_bench("soa_predicated_mp", n_packets=n_pkts)
            r_mp = self.k.run_net_bench("soa_predicated_mp", n_packets=n_pkts)

            spd = (r_aos["elapsed_us"] / r_mp["elapsed_us"]) if r_mp["elapsed_us"] > 0 else 1.0
            exact = (
                r_aos["allow_cnt"] == r_s1["allow_cnt"] == r_mp["allow_cnt"]
                and r_aos["drop_cnt"] == r_s1["drop_cnt"] == r_mp["drop_cnt"]
                and r_aos["flow_xor"] == r_s1["flow_xor"] == r_mp["flow_xor"]
            )
            lines = [
                f"GNO-NET Bench ({n_pkts} pkts, 4-rule ACL + DDoS + RSS hash, {avail}T):",
                f"  aos_scalar_branch : {r_aos['elapsed_us']:7.2f}us | {r_aos['mpps']:7.1f} Mpps",
                f"  soa_predicated_1t : {r_s1['elapsed_us']:7.2f}us | {r_s1['mpps']:7.1f} Mpps",
                f"  soa_predicated_mp : {r_mp['elapsed_us']:7.2f}us | {r_mp['mpps']:7.1f} Mpps | {spd:5.2f}x vs AoS",
                f"  Bit-exact={exact} | ALLOW={r_mp['allow_cnt']} DROP={r_mp['drop_cnt']} REDIR={r_mp['redir_cnt']} xor=0x{r_mp['flow_xor']:08x}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    fg = 11 if i == 0 else (10 if i == 3 else 7)
                    self._println(ln, fg=fg)
            pid = self.next_pid
            self.next_pid += 1
            self.proc_history.append((pid, f"NET-{avail}T", "gno0-soa-acl", n_pkts, r_mp["flow_xor"], r_mp["elapsed_us"]))
            if not suppress_tty:
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
