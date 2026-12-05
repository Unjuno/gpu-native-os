"""GPU-Native OS v3.5 Shell (`GNO-Shell v3.5`):
  - Persistent Disk Images (`save_img <path>`, `load_img <path>`)
  - In-OS Line Editor (`edit <file> <line_1based> <new_text...>`, `head <file> [n]`)
"""
from pathlib import Path

from experiments.v34.shell import GnoShellV34
from experiments.v35.fsimg import load_sparse_image, save_sparse_image


class GnoShellV35(GnoShellV34):
    """v3.5 Shell adding persistent disk-image cold-boot & in-OS source editing."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True,
                 boot_image_bytes: bytes = None):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec)
        boot_msg = 'Fresh boot: default /home/*.gnoc + GNO-FSIMG persistence ready.'
        if boot_image_bytes is not None:
            info = load_sparse_image(self.k, boot_image_bytes)
            boot_msg = (f'COLD-BOOT RESTORED from GNOI image ({info["bytes"]}B, '
                        f'{info["inodes"]} inodes, {info["blocks"]} blocks, sha={self.k.vfs_sha256()[:12]})')
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write('  GPU-Native OS v3.5.0-img | Persistent Disk Images (GNO-FSIMG) + In-OS Editor\n', fg=14, bg=0)
            self.k.tty_write('================================================================================\n', fg=4, bg=0)
            self.k.tty_write(boot_msg + '\n', fg=10, bg=0)
            self.k.tty_write('Commands: edit <file> <line> <txt> | head <f> | save_img <p> | load_img <p>\n\n', fg=7, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith('#'):
            return ''
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ('edit', 'head', 'save_img', 'load_img'):
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write('gno@gpu', fg=10, bg=0)
                self.k.tty_write(':', fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write('$ ', fg=11, bg=0)
                self.k.tty_write(cmdline + '\n', fg=15, bg=0)

            out_lines = []
            if cmd == 'head':
                if not args:
                    ln = 'usage: head <path> [n]'
                    if not suppress_tty: self._println(ln, fg=3)
                    out_lines.append(ln)
                else:
                    n = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 5
                    data = self.k.read_file(args[0])
                    if data is None:
                        ln = f'head: {args[0]}: not found'
                        if not suppress_tty: self._println(ln, fg=9)
                        out_lines.append(ln)
                    else:
                        for idx, line in enumerate(data.decode('ascii', errors='replace').splitlines()[:n], 1):
                            ln = f'  {idx:2d}: {line}'
                            if not suppress_tty: self._println(ln, fg=7)
                            out_lines.append(ln)

            elif cmd == 'edit':
                if len(args) < 3 or not args[1].isdigit():
                    ln = 'usage: edit <path> <line_1based> <new_text...>'
                    if not suppress_tty: self._println(ln, fg=3)
                else:
                    path = args[0]
                    lno = int(args[1])
                    new_text = ' '.join(args[2:])
                    data = self.k.read_file(path)
                    if data is None:
                        ln = f'edit: {path}: not found'
                        if not suppress_tty: self._println(ln, fg=9)
                    else:
                        lines = data.decode('ascii', errors='replace').splitlines()
                        while len(lines) < lno:
                            lines.append('')
                        lines[lno - 1] = new_text
                        payload = ('\n'.join(lines) + '\n').encode('ascii', errors='replace')
                        rc = self.k.write_file(path, payload, append=False)
                        ln = f'edited {path}:{lno} ({rc}B total)'
                        if not suppress_tty: self._println(ln, fg=10)
                out_lines.append(ln)

            elif cmd == 'save_img':
                if not args:
                    ln = 'usage: save_img <host_image.gnoi>'
                    if not suppress_tty: self._println(ln, fg=3)
                else:
                    blob = save_sparse_image(self.k)
                    Path(args[0]).write_bytes(blob)
                    ln = f'saved GNOI disk image -> {args[0]} ({len(blob)}B, sha={self.k.vfs_sha256()[:12]})'
                    if not suppress_tty: self._println(ln, fg=10)
                out_lines.append(ln)

            elif cmd == 'load_img':
                if not args:
                    ln = 'usage: load_img <host_image.gnoi>'
                    if not suppress_tty: self._println(ln, fg=3)
                else:
                    blob = Path(args[0]).read_bytes()
                    info = load_sparse_image(self.k, blob)
                    ln = (f'loaded GNOI image {args[0]} ({info["bytes"]}B, {info["inodes"]} inodes, '
                          f'sha={self.k.vfs_sha256()[:12]})')
                    if not suppress_tty: self._println(ln, fg=14)
                out_lines.append(ln)

            if not suppress_tty:
                self.k.gfx_rasterize(dirty_only=True)
            return '\n'.join(out_lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
