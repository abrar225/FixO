"""
Headless Pseudo-Terminal (PTY) Execution for FixO Native Work Mode.

Replaces AppleScript Terminal.app automation with native background PTY streams,
ensuring zero GUI window focus stealing and clean process management.
"""

from __future__ import annotations

import asyncio
import logging
import os
import pty
import signal
from typing import AsyncIterator, Optional, Tuple

log = logging.getLogger("fixo.terminal")


class HeadlessTerminalSession:
    """Manages an isolated headless PTY process without GUI window focus stealing."""

    def __init__(self, session_id: str, working_dir: Optional[str] = None):
        self.session_id = session_id
        self.working_dir = working_dir or os.getcwd()
        self.process: Optional[asyncio.subprocess.Process] = None
        self.master_fd: Optional[int] = None
        self._closed = False

    async def execute(self, command: str) -> AsyncIterator[str]:
        """Execute a shell command in a pseudo-terminal and stream lines of output asynchronously."""
        master, slave = pty.openpty()
        self.master_fd = master
        self._closed = False

        try:
            self.process = await asyncio.create_subprocess_shell(
                command,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                cwd=self.working_dir,
                preexec_fn=os.setsid,
            )
        finally:
            # Close the slave in the parent process immediately; child keeps it
            os.close(slave)

        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        pipe_file = os.fdopen(master, "rb")
        await asyncio.get_running_loop().connect_read_pipe(lambda: protocol, pipe_file)

        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                yield line.decode("utf-8", errors="replace")
        finally:
            if self.process:
                await self.process.wait()
            if not self._closed:
                try:
                    pipe_file.close()
                except Exception:
                    pass
                self._closed = True

    async def execute_collect(self, command: str, timeout: float = 60.0) -> Tuple[int, str]:
        """Execute command and collect full output as a single string."""
        output_lines = []
        try:
            async with asyncio.timeout(timeout):
                async for line in self.execute(command):
                    output_lines.append(line)
            ret_code = self.process.returncode if self.process else 0
            return ret_code, "".join(output_lines)
        except asyncio.TimeoutError:
            self.terminate()
            return -1, "".join(output_lines) + "\n[Command timed out]"

    def terminate(self) -> None:
        """Terminate the process group cleanly."""
        if self.process and self.process.pid:
            try:
                pgid = os.getpgid(self.process.pid)
                os.killpg(pgid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
