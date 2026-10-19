"""
Headless Execution for FixO Native Work Mode.

Replaces AppleScript Terminal.app automation with native background streams,
ensuring zero GUI window focus stealing and clean process management.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from typing import AsyncIterator, Optional, Tuple

log = logging.getLogger("fixo.terminal")


class HeadlessTerminalSession:
    """Manages an isolated headless process without GUI window focus stealing."""

    def __init__(self, session_id: str, working_dir: Optional[str] = None):
        self.session_id = session_id
        self.working_dir = working_dir or os.getcwd()
        self.process: Optional[asyncio.subprocess.Process] = None
        self._closed = False

    async def execute(self, command: str) -> AsyncIterator[str]:
        """Execute a shell command and stream lines of output asynchronously."""
        self.process = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=self.working_dir,
            preexec_fn=os.setsid,
        )

        if self.process.stdout:
            while True:
                line = await self.process.stdout.readline()
                if not line:
                    break
                yield line.decode("utf-8", errors="replace")

        await self.process.wait()

    async def execute_collect(self, command: str, timeout: float = 60.0) -> Tuple[int, str]:
        """Execute command and collect full output as a single string."""
        output_lines = []
        try:
            async with asyncio.timeout(timeout):
                async for line in self.execute(command):
                    output_lines.append(line)
            ret_code = self.process.returncode if self.process and self.process.returncode is not None else 0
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
