"""
Safe AppleScript Execution for macOS System Automations.

Prevents modal TCC permission deadlocks using non-blocking timeouts and
process isolation.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Tuple

log = logging.getLogger("fixo.applescript")


async def safe_osascript(script: str, timeout: float = 2.0) -> Tuple[bool, str]:
    """Execute an AppleScript snippet with hard timeout enforcement.

    Returns:
        (success, output_or_error_message)
    """
    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            "/usr/bin/osascript",
            "-e",
            script,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        if proc.returncode == 0:
            return True, stdout.decode("utf-8", errors="replace").strip()
        return False, stderr.decode("utf-8", errors="replace").strip()
    except asyncio.TimeoutError:
        if proc:
            try:
                proc.kill()
            except Exception:
                pass
        log.warning(f"AppleScript timed out after {timeout}s: {script[:60]}...")
        return False, "OSASCRIPT_PERMISSION_OR_PROCESS_TIMEOUT"
    except Exception as e:
        log.error(f"Error executing osascript: {e}")
        return False, str(e)


async def probe_app_permission(app_name: str) -> bool:
    """Non-blocking 500ms probe to check if an application automation permission is granted."""
    probe_script = f'tell application "{app_name}" to return name'
    success, _ = await safe_osascript(probe_script, timeout=0.5)
    return success
