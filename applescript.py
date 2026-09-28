"""
JARVIS Resilient AppleScript Subsystem.

Provides non-blocking, hard-timeout wrapped AppleScript execution with:
- Per-bridge Circuit Breaker (3 consecutive timeouts -> NEEDS_PERMISSION)
- Preflight permission checking on startup
- Automatic process termination on timeout (no orphaned osascript processes)
- Structured error reporting and activity integration
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, Optional, Tuple

log = logging.getLogger("fixo.applescript")

# Default timeout in seconds for AppleScript calls
DEFAULT_TIMEOUT = 8.0
FAILURE_THRESHOLD = 3


class CircuitBreaker:
    """Tracks AppleScript bridge health and trips when permissions/hangs occur."""

    def __init__(self, failure_threshold: int = FAILURE_THRESHOLD):
        self.threshold = failure_threshold
        self._states: Dict[str, Dict[str, Any]] = {}

    def _get_entry(self, bridge: str) -> Dict[str, Any]:
        if bridge not in self._states:
            self._states[bridge] = {
                "status": "OK",  # "OK", "NEEDS_PERMISSION", "DISABLED"
                "consecutive_timeouts": 0,
                "consecutive_failures": 0,
                "last_error": None,
                "last_attempt": 0.0,
                "last_success": 0.0,
            }
        return self._states[bridge]

    def is_available(self, bridge: str) -> bool:
        entry = self._get_entry(bridge)
        # If open due to permissions, allow re-check every 60s
        if entry["status"] == "NEEDS_PERMISSION":
            if time.time() - entry["last_attempt"] > 60:
                log.info(f"Circuit breaker cool-down expired for '{bridge}'. Retrying...")
                return True
            return False
        return True

    def record_success(self, bridge: str):
        entry = self._get_entry(bridge)
        entry["status"] = "OK"
        entry["consecutive_timeouts"] = 0
        entry["consecutive_failures"] = 0
        entry["last_error"] = None
        entry["last_attempt"] = time.time()
        entry["last_success"] = time.time()

    def record_timeout(self, bridge: str, details: str = ""):
        entry = self._get_entry(bridge)
        entry["consecutive_timeouts"] += 1
        entry["last_error"] = details or f"Timeout after {DEFAULT_TIMEOUT}s"
        entry["last_attempt"] = time.time()

        if entry["consecutive_timeouts"] >= self.threshold:
            entry["status"] = "NEEDS_PERMISSION"
            log.error(
                f"🚨 Circuit breaker TRIPPED for bridge '{bridge}': "
                f"{entry['consecutive_timeouts']} consecutive timeouts. "
                f"Likely awaiting macOS Automation/Privacy permission."
            )

    def record_failure(self, bridge: str, error: str = ""):
        entry = self._get_entry(bridge)
        entry["consecutive_failures"] += 1
        entry["last_error"] = error
        entry["last_attempt"] = time.time()

    def get_status(self, bridge: str) -> Dict[str, Any]:
        return dict(self._get_entry(bridge))

    def get_all_statuses(self) -> Dict[str, Dict[str, Any]]:
        return {b: dict(st) for b, st in self._states.items()}

    def reset(self, bridge: str):
        if bridge in self._states:
            self._states[bridge]["status"] = "OK"
            self._states[bridge]["consecutive_timeouts"] = 0
            self._states[bridge]["consecutive_failures"] = 0
            self._states[bridge]["last_error"] = None


# Global singleton circuit breaker
circuit_breaker = CircuitBreaker()


async def app_is_running(app_name: str, timeout: float = 2.5) -> bool:
    """
    Is this app already open — without opening it to find out.

    This has to ask System Events. `tell application "Mail" to ...` launches
    Mail if it is closed, so a routine "what's in my inbox" would pop open Mail,
    Notes and Calendar and leave them sitting there. Anything that reads from
    another app should check here first and answer honestly when the app is shut
    rather than summoning it.
    """
    script = (
        'tell application "System Events" to return exists '
        f'(first process whose name is "{app_name}")'
    )
    ok, stdout, _ = await run_applescript(script, timeout=timeout,
                                          bridge_name="system", quiet=True)
    return ok and stdout.strip().lower() == "true"


async def run_applescript(
    script: str,
    timeout: float = DEFAULT_TIMEOUT,
    bridge_name: str = "system",
    quiet: bool = False,
) -> Tuple[bool, str, str]:
    """Run an AppleScript asynchronously with hard timeout and circuit breaker protection.

    Returns (success: bool, stdout: str, stderr: str).
    """
    if not circuit_breaker.is_available(bridge_name):
        err_msg = (
            f"Circuit breaker is OPEN for '{bridge_name}' (requires macOS permission). "
            f"Please check System Settings -> Privacy & Security -> Automation."
        )
        if not quiet:
            log.warning(err_msg)
        return False, "", err_msg

    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            "osascript",
            "-e",
            script,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )

        stdout_str = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr_str = stderr_bytes.decode("utf-8", errors="replace").strip()

        if proc.returncode == 0:
            circuit_breaker.record_success(bridge_name)
            return True, stdout_str, stderr_str
        else:
            circuit_breaker.record_failure(bridge_name, stderr_str)
            if not quiet:
                log.warning(f"AppleScript [{bridge_name}] failed: {stderr_str[:200]}")
            return False, stdout_str, stderr_str

    except asyncio.TimeoutError:
        if proc:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass

        circuit_breaker.record_timeout(bridge_name, f"Timed out after {timeout}s")
        err = f"AppleScript [{bridge_name}] timed out after {timeout}s"
        if not quiet:
            log.warning(err)
        return False, "", err

    except Exception as exc:
        if proc:
            try:
                proc.kill()
            except Exception:
                pass
        circuit_breaker.record_failure(bridge_name, str(exc))
        if not quiet:
            log.warning(f"AppleScript [{bridge_name}] error: {exc}")
        return False, "", str(exc)


# Each probe asks the app something, and `tell application "X"` launches X. So a
# probe is only run when that app is already open: checking whether FixO may read
# your mail by opening your mail client is not a check worth making, and this one
# ran at every startup. A closed app reports "not_running", which is the truth.
PERMISSION_PROBES = {
    "system": {
        "name": "System Events",
        "script": 'tell application "System Events" to return name of current user',
        "guidance": "Grant Accessibility and Automation in System Settings -> Privacy & Security.",
    },
    "calendar": {
        "name": "Calendar",
        "probe_app": "Calendar",
        "script": 'tell application "Calendar" to return name of first calendar',
        "guidance": "Grant Calendar access in System Settings -> Privacy & Security -> Calendars.",
    },
    "mail": {
        "name": "Mail",
        "probe_app": "Mail",
        "script": 'tell application "Mail" to return count of accounts',
        "guidance": "Grant Automation access for Mail in System Settings -> Privacy & Security -> Automation.",
    },
    "notes": {
        "name": "Notes",
        "probe_app": "Notes",
        "script": 'tell application "Notes" to return count of folders',
        "guidance": "Grant Automation access for Notes in System Settings -> Privacy & Security -> Automation.",
    },
}


async def check_permissions_preflight(timeout: float = 3.0) -> Dict[str, Dict[str, Any]]:
    """Run non-blocking pre-flight permission checks for macOS integrations."""
    results = {}
    for key, probe in PERMISSION_PROBES.items():
        app = probe.get("probe_app")
        if app and not await app_is_running(app):
            results[key] = {
                "name": probe["name"],
                "status": "not_running",
                "details": f"{app} is closed — not launching it to test permission.",
                "guidance": probe["guidance"],
            }
            continue
        ok, out, err = await run_applescript(
            probe["script"],
            timeout=timeout,
            bridge_name=key,
            quiet=True,
        )
        if ok:
            results[key] = {
                "name": probe["name"],
                "status": "granted",
                "details": "Access verified",
            }
        else:
            is_timeout = "timed out" in err.lower()
            results[key] = {
                "name": probe["name"],
                "status": "pending_permission" if is_timeout else "denied",
                "details": err[:120],
                "guidance": probe["guidance"],
            }
    return results
