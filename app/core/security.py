"""
Command Execution Firewall for FixO Native.

Evaluates terminal commands before execution, strictly blocking destructive
or mutating operations without explicit verbal confirmation.
"""

from __future__ import annotations

import re
import shlex
from typing import Tuple

SAFE_COMMANDS = {
    "ls", "pwd", "git status", "git diff", "git log", "git branch",
    "echo", "cat", "cargo check", "cargo test", "npm test", "pytest",
    "python --version", "python3 --version", "node --version", "sw_vers",
    "uname -a", "date", "whoami", "which", "head", "tail"
}

DESTRUCTIVE_PATTERNS = [
    r"\brm\b",
    r"\bmv\b",
    r"\bchmod\b",
    r"\bchown\b",
    r"\bsudo\b",
    r"\bdd\b",
    r"\bmkfs\b",
    r"\bcurl.*\|\s*(ba)?sh\b",
    r"\bwget.*\|\s*(ba)?sh\b",
    r">\s*/dev/",
    r"\bkillall\b",
    r"\bkill\s+-9\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;",  # fork bomb
]


class CommandFirewall:
    """Security firewall inspecting commands intended for terminal execution."""

    @staticmethod
    def evaluate_command(command: str) -> Tuple[bool, str]:
        """Evaluate command safety.

        Returns:
            (is_safe, reason_or_status)
            is_safe: True if auto-allowed, False if requires confirmation.
        """
        if not command or not command.strip():
            return True, "EMPTY_COMMAND"

        normalized = command.strip()

        # Check exact matches in safe whitelist
        if normalized in SAFE_COMMANDS:
            return True, "AUTO_ALLOWED"

        # Check safe command prefixes (e.g., 'ls -la', 'git status -s')
        try:
            parts = shlex.split(normalized)
            if parts:
                base_cmd = parts[0]
                # Safe read-only prefixes
                if base_cmd in ("ls", "pwd", "echo", "cat", "head", "tail", "which"):
                    # Ensure no redirects or destructive piping in the full command
                    if not any(re.search(pat, normalized) for pat in DESTRUCTIVE_PATTERNS) and ">" not in normalized:
                        return True, "AUTO_ALLOWED"
        except Exception:
            pass

        # Check for explicitly destructive patterns
        for pattern in DESTRUCTIVE_PATTERNS:
            if re.search(pattern, normalized, re.IGNORECASE):
                return False, f"REQUIRES_VERBAL_CONFIRMATION: {normalized}"

        # If compound command (contains ;, &&, ||), inspect each subcomponent
        if any(sep in normalized for sep in (";", "&&", "||", "|")):
            for pattern in DESTRUCTIVE_PATTERNS:
                if re.search(pattern, normalized, re.IGNORECASE):
                    return False, f"REQUIRES_VERBAL_CONFIRMATION: {normalized}"

        # Default to protected for any unrecognized mutating commands
        return False, f"REQUIRES_CONFIRMATION: {normalized}"

    @classmethod
    def is_allowed(cls, command: str) -> bool:
        allowed, _ = cls.evaluate_command(command)
        return allowed
