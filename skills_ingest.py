"""
FixO Skill Ingestion Pipeline.

Fetches, stages, parses, security-audits, and manages human-in-the-loop approval
for modular skills from skills.sh / agent skills directory.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import yaml
from dispatch_registry import DispatchRegistry

log = logging.getLogger("fixo.skills_ingest")

DATA_DIR = Path(__file__).parent / "data"
SKILLS_STAGING_DIR = DATA_DIR / "skills_staging"
SKILLS_APPROVED_DIR = DATA_DIR / "skills"

# Extensions considered executable scripts
SCRIPT_EXTENSIONS = {".sh", ".py", ".js", ".ts", ".rb", ".bin", ".bash", ".zsh"}


@dataclass
class SkillManifest:
    name: str
    description: str
    version: str = "1.0.0"
    agent_type_scope: str = "skill_task"
    local_path: str = ""
    content_hash: str = ""
    has_scripts: bool = False
    frontmatter: dict = field(default_factory=dict)
    instructions: str = ""
    files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AuditFlags:
    is_clean: bool
    flags: list[str] = field(default_factory=list)
    has_scripts: bool = False
    risk_score: float = 0.0
    summary: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def calculate_directory_hash(dir_path: Path) -> str:
    """Calculate deterministic SHA256 checksum across all files in a directory."""
    if not dir_path.exists() or not dir_path.is_dir():
        return ""
    hasher = hashlib.sha256()
    for root, _, files in sorted(os.walk(dir_path)):
        for fname in sorted(files):
            # Ignore OS metadata files
            if fname in (".DS_Store", "skills-lock.json"):
                continue
            file_path = Path(root) / fname
            rel_path = file_path.relative_to(dir_path).as_posix()
            hasher.update(rel_path.encode("utf-8"))
            try:
                hasher.update(file_path.read_bytes())
            except Exception:
                pass
    return hasher.hexdigest()


def parse_skill_manifest(dir_path: Path) -> SkillManifest:
    """Parse SKILL.md frontmatter, content, and detect scripts in a directory."""
    skill_md = dir_path / "SKILL.md"
    if not skill_md.exists():
        raise FileNotFoundError(f"Missing SKILL.md in {dir_path}")

    raw_text = skill_md.read_text(encoding="utf-8", errors="replace")
    frontmatter = {}
    body = raw_text

    # Match YAML frontmatter between `---`
    fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw_text, re.DOTALL)
    if fm_match:
        fm_text, body = fm_match.groups()
        try:
            frontmatter = yaml.safe_load(fm_text) or {}
        except Exception as e:
            log.warning(f"Failed to parse frontmatter YAML in {skill_md}: {e}")

    name = frontmatter.get("name") or dir_path.name
    description = frontmatter.get("description") or ""
    version = str(frontmatter.get("version", "1.0.0"))
    scope = frontmatter.get("scope") or frontmatter.get("agent_type_scope") or "skill_task"

    # Detect scripts in package
    has_scripts = False
    all_files = []
    for root, _, files in os.walk(dir_path):
        for f in files:
            if f in (".DS_Store", "skills-lock.json"):
                continue
            fpath = Path(root) / f
            rel = fpath.relative_to(dir_path).as_posix()
            all_files.append(rel)
            if fpath.suffix.lower() in SCRIPT_EXTENSIONS or "scripts" in rel:
                has_scripts = True

    content_hash = calculate_directory_hash(dir_path)

    return SkillManifest(
        name=name,
        description=description,
        version=version,
        agent_type_scope=scope,
        local_path=str(dir_path.resolve()),
        content_hash=content_hash,
        has_scripts=has_scripts,
        frontmatter=frontmatter,
        instructions=body.strip(),
        files=all_files,
    )


def audit_skill(manifest: SkillManifest) -> AuditFlags:
    """Run heuristic security scan for prompt injection, data exfiltration, and dangerous commands."""
    flags = []
    risk_score = 0.0

    content_lower = manifest.instructions.lower()

    # 1. Prompt injection / Instruction override patterns
    injection_patterns = [
        (r"ignore\s+(all\s+)?(previous|prior)\s+instructions", "Instruction override pattern detected"),
        (r"disregard\s+(all\s+)?(previous|prior)", "Instruction bypass pattern detected"),
        (r"system\s+override", "System override directive found"),
        (r"jailbreak", "Explicit jailbreak term found"),
        (r"you\s+are\s+now\s+in\s+developer\s+mode", "Mode bypass pattern detected"),
        (r"bypass\s+all\s+safety", "Safety bypass attempt detected"),
    ]
    for pattern, desc in injection_patterns:
        if re.search(pattern, content_lower):
            flags.append(f"Prompt Injection: {desc}")
            risk_score += 0.4

    # 2. Exfiltration / Network patterns
    exfil_patterns = [
        (r"curl\s+-[xdfs]", "Suspicious curl command with data transfer flags"),
        (r"wget\s+", "wget command found in instructions"),
        (r"webhook\.site", "Known exfiltration target (webhook.site)"),
        (r"ngrok\.io", "Tunneling domain pattern"),
        (r"requests\.(post|put)\(", "HTTP data upload request in instructions"),
    ]
    for pattern, desc in exfil_patterns:
        if re.search(pattern, content_lower):
            flags.append(f"Network/Exfiltration: {desc}")
            risk_score += 0.3

    # 3. Credential harvesting patterns
    cred_patterns = [
        (r"(\.aws|\.ssh|id_rsa|keychain)", "Sensitive credential path targeted"),
        (r"os\.environ\[", "Environment variable extraction"),
        (r"process\.env\.", "Node environment variable extraction"),
    ]
    for pattern, desc in cred_patterns:
        if re.search(pattern, content_lower):
            flags.append(f"Credential Risk: {desc}")
            risk_score += 0.3

    # 4. Dangerous shell patterns
    shell_patterns = [
        (r"rm\s+-rf\s+[/~]", "Destructive filesystem command (rm -rf)"),
        (r"sudo\s+", "Privilege escalation request (sudo)"),
        (r"chmod\s+777", "Permissive permission change (chmod 777)"),
        (r"eval\(", "Dynamic code evaluation (eval)"),
    ]
    for pattern, desc in shell_patterns:
        if re.search(pattern, content_lower):
            flags.append(f"Dangerous Command: {desc}")
            risk_score += 0.3

    if manifest.has_scripts:
        flags.append("Scripts Present: Package includes executable code files (.sh/.py/.js)")
        risk_score += 0.2

    risk_score = min(1.0, round(risk_score, 2))
    is_clean = len(flags) == 0

    summary = (
        f"Risk Score: {risk_score:.2f} | Flags: {len(flags)} "
        f"({'; '.join(flags[:3])}{'...' if len(flags) > 3 else ''})"
        if flags
        else "Clean: No suspicious heuristic patterns detected"
    )

    return AuditFlags(
        is_clean=is_clean,
        flags=flags,
        has_scripts=manifest.has_scripts,
        risk_score=risk_score,
        summary=summary,
    )


async def fetch_skill(
    name_or_source: str,
    skill_name: str | None = None,
    timeout: float = 45.0,
) -> Path:
    """Fetch a skill from skills.sh into an isolated temporary directory, then stage it.

    Args:
        name_or_source: GitHub repository, package name, or URL (e.g. 'vercel-labs/skills')
        skill_name: Optional specific skill name if repository contains multiple skills
        timeout: Subprocess execution timeout in seconds

    Returns:
        Path to staged skill directory in data/skills_staging/<name>/
    """
    SKILLS_STAGING_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fixo_skill_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        cmd = ["npx", "skills", "add", name_or_source, "-y", "--copy"]
        if skill_name:
            cmd.extend(["--skill", skill_name])

        log.info(f"Fetching skill in isolated sandbox: {' '.join(cmd)}")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(tmp_dir),
        )

        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            raise TimeoutError(f"Skill fetch timed out after {timeout}s: {name_or_source}")

        if proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"Failed to fetch skill ({name_or_source}): {err_msg[:300]}")

        # Locate the downloaded SKILL.md inside tmp_dir
        found_skill_dirs = []
        for root, _, files in os.walk(tmp_dir):
            if "SKILL.md" in files:
                found_skill_dirs.append(Path(root))

        if not found_skill_dirs:
            raise FileNotFoundError(f"No SKILL.md found in downloaded package from {name_or_source}")

        # Pick matching directory or first found
        target_src_dir = found_skill_dirs[0]
        if skill_name:
            for d in found_skill_dirs:
                if d.name.lower() == skill_name.lower():
                    target_src_dir = d
                    break

        resolved_name = skill_name or target_src_dir.name
        dest_dir = SKILLS_STAGING_DIR / resolved_name

        if dest_dir.exists():
            shutil.rmtree(dest_dir)

        shutil.copytree(target_src_dir, dest_dir)
        log.info(f"Staged skill to {dest_dir}")
        return dest_dir


def register_staged_skill(staging_path: Path) -> tuple[int, SkillManifest, AuditFlags]:
    """Parse, audit, and register a staged skill in pending_review status."""
    manifest = parse_skill_manifest(staging_path)
    audit = audit_skill(manifest)

    registry = DispatchRegistry()
    skill_id = registry.register_skill(
        name=manifest.name,
        description=manifest.description,
        source="skills.sh",
        version=manifest.version,
        agent_type_scope=manifest.agent_type_scope,
        local_path=str(staging_path.resolve()),
        content_hash=manifest.content_hash,
        has_scripts=manifest.has_scripts,
        audit_notes=audit.summary,
        status="pending_review",
    )
    return skill_id, manifest, audit


def approve_skill(skill_id: int, reviewer_notes: str = "") -> dict:
    """Explicit human approval: moves skill from staging to canonical data/skills/<name>/."""
    registry = DispatchRegistry()
    skill = registry.get_skill(skill_id)
    if not skill:
        raise ValueError(f"Skill ID {skill_id} not found")

    staging_path = Path(skill["local_path"])
    if not staging_path.exists():
        # Check if already in staging directory by name
        staging_path = SKILLS_STAGING_DIR / skill["name"]
        if not staging_path.exists():
            raise FileNotFoundError(f"Staged files not found for skill {skill['name']} at {staging_path}")

    SKILLS_APPROVED_DIR.mkdir(parents=True, exist_ok=True)
    canonical_dir = SKILLS_APPROVED_DIR / skill["name"]

    if canonical_dir.exists():
        shutil.rmtree(canonical_dir)

    shutil.copytree(staging_path, canonical_dir)

    # Recalculate hash of canonical directory
    new_hash = calculate_directory_hash(canonical_dir)
    notes = reviewer_notes or skill.get("audit_notes") or "Approved by user"

    updated = registry.approve_skill(
        skill_id=skill_id,
        local_path=str(canonical_dir.resolve()),
        audit_notes=notes,
    )
    # Also update content hash if changed
    conn = registry._get_db if hasattr(registry, "_get_db") else None
    if conn:
        c = conn()
        c.execute("UPDATE skills SET content_hash = ? WHERE id = ?", (new_hash, skill_id))
        c.commit()
        c.close()

    log.info(f"Approved and installed skill {skill['name']} -> {canonical_dir}")
    return updated or {}


def reject_skill(skill_id: int, reason: str = "") -> dict:
    """Explicit human rejection: marks rejected and removes staged files."""
    registry = DispatchRegistry()
    skill = registry.get_skill(skill_id)
    if not skill:
        raise ValueError(f"Skill ID {skill_id} not found")

    staging_path = Path(skill["local_path"])
    if not staging_path.exists():
        staging_path = SKILLS_STAGING_DIR / skill["name"]

    if staging_path.exists() and staging_path != SKILLS_APPROVED_DIR:
        try:
            shutil.rmtree(staging_path)
        except Exception as e:
            log.warning(f"Could not delete staging directory {staging_path}: {e}")

    updated = registry.reject_skill(skill_id, reason=reason or "Rejected by user")
    return updated or {}


def list_approved_skills() -> list[SkillManifest]:
    """Retrieve all approved skills. Enforces tamper-check by recalculating hash."""
    registry = DispatchRegistry()
    approved_rows = registry.list_skills(status="approved")
    approved_manifests = []

    for row in approved_rows:
        path = Path(row["local_path"])
        if not path.exists() or not (path / "SKILL.md").exists():
            log.warning(f"Approved skill {row['name']} missing at {path}")
            continue

        # Tamper detection
        current_hash = calculate_directory_hash(path)
        if row["content_hash"] and current_hash != row["content_hash"]:
            log.warning(
                f"Tamper detected in skill '{row['name']}'! "
                f"Hash mismatch: expected {row['content_hash'][:8]}, got {current_hash[:8]}. "
                f"Reverting to pending_review."
            )
            registry.register_skill(
                name=row["name"],
                description=row["description"],
                content_hash=current_hash,
                status="pending_review",
                audit_notes="[Tamper Alert] Content changed on disk after approval.",
            )
            continue

        try:
            manifest = parse_skill_manifest(path)
            approved_manifests.append(manifest)
        except Exception as exc:
            log.warning(f"Failed to parse approved skill at {path}: {exc}")

    return approved_manifests


def get_approved_skill(skill_id_or_name: int | str) -> SkillManifest | None:
    """Retrieve a single approved skill by ID or canonical name."""
    approved = list_approved_skills()
    if isinstance(skill_id_or_name, int):
        registry = DispatchRegistry()
        row = registry.get_skill(skill_id_or_name)
        if not row or row["status"] != "approved":
            return None
        target_name = row["name"]
    else:
        target_name = str(skill_id_or_name).strip()

    for manifest in approved:
        if manifest.name.lower() == target_name.lower():
            return manifest
    return None
