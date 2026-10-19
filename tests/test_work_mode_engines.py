from types import SimpleNamespace

import pytest

from work_mode import (
    AntigravityEngine,
    GrokBuildEngine,
    OllamaEngine,
    OpenCodeEngine,
    WorkSession,
    detect_test_command,
    select_default_engine,
)


class FakeProcess:
    def __init__(self, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0):
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode

    async def communicate(self, input=None):
        del input
        return self._stdout, self._stderr


@pytest.mark.anyio
async def test_opencode_engine_uses_continue_and_session(monkeypatch):
    commands = []

    async def fake_create_subprocess_exec(*cmd, **kwargs):
        del kwargs
        commands.append(cmd)
        payload = b'{"sessionID":"sess-123","message":"First response"}\n'
        return FakeProcess(stdout=payload)

    monkeypatch.setattr("work_mode.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("work_mode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    engine = OpenCodeEngine("/tmp/project")
    first = await engine.send("hello")
    second = await engine.send("follow up")

    assert first == "First response"
    assert second == "First response"
    assert "--session" in commands[1]
    assert "sess-123" in commands[1]


@pytest.mark.anyio
async def test_ollama_engine_replays_recent_history(monkeypatch):
    commands = []

    async def fake_create_subprocess_exec(*cmd, **kwargs):
        commands.append(cmd)
        return FakeProcess(stdout=b"Done.")

    monkeypatch.setattr("work_mode.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("work_mode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    engine = OllamaEngine("/tmp/project", "project")
    await engine.send("first task")
    await engine.send("second task")

    compiled_prompt = commands[-1][-1]
    assert "USER REQUEST:\nsecond task" in compiled_prompt
    assert "USER: first task" in compiled_prompt
    assert "ASSISTANT: Done." in compiled_prompt


def test_antigravity_and_grok_commands_name_their_binaries():
    agy = AntigravityEngine("/tmp/pebble").command("/tmp/pebble", "add dark mode")
    grok = GrokBuildEngine("/tmp/pebble").command("/tmp/pebble", "add dark mode")
    assert "agy " in agy
    assert "--project" in agy
    assert "grok build" in grok


def test_default_engine_prefers_opencode_then_antigravity(monkeypatch):
    monkeypatch.setattr(
        "work_mode.available_coding_engines",
        lambda: {"opencode": False, "antigravity": True, "grok": True, "ollama": True},
    )
    assert select_default_engine() == "antigravity"


def test_detect_test_command_reads_the_project(tmp_path):
    assert detect_test_command(str(tmp_path)) is None
    (tmp_path / "tests").mkdir()
    assert detect_test_command(str(tmp_path)) == "pytest"


@pytest.mark.anyio
async def test_show_errors_and_run_tests_use_the_open_project(monkeypatch, tmp_path):
    import work_mode
    import fixo_actions

    monkeypatch.setattr(work_mode, "SESSION_FILE", tmp_path / "session.json")
    work_mode.reset_voice_session()
    try:
        project = tmp_path / "pebble"
        project.mkdir()
        (project / "pytest.ini").write_text("[pytest]\n")
        session = work_mode.get_voice_session()
        await session.start(str(project), "pebble", engine_name="opencode")
        session.note_output("ok\nERROR import failed in app/main.py\nWARNING type mismatch\n")

        errors = await fixo_actions.run({"action": "show_errors", "target": ""})
        assert "import failed in app/main.py" in errors.text
        assert "type mismatch" in errors.text

        called: dict = {}

        async def fake_checks(path):
            called["path"] = path
            return "The tests passed, sir."

        monkeypatch.setattr(work_mode, "run_project_checks", fake_checks)
        ran = await fixo_actions.run({"action": "run_tests", "target": ""})
        assert called["path"] == str(project)
        assert ran.text == "The tests passed, sir."
    finally:
        work_mode.reset_voice_session()


@pytest.mark.anyio
async def test_work_session_selects_requested_engine(monkeypatch):
    monkeypatch.setattr("work_mode.available_coding_engines", lambda: {"opencode": True, "ollama": True})
    session = WorkSession()
    await session.start("/tmp/project", "project", engine_name="ollama")
    assert session.engine_name == "ollama"


@pytest.mark.anyio
async def test_wrap_command_with_lifecycle(tmp_path, monkeypatch):
    import json
    from work_mode import wrap_command_with_lifecycle, SESSIONS_DIR

    test_sess_id = "test_sess_123"
    wrapped = wrap_command_with_lifecycle("echo 'doing work'", test_sess_id, str(tmp_path), dispatch_id=999)
    assert test_sess_id in wrapped
    assert ".pid" in wrapped
    assert ".heartbeat" in wrapped
    assert ".exit" in wrapped

    meta_file = SESSIONS_DIR / f"{test_sess_id}.meta.json"
    assert meta_file.exists()
    meta = json.loads(meta_file.read_text())
    assert meta["session_id"] == test_sess_id
    assert meta["dispatch_id"] == 999
    assert meta["status"] == "running"

    # Cleanup
    for f in SESSIONS_DIR.glob(f"{test_sess_id}*"):
        f.unlink(missing_ok=True)


@pytest.mark.anyio
async def test_session_watcher_detects_killed_process(tmp_path, monkeypatch):
    import json
    import time
    from work_mode import SessionWatcher, SESSIONS_DIR, create_session_tracker
    from dispatch_registry import DispatchRegistry

    registry = DispatchRegistry()
    disp_id = registry.register("KillTestProject", str(tmp_path), "build something")

    sess_id = f"test_kill_{int(time.time() * 1000)}"
    create_session_tracker(sess_id, "KillTestProject", str(tmp_path), dispatch_id=disp_id)

    # Write a dummy PID that does NOT exist (e.g. 9999999)
    pid_file = SESSIONS_DIR / f"{sess_id}.pid"
    pid_file.write_text("9999999")

    # Verify initial registry state
    disp = registry.get(disp_id)
    assert disp["status"] == "pending"

    # Run watcher check
    watcher = SessionWatcher(check_interval=0.1)
    events = []
    watcher.add_listener(lambda s: events.append(s))

    updated = watcher.check_all_sessions()
    matching = [u for u in updated if u["session_id"] == sess_id]
    assert len(matching) == 1
    assert matching[0]["status"] == "killed"

    # Verify registry updated
    disp_after = registry.get(disp_id)
    assert disp_after["status"] == "killed"

    # Verify listener was called for this session, not whichever other file is on disk.
    ours = [event for event in events if event["session_id"] == sess_id]
    assert ours and ours[0]["status"] == "killed"

    # Cleanup
    for f in SESSIONS_DIR.glob(f"{sess_id}*"):
        f.unlink(missing_ok=True)


@pytest.mark.anyio
async def test_session_watcher_detects_completed_process(tmp_path):
    import json
    import time
    from work_mode import SessionWatcher, SESSIONS_DIR, create_session_tracker
    from dispatch_registry import DispatchRegistry

    registry = DispatchRegistry()
    disp_id = registry.register("CompleteTestProject", str(tmp_path), "build something")

    sess_id = f"test_comp_{int(time.time() * 1000)}"
    create_session_tracker(sess_id, "CompleteTestProject", str(tmp_path), dispatch_id=disp_id)

    # Write dead PID and exit code 0
    (SESSIONS_DIR / f"{sess_id}.pid").write_text("9999998")
    (SESSIONS_DIR / f"{sess_id}.exit").write_text("0")

    watcher = SessionWatcher(check_interval=0.1)
    updated = watcher.check_all_sessions()
    matching = [u for u in updated if u["session_id"] == sess_id]
    assert len(matching) == 1
    assert matching[0]["status"] == "completed"

    assert registry.get(disp_id)["status"] == "completed"

    # Cleanup
    for f in SESSIONS_DIR.glob(f"{sess_id}*"):
        f.unlink(missing_ok=True)

