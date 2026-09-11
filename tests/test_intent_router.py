"""Phase 3 tests — intent router, salience, ambient queue, DB unification.

Deterministic tests always run; the full 60-case menu accuracy gate against
the real local model is opt-in: FIXO_RUN_INTENT=1.
"""

import asyncio
import os
import time

import pytest

import intent_router as ir
import ambient
import stt


MENU = None


def _menu():
    global MENU
    if MENU is None:
        from pathlib import Path
        p = Path(__file__).parent / "data" / "intent_menu.txt"
        MENU = []
        for ln in p.read_text().splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                utt, exp = [x.strip() for x in ln.split("|")]
                MENU.append((utt, exp))
    return MENU


# ---------------------------------------------------------------------------
# Tier 0 coverage (deterministic, fast)

def test_menu_tier0_coverage():
    import server
    misses = []
    for utt, exp in _menu():
        if not exp.startswith("regex:"):
            continue
        hit = server.detect_action_fast(utt)
        got = hit.get("action") if hit else None
        if got != exp.split(":", 1)[1]:
            misses.append(f"{utt!r}: expected {exp}, got {got}")
    assert not misses, "Tier-0 regressions:\n" + "\n".join(misses)


def test_mute_the_music_is_not_sleep():
    """Regression (Phase 3.6): bare 'mute' must not swallow 'mute the music'."""
    import server
    assert server.detect_action_fast("mute the music") != {"action": "sleep"}
    assert server.detect_action_fast("mute") == {"action": "sleep"}
    assert server.detect_action_fast("quiet") == {"action": "sleep"}
    assert server.detect_action_fast("mute the mic") == {"action": "sleep"}


# ---------------------------------------------------------------------------
# Schema + policy

def test_parse_decision_variants():
    d = ir._parse_decision('{"intent":"open_app","target":"Brave","confidence":0.9}', "local")
    assert d and d.intent == "open_app" and d.confidence == 0.9 and d.action == {"action": "open_app", "target": "Brave"}

    d2 = ir._parse_decision('```json\n{"intent":"spotify","target":"play","confidence":1.4}\n```', "local")
    assert d2 and d2.confidence == 1.0  # clamped

    d3 = ir._parse_decision('{"intent":"launch_missiles","confidence":0.9}', "local")
    assert d3 and d3.intent == "conversation" and d3.action is None

    assert ir._parse_decision("not json", "local") is None
    assert ir._parse_decision("", "local") is None


def test_policy_thresholds():
    hi = ir.IntentDecision(intent="open_app", target="Brave", confidence=0.95, tier="local")
    assert ir.policy(hi) == "execute"
    mid = ir.IntentDecision(intent="close_app", target="Brave", confidence=0.7, tier="local")
    assert ir.policy(mid) == "confirm"          # medium -> confirm
    destr = ir.IntentDecision(intent="close_app", target="Spotify", confidence=0.99, tier="local")
    assert ir.policy(destr) == "confirm"        # destructive -> always confirm
    chat = ir.IntentDecision(intent="conversation", confidence=0.9, tier="local")
    assert ir.policy(chat) == "defer"
    clar = ir.IntentDecision(intent="maps", target="", confidence=0.4,
                             needs_clarification=True, tier="local")
    assert ir.policy(clar) == "clarify"


# ---------------------------------------------------------------------------
# Salience (Phase 3.3)

def test_salience_resolution():
    s = ir.SalienceTracker()
    s.observe_turn("open the portfolio project", action={"action": "check_dispatch", "target": "portfolio"},
                   projects=["portfolio"])
    assert s.get("project") == "portfolio"
    assert s.has_pronoun("open it")
    resolved = s.resolve("run that again")
    assert "portfolio" in resolved

    s2 = ir.SalienceTracker()
    assert not s2.has_pronoun("open brave")
    assert s2.resolve("open brave") == "open brave"  # no annotation without pronoun


def test_salience_app_and_place():
    s = ir.SalienceTracker()
    s.observe_turn("close spotify", action={"action": "close_app", "target": "spotify"})
    assert s.get("app") == "spotify"
    s.observe_turn("flights to Dubai", action={"action": "flights", "target": "Dubai|next week"})
    assert s.get("place") == "Dubai"


# ---------------------------------------------------------------------------
# Persistence + feedback loop (Phase 3.4)

@pytest.fixture()
def tmp_db(tmp_path, monkeypatch):
    import db
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t3.db")
    return tmp_path / "t3.db"


def test_decision_logging_and_outcomes(tmp_db):
    d = ir.IntentDecision(intent="browse", target="rust", confidence=0.9, tier="local")
    lid = ir.log_decision("search for rust", d)
    assert lid > 0
    ir.update_outcome(lid, "executed_ok")
    st = ir.stats()
    assert st["total"] >= 1 and st["by_outcome"].get("executed_ok", 0) >= 1


def test_examples_seed_and_learn(tmp_db):
    n = ir.seed_examples_if_empty()
    assert n >= 20
    assert ir.seed_examples_if_empty() == 0  # idempotent
    d = ir.IntentDecision(intent="open_app", target="Brave", confidence=0.9)
    ir.add_example("fire up brave browser", d, source="confirmed")
    st = ir.stats()
    assert st["examples"] >= n + 1


def test_route_uses_configured_tier0(tmp_db):
    ir.configure(tier0=lambda t: {"action": "spotify", "target": "play"} if "music" in t else None,
                 cloud=None)
    d, lid = asyncio.run(ir.route("play the music"))
    assert d.tier == "regex" and d.intent == "spotify" and d.confidence > 0.9


def test_route_tier1_mocked(tmp_db, monkeypatch):
    monkeypatch.setattr(ir, "INTENT_MODEL", "ollama/llama3.1:8b")
    ir.configure(tier0=lambda t: None, cloud=None)
    from types import SimpleNamespace
    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(
            content='{"intent":"open_app","target":"Brave","confidence":0.93}'))])

    async def fake_acompletion(**kw):
        assert kw.get("num_ctx") == 4096, "must cap context (OOM guard)"
        assert "127.0.0.1" in (kw.get("api_base") or ""), "must use IPv4 (Ollama is IPv4-only)"
        return fake_resp

    import litellm
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    d, _ = asyncio.run(ir.route("launch brave"))
    assert d.tier == "local" and d.intent == "open_app" and d.confidence == 0.93


def test_route_falls_back_to_cloud(tmp_db, monkeypatch):
    import litellm

    async def boom(**kw):
        raise RuntimeError("ollama down")

    monkeypatch.setattr(litellm, "acompletion", boom)
    async def fake_cloud(system, user):
        return '{"intent":"check_mail","target":"unread","confidence":0.88}'
    ir.configure(tier0=lambda t: None, cloud=fake_cloud)
    d, _ = asyncio.run(ir.route("check the thingamajig inbox"))  # has command hint
    assert d.tier == "cloud" and d.intent == "check_mail"


def test_prefilter_skips_model_for_conversation(tmp_db, monkeypatch):
    """Conversational traffic must never pay the 1-3 s Tier-1 model cost."""
    import litellm
    called = {"n": 0}

    async def boom(**kw):
        called["n"] += 1
        raise RuntimeError("model must not be called")

    monkeypatch.setattr(litellm, "acompletion", boom)
    ir.configure(tier0=lambda t: None, cloud=None)
    async def run():
        for utt in ["tell me a joke about butlers", "what time is it",
                    "run the voice latency probe please", "thanks"]:
            d, _ = await ir.route(utt)
            assert d.tier == "prefilter" and d.intent == "conversation", utt
        assert called["n"] == 0
    asyncio.run(run())


def test_pronoun_substitution(tmp_db, monkeypatch):
    """Phase 4.3c: bare-pronoun target rewritten from salience."""
    async def fake_local(text, hints):
        return ir.IntentDecision(intent="close_app", target="it", confidence=0.9, tier="local")
    monkeypatch.setattr(ir, "_classify_local", fake_local)
    ir.configure(tier0=lambda t: None, cloud=None)

    async def run():
        s = ir.SalienceTracker()
        s.note("app", "Spotify")
        d, _ = await ir.route("close it", s)
        assert d.target == "Spotify" and d.referents == ["Spotify"]
        # destructive intent still confirms (safety preserved)
        assert ir.policy(d) == "confirm"
        # no context -> clarify
        s2 = ir.SalienceTracker()
        d2, _ = await ir.route("close it", s2)
        assert d2.needs_clarification and "referring" in d2.clarify_question
    asyncio.run(run())


def test_prefilter_passes_commands_to_model(tmp_db, monkeypatch):
    monkeypatch.setattr(ir, "INTENT_MODEL", "ollama/llama3.1:8b")
    from types import SimpleNamespace

    async def fake_acompletion(**kw):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content='{"intent":"spotify","target":"pause","confidence":0.9}'))])

    import litellm
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    ir.configure(tier0=lambda t: None, cloud=None)
    d, _ = asyncio.run(ir.route("mute the music"))
    assert d.tier == "local" and d.intent == "spotify"


def test_route_double_failure_defers_to_conversation(tmp_db, monkeypatch):
    import litellm

    async def boom(**kw):
        raise RuntimeError("no local")

    async def boom2(system, user):
        raise RuntimeError("no cloud")

    monkeypatch.setattr(litellm, "acompletion", boom)
    ir.configure(tier0=lambda t: None, cloud=boom2)
    d, _ = asyncio.run(ir.route("open the zzz gizmo thingamajig"))  # command hint, both tiers down
    assert d.tier == "fallback" and d.intent == "conversation"


# ---------------------------------------------------------------------------
# Ambient queue (Phase 3.5)

def test_ambient_queue_rate_limit():
    q = ambient.ProactiveQueue(min_gap_s=100, max_pending=3)
    now = time.time()
    q.push("a", "first")
    q.push("b", "second")
    item = q.pop_due(now)
    assert item and item.key == "a"
    assert q.pop_due(now) is None          # rate-limited
    assert q.pop_due(now + 200) is not None  # gap elapsed


def test_ambient_queue_dedupe_and_priority():
    q = ambient.ProactiveQueue(min_gap_s=0, max_pending=3)
    q.push("cal_x", "old notice", priority=5)
    q.push("cal_x", "fresh notice", priority=5)
    assert q.pending() == ["cal_x"]
    q.push("build_1", "build done", priority=9)
    now = time.time()
    assert q.pop_due(now).key == "build_1"   # priority first
    assert q.pop_due(now).text == "fresh notice"


def test_ambient_gate():
    ambient.gate.update({"sleeping": False, "playing": False, "connected": True})
    assert not ambient.blocked()
    ambient.gate["sleeping"] = True
    assert ambient.blocked()
    ambient.gate["sleeping"] = False
    ambient.gate["playing"] = True
    assert ambient.blocked()
    ambient.gate.update({"playing": False, "connected": False})
    assert ambient.blocked()
    ambient.gate.update({"connected": True})


# ---------------------------------------------------------------------------
# DB unification (Phase 3.0)

def test_legacy_trackers_on_canonical_db():
    """Phase 3.0: all three legacy modules must live on data/jarvis.db."""
    from tracking import SuccessTracker
    from learning import UsageLearner
    from evolution import TemplateEvolver

    tr, ul, ev = SuccessTracker(), UsageLearner(), TemplateEvolver()
    try:
        for obj in (tr, ul, ev):
            assert str(obj.db_path).endswith("data/jarvis.db"), f"{type(obj).__name__} off canonical DB"
        tr.log_task("voice_intent", "test:probe", True, 0, 0.1)
        # cleanup probe row
        tr.db.execute("DELETE FROM task_log WHERE prompt = 'test:probe'")
        tr.db.commit()
    finally:
        tr.close(); ul.close(); ev.close()


# ---------------------------------------------------------------------------
# Full-menu accuracy gate (opt-in, needs warm local model)

@pytest.mark.skipif(os.getenv("FIXO_RUN_INTENT") != "1",
                    reason="opt-in: FIXO_RUN_INTENT=1 (needs warm Ollama llama3.1:8b)")
def test_intent_menu_accuracy_full():
    import server  # configures tier0 + cloud via module import
    menu = _menu()
    assert len(menu) >= 55

    async def run():
        correct = 0
        fails = []
        for utt, exp in menu:
            d, _ = await ir.route(utt)
            want = exp.split(":", 1)[1] if exp.startswith("regex:") else exp
            ok = (d.tier == "regex" and d.intent == want) if exp.startswith("regex:") \
                 else (d.intent == want or (want == "conversation" and d.intent == "conversation"))
            if ok:
                correct += 1
            else:
                fails.append(f"{utt!r}: want {exp}, got {d.intent} (tier {d.tier})")
        return correct, fails

    correct, fails = asyncio.run(run())
    acc = correct / len(menu)
    print(f"\nintent menu accuracy: {correct}/{len(menu)} = {acc:.1%}")
    assert acc >= 0.95, f"accuracy {acc:.1%} < 95%:\n" + "\n".join(fails)
