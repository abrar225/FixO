"""
God's Eye View bridge tests.

The point of these is the class of bug that made GEV feel broken: FixO naming a
command the engine does not have, or passing a key the engine rejects, and then
confirming success anyway because nobody read the reply.

Regression guard for the contract itself lives in the drift gate:
    node scripts/extract_gev_contract.mjs --check
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from gev_bridge import (
    Contract,
    GevBridge,
    build,
    contract,
    resolve_result,
    validate,
)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _loaded():
    assert contract.ensure_loaded(), "config/gev_contract.json missing — run the extractor"
    yield


# ── The contract file itself ─────────────────────────────────────────────────


def test_contract_is_generated_not_hand_typed():
    meta = json.loads((REPO / "config" / "gev_contract.json").read_text())["_meta"]
    assert meta["do_not_hand_edit"] is True
    assert meta["generated_by"] == "scripts/extract_gev_contract.mjs"
    assert len(meta["gev_pinned_sha"]) == 40


def test_contract_matches_gev_source():
    """Fails loudly when GEV was upgraded and the contract was not re-baselined."""
    proc = subprocess.run(
        ["node", "scripts/extract_gev_contract.mjs", "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr.strip()


def test_all_28_actions_present():
    assert len(contract.names) == 28
    assert {"fly_to_location", "track_entity", "set_visual_style", "analyst_query"} <= set(
        contract.names
    )


# ── The bugs this integration shipped with ───────────────────────────────────


@pytest.mark.parametrize("ghost", ["track_aircraft", "track_satellite", "set_style"])
def test_ghost_verbs_are_rejected(ghost):
    ok, reason = validate(ghost, {"query": "ISS"})
    assert ok is False
    assert "not a geospatial command" in reason


def test_ghost_verbs_are_rebuilt_into_real_ones():
    assert build("gev_track", "UAL123 ||| flight")[0] == "track_entity"
    assert build("gev_sensor", "flir")[0] == "set_visual_style"
    assert build("gev_sensor", "nvg")[1] == {"style": "surveillance"}


def test_track_entity_rejects_the_ignored_type_key():
    """`type` used to be silently dropped by GEV; now it is caught before sending."""
    ok, reason = validate("track_entity", {"query": "ISS", "type": "satellite"})
    assert ok is False
    assert "does not accept type" in reason


def test_track_entity_needs_a_query():
    ok, reason = validate("track_entity", {"layerId": "flights"})
    assert ok is False
    assert "needs a query" in reason


def test_out_of_range_number_is_rejected_locally():
    ok, reason = validate("fly_to_location", {"query": "Dubai", "rangeM": 99_999_999})
    assert ok is False
    assert "no more than 20000000" in reason


def test_unknown_enum_is_rejected_with_the_valid_list():
    ok, reason = validate("set_visual_style", {"style": "plasma"})
    assert ok is False
    assert "thermal" in reason and "noir" in reason


# ── Verb mapping ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "verb,target,expect_action,expect_args",
    [
        ("gev_fly", "Dubai", "fly_to_location", {"query": "Dubai"}),
        ("gev_reset", "", "zoom_to_globe", {}),
        ("gev_track", "ISS ||| satellite", "track_entity", {"query": "ISS", "layerId": "satellites"}),
        ("gev_track", "Maersk ||| vessel", "track_entity", {"query": "Maersk", "layerId": "ais-live-vessels"}),
        ("gev_track", "F-16 ||| military", "track_entity", {"query": "F-16", "layerId": "military"}),
        ("gev_sensor", "flir", "set_visual_style", {"style": "thermal"}),
        ("gev_layer", "ships ||| on", "set_layer_visibility", {"layerId": "ais-live-vessels", "enabled": True}),
        ("gev_layer", "traffic ||| off", "set_layer_visibility", {"layerId": "traffic", "enabled": False}),
    ],
)
def test_verb_mapping(verb, target, expect_action, expect_args):
    action, args, _ = build(verb, target)
    assert action == expect_action
    assert args == expect_args
    assert validate(action, args)[0], validate(action, args)[1]


def test_track_kind_that_is_not_a_class_searches_everything_instead_of_guessing():
    action, args, note = build("gev_track", "something ||| balloon")
    assert action == "track_entity"
    assert "layerId" not in args
    assert note and "not a trackable class" in note


def test_weather_is_not_a_layer_and_says_so():
    """GEV has no weather layer; the old path sent one anyway and claimed success."""
    action, args, note = build("gev_layer", "weather ||| on")
    assert action == "set_layer_visibility"
    assert validate(action, args)[0] is False
    assert note and "not a known layer" in note


def test_layer_names_that_have_a_real_equivalent_do_map():
    assert build("gev_layer", "terrain ||| on")[0] == "set_map_stack"
    assert build("gev_layer", "aerial ||| on")[1] == {"stack": "esri-imagery"}


# ── Execution and results ────────────────────────────────────────────────────


class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_json(self, payload):
        self.sent.append(payload)


def test_dispatch_without_a_viewport_is_an_explicit_failure():
    async def run():
        return await GevBridge().dispatch(None, "gev_fly", "Dubai")

    ok, line = asyncio.run(run())
    assert ok is False
    assert "no geospatial viewport" in line.lower()


def test_rejected_command_never_reaches_the_wire():
    ws = FakeWS()

    async def run():
        return await GevBridge().dispatch(ws, "gev_layer", "weather ||| on")

    ok, line = asyncio.run(run())
    assert ok is False
    assert ws.sent == [], "an invalid command must not be sent"
    assert "weather" in line


def test_command_is_sent_and_result_is_awaited():
    ws = FakeWS()
    bridge = GevBridge()

    async def run():
        task = asyncio.create_task(bridge.send(ws, "zoom_to_globe", {}))
        while not ws.sent:
            await asyncio.sleep(0.01)
        frame = ws.sent[0]
        assert frame["type"] == "gev_command"
        assert frame["action"] == "zoom_to_globe"
        assert resolve_result({"id": frame["id"], "ok": True, "result": {"heightKm": 20000}})
        return await task

    ok, result, error = asyncio.run(run())
    assert ok is True and error == ""
    assert result["heightKm"] == 20000


def test_engine_failure_surfaces_instead_of_a_polite_lie():
    ws = FakeWS()
    bridge = GevBridge()

    async def run():
        task = asyncio.create_task(bridge.send(ws, "track_entity", {"query": "XX999"}))
        while not ws.sent:
            await asyncio.sleep(0.01)
        resolve_result(
            {"id": ws.sent[0]["id"], "ok": False, "error": 'Nothing matched "XX999"'}
        )
        return await task

    ok, result, error = asyncio.run(run())
    assert ok is False
    assert "Nothing matched" in error


def test_command_timeout_is_reported_not_hung():
    bridge = GevBridge()

    async def run():
        return await bridge.send(FakeWS(), "zoom_to_globe", {}, timeout=0.2)

    ok, _result, error = asyncio.run(run())
    assert ok is False
    assert "did not answer" in error


def test_viewport_mode_is_host_chrome_not_a_gev_command():
    ws = FakeWS()

    async def run():
        return await GevBridge().dispatch(ws, "gev_view", "globe")

    ok, line = asyncio.run(run())
    assert ok is True
    assert ws.sent[0]["type"] == "gev_viewport"
    assert "geospatial engine" in line.lower()


# ── Suggestions ──────────────────────────────────────────────────────────────


def test_every_suggestion_is_a_valid_contract_command():
    states = [
        None,
        {"camera": {"heightM": 5000}, "layers": [], "tracked": None, "style": "normal"},
        {
            "camera": {"heightM": 40_000_000},
            "layers": [
                {"id": "flights", "enabled": True},
                {"id": "satellites", "enabled": True},
            ],
            "tracked": {"id": "ual123"},
            "style": "thermal",
        },
    ]
    bridge = GevBridge()
    seen = 0
    for state in states:
        for cand in bridge.suggest(state):
            ok, reason = validate(cand["action"], cand["args"])
            assert ok, f"suggestion '{cand['label']}' is not executable: {reason}"
            seen += 1
    assert seen > 0


def test_suggestions_respond_to_what_is_on_screen():
    bridge = GevBridge()
    orbital = bridge.suggest(
        {"camera": {"heightM": 35_000_000}, "layers": [{"id": "flights", "enabled": True}], "tracked": None}
    )
    assert any("shipping lanes" in s["label"] for s in orbital)

    cockpit = bridge.suggest(
        {"camera": {"heightM": 8000}, "layers": [], "tracked": {"id": "ual123"}, "style": "normal"}
    )
    assert any(s["action"] == "control_cockpit" for s in cockpit)
    assert not any("shipping lanes" in s["label"] for s in cockpit)


def test_suggestions_are_capped_and_deduplicated():
    out = GevBridge().suggest(None, limit=3)
    assert len(out) <= 3
    labels = [s["label"] for s in out]
    assert len(labels) == len(set(labels))


# ── Prompt generation ────────────────────────────────────────────────────────


def test_prompt_block_carries_real_enums_not_prose():
    block = GevBridge().prompt_block({"set_visual_style"})
    assert "[ACTION:SET_VISUAL_STYLE]" in block
    assert "thermal" in block and "noir" in block
    assert "required: style" in block


def test_prompt_block_omits_unrequested_actions():
    block = GevBridge().prompt_block({"zoom_to_globe"})
    assert "ZOOM_TO_GLOBE" in block
    assert "TRACK_ENTITY" not in block


def test_missing_contract_disables_rather_than_invents():
    dead = Contract(path=REPO / "config" / "does_not_exist.json")
    assert dead.ensure_loaded() is False
    assert GevBridge(dead).suggest(None) == []
    assert GevBridge(dead).prompt_block() == ""
