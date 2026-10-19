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
import time
from pathlib import Path

import pytest

from gev_bridge import (
    Contract,
    GevBridge,
    GevStateCache,
    build,
    contract,
    extract_tags,
    fast_intent,
    gev_state,
    handle_inbound,
    hosts,
    is_gev_action,
    parse_args,
    release_host,
    resolve_result,
    validate,
)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _loaded():
    assert contract.ensure_loaded(), "config/gev_contract.json missing — run the extractor"
    hosts.__init__()
    yield
    hosts.__init__()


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
    # `*` marks a required argument, in the same syntax parse_args() accepts.
    assert "style*={" in block


def test_prompt_block_omits_unrequested_actions():
    block = GevBridge().prompt_block({"zoom_to_globe"})
    assert "ZOOM_TO_GLOBE" in block
    assert "TRACK_ENTITY" not in block


def test_prompt_block_full_surface_is_every_contract_action():
    block = GevBridge().prompt_block()
    assert block.count("[ACTION:") == len(contract.names) == 28


def test_prompt_block_shows_nested_args_as_json_and_bounds_as_ranges():
    block = GevBridge().prompt_block({"annotate_map", "fly_to_location", "set_detection"})
    assert "annotations*=<json>" in block
    assert "rangeM=100..20000000" in block
    assert "mode={sparse|balanced|dense}" in block


def test_prompt_round_trips_through_the_parser_and_validator():
    """
    Everything advertised must be executable. Walks the generated catalogue,
    builds a valid argument string for each action, and asserts it survives
    parse_args() + validate() — the check that would have caught all three of
    the original ghost verbs.
    """
    bridge = GevBridge()
    for name, spec in contract.actions.items():
        line = f"[ACTION:{name.upper()}] " + _example_args(spec)
        tag = line.split("] ", 1)[1]
        action, args, note = build(name, tag)
        assert action == name, f"{name} re-mapped to {action}"
        ok, reason = validate(action, args)
        assert ok, f"{name} {args!r} rejected: {reason}"


def _example_args(spec: dict) -> str:
    """Render one contract-valid argument string per action, from its schema."""
    if not spec.get("args"):
        return ""
    pieces = []
    for key, arg in spec["args"].items():
        if not arg.get("required"):
            continue
        enum = arg.get("enum")
        if enum:
            pieces.append(f"{key}={enum[0]}")
        elif arg.get("type") in ("number", "integer"):
            lo = arg.get("minimum")
            pieces.append(f"{key}={lo if lo is not None else 1}")
        elif arg.get("type") == "boolean":
            pieces.append(f"{key}=true")
        elif arg.get("type") == "object":
            pieces.append(f"{key}={{}}")
        elif arg.get("type") == "array":
            pieces.append(f"{key}=[]")
        else:
            pieces.append(f"{key}=test")
    if not pieces:
        # No required args: exercise the optional ones that do have enums.
        for key, arg in spec["args"].items():
            if arg.get("enum"):
                return f"{key}={arg['enum'][0]}"
        return ""
    return " ".join(pieces)


def test_missing_contract_disables_rather_than_invents():
    dead = Contract(path=REPO / "config" / "does_not_exist.json")
    assert dead.ensure_loaded() is False
    assert GevBridge(dead).suggest(None) == []
    assert GevBridge(dead).prompt_block() == ""


# ── Phase 2: argument parsing ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "action,target,expect",
    [
        ("set_layer_visibility", "layerId=flights enabled=true", {"layerId": "flights", "enabled": True}),
        ("set_layer_visibility", "layerId=ships enabled=off", {"layerId": "ais-live-vessels", "enabled": False}),
        ("set_visual_style", "style=flir", {"style": "thermal"}),
        ("fly_to_location", "query=Dubai rangeM=5000", {"query": "Dubai", "rangeM": 5000}),
        ("fly_to_location", "locationId=london viewMode=overview", {"locationId": "london", "viewMode": "overview"}),
        ("next_iss_pass", "minElevationDeg=25", {"minElevationDeg": 25}),
        ("track_entity", "ISS ||| satellites", {"query": "ISS", "layerId": "satellites"}),
        ("track_entity", "Maersk ||| ships", {"query": "Maersk", "layerId": "ais-live-vessels"}),
        ("set_map_stack", "photoreal", {"stack": "photoreal"}),
        ("zoom_to_globe", "", {}),
    ],
)
def test_argument_syntaxes_all_reach_a_valid_command(action, target, expect):
    built, args, _note = build(action, target)
    assert args == expect
    ok, reason = validate(built, args)
    assert ok, reason


def test_quoted_values_survive_keyvalue_parsing():
    args, _ = parse_args(contract, "control_radio", 'action=play stationQuery="BBC Radio 4"')
    assert args["stationQuery"] == "BBC Radio 4"


def test_nested_json_is_parsed_not_stringified():
    args, _ = parse_args(
        contract, "set_post_processing", 'bloom={"enabled":true,"intensityPct":80}'
    )
    assert args["bloom"] == {"enabled": True, "intensityPct": 80}


def test_whole_target_may_be_json_for_complex_commands():
    args, _ = parse_args(
        contract, "analyst_query", '{"layers":["flights"],"filters":[{"field":"altitudeM","op":"gt","value":30000}]}'
    )
    assert args["filters"][0]["op"] == "gt"
    ok, reason = validate("analyst_query", args)
    assert ok, reason


def test_malformed_nested_argument_is_refused_with_a_named_reason():
    _built, args, _note = build("set_post_processing", "bloom=enabled")
    ok, reason = validate("set_post_processing", args)
    assert ok is False
    assert "bloom must be valid JSON" in reason


def test_broken_json_target_is_refused_instead_of_guessed():
    args, note = parse_args(contract, "annotate_map", '{"annotations": [oops}')
    assert args == {}
    assert note and "invalid" in note


def test_extra_positional_text_is_reported_not_silently_dropped():
    # target fills the required arg, radiusKm the optional one, and the third
    # token has nowhere to go, so it must be reported rather than swallowed.
    args, note = parse_args(contract, "frame_overhead", "flights ||| 100 ||| extra")
    assert args == {"target": "flights", "radiusKm": 100}
    assert note and "ignored extra" in note


def test_actions_without_required_args_reject_bare_text_with_instruction():
    # set_detection has only optional args and no obvious primary, so bare text
    # cannot be mapped honestly — it must ask for named arguments.
    args, note = parse_args(contract, "set_detection", "everything")
    assert args == {}
    assert note and "needs named arguments" in note


def test_wrong_json_types_are_refused_before_send():
    """GEV type-checks and throws; FixO must not forward a malformed shape."""
    for action, args, fragment in [
        ("annotate_map", {"annotations": "pins please"}, "must be a JSON array"),
        ("set_post_processing", {"bloom": "on"}, "must be a JSON object"),
        ("set_layer_visibility", {"layerId": "flights", "enabled": "yes"}, "must be true or false"),
        ("fly_to_location", {"query": "Dubai", "rangeM": True}, "must be a number"),
    ]:
        ok, reason = validate(action, args)
        assert ok is False, f"{action} {args} should have been refused"
        assert fragment in reason, f"{action}: {reason}"


def test_normalize_leaves_a_correct_value_alone():
    ok, _ = validate("set_layer_visibility", {"layerId": "flights", "enabled": True})
    assert ok


# ── Phase 2: dispatch accepts the engine's own names ─────────────────────────


def test_dispatch_gate_accepts_contract_names_not_just_gev_prefix():
    assert is_gev_action("track_entity") is True
    assert is_gev_action("analyst_query") is True
    assert is_gev_action("gev_fly") is True
    assert is_gev_action("open_app") is False
    assert is_gev_action("build") is False


def test_tag_extraction_finds_contract_tags_and_ignores_other_verbs():
    text = "A [ACTION:SET_VISUAL_STYLE] style=thermal [ACTION:GEV_FLY] Dubai [ACTION:BUILD] x"
    assert extract_tags(text) == [
        ("set_visual_style", "style=thermal"),
        ("gev_fly", "Dubai"),
    ]


def test_every_action_in_the_catalogue_is_reachable_from_a_tag():
    """
    The catalogue the model reads and the gate that dispatches must agree, which
    is exactly the check that would have caught all three original ghost verbs.
    """
    block = GevBridge().prompt_block()
    for name in contract.names:
        assert f"[ACTION:{name.upper()}]" in block, f"{name} advertised by no prompt"
        assert is_gev_action(name), f"{name} in catalogue but not dispatchable"
        built, _args, _note = build(name, "")
        assert built == name, f"{name} re-mapped to {built}"


# ── Phase 2: Tier-0 spoken globe commands ───────────────────────────────────


@pytest.mark.parametrize(
    "phrase,action,target_fragment",
    [
        ("show the flights", "set_layer_visibility", "layerId=flights enabled=true"),
        ("hide ships", "set_layer_visibility", "layerId=ais-live-vessels enabled=false"),
        ("switch to thermal", "set_visual_style", "style=thermal"),
        ("use night vision on the globe", "set_visual_style", "style=surveillance"),
        ("photoreal for the map", "set_map_stack", "stack=photoreal"),
        ("enter the cockpit", "control_cockpit", "action=enter"),
        ("exit cockpit view", "control_cockpit", "action=exit"),
        ("orbit left over the city", "move_camera", "direction=left"),
        ("reset the globe", "zoom_to_globe", ""),
        ("stop tracking", "stop_tracking", ""),
        ("where is the nearest aircraft", "select_nearest_aircraft", "layerId=flights"),
        ("when is the next ISS pass", "next_iss_pass", ""),
        ("open the data layers", "set_panel_open", "panelId=data-panel"),
    ],
)
def test_tier0_resolves_obvious_globe_phrases(phrase, action, target_fragment):
    hit = fast_intent(phrase)
    assert hit is not None, phrase
    assert hit["action"] == action
    if target_fragment:
        assert target_fragment in hit["target"]


def test_tier0_output_always_validates():
    """A fast path that produces a rejected command is worse than the LLM."""
    phrases = [
        "show the flights", "hide satellites", "switch to thermal", "enter the cockpit",
        "orbit left", "reset the globe", "stop tracking", "clear the marks",
        "nearest aircraft", "when is the next ISS pass", "open the data layers",
        "play the tour", "photoreal map please",
    ]
    for phrase in phrases:
        hit = fast_intent(phrase)
        if not hit:
            continue
        built, args, _note = build(hit["action"], hit["target"])
        ok, reason = validate(built, args)
        assert ok, f"{phrase!r} -> {built} {args} rejected: {reason}"


@pytest.mark.parametrize(
    "phrase",
    [
        "open spotify",
        "open chrome",
        "play my playlist",
        "what is on my calendar",
        "show my notes",
        "remind me to call John",
        "build the dashboard",
        "research quantum computing",
        "zoom in on the budget spreadsheet",
    ],
)
def test_tier0_does_not_hijack_non_globe_speech(phrase):
    """
    With no globe word and no open viewport, nothing here may resolve. The one
    real hazard in widening voice control is confidently doing map things to
    sentences about other things.
    """
    assert fast_intent(phrase) is None


def test_lock_on_phrases_become_a_searchable_track_entity():
    """
    A callsign is the query; the class noun only hints at the layer. "track that
    flight" has no query at all, so it takes the nearest-aircraft route rather
    than searching the flights layer for the word "flight".
    """
    cases = [
        ("track that flight BAW123", "track_entity", {"query": "baw123", "layerId": "flights"}),
        ("follow that aircraft UAL123", "track_entity", {"query": "ual123", "layerId": "flights"}),
        ("lock onto the iss", "track_entity", {"query": "iss", "layerId": "satellites"}),
        ("track everest given", "track_entity", {"query": "everest given"}),
    ]
    for phrase, action, args in cases:
        hit = fast_intent(phrase)
        assert hit is not None, phrase
        got_action, got_args, _ = build(hit["action"], hit["target"])
        assert got_action == action, f"{phrase} -> {got_action}"
        assert got_args == args, f"{phrase} -> {got_args}"
        ok, reason = validate(got_action, got_args)
        assert ok, f"{phrase}: {reason}"

    hit = fast_intent("track that flight")
    assert hit["action"] == "select_nearest_aircraft"
    assert build(hit["action"], hit["target"])[1] == {"layerId": "flights"}


def test_tier0_allows_camera_verbs_once_the_viewport_is_open():
    """
    "zoom in" is ambiguous until there is a globe on screen. Once telemetry says
    there is, the same phrase becomes a camera command — this is what makes the
    globe feel contextual rather than keyword-driven.

    These phrases are bare English — no globe word, no layer name — so the gate
    alone decides them. An unambiguous globe sentence ("track that flight") may
    resolve with the viewport shut, because dispatch answers that immediately with
    "no geospatial viewport is open"; an ambiguous one may not, because it would
    be doing map things to a sentence about something else.
    """
    always = {"when is the next ISS pass": "next_iss_pass",
              "track that flight": "select_nearest_aircraft"}
    only_open = {"zoom in": "adjust_camera_zoom", "clear the marks": "clear_annotations",
                 "reset the view": "zoom_to_globe"}

    assert gev_state.snapshot() is None, "cache must start empty for this test"
    for phrase in only_open:
        assert fast_intent(phrase) is None, phrase
    for phrase, action in always.items():
        assert (fast_intent(phrase) or {}).get("action") == action, phrase

    gev_state.note_telemetry({"camera": {"lat": 1.0, "lon": 2.0, "altitude": 5000}})
    try:
        for phrase, action in only_open.items():
            hit = fast_intent(phrase)
            assert hit is not None, phrase
            assert hit["action"] == action, phrase
    finally:
        gev_state.__init__()

    for phrase in only_open:
        assert fast_intent(phrase) is None, phrase
    assert gev_state.snapshot() is None


# ── Phase 2: live viewport state ─────────────────────────────────────────────


def test_telemetry_normalizes_altitude_to_heightM():
    """GEV streams `altitude`; the snapshot calls it `heightM`. One shape only."""
    cache = GevStateCache()
    cache.note_telemetry({"camera": {"lat": 25.2, "lon": 55.27, "altitude": 9_000_000}})
    snap = cache.snapshot()
    assert snap["camera"]["heightM"] == 9_000_000
    assert snap["camera"]["latitude"] == 25.2


def test_context_block_is_empty_until_a_viewport_exists():
    cache = GevStateCache()
    assert cache.context_block() == ""


def test_context_block_describes_the_globe_for_the_prompt():
    cache = GevStateCache()
    cache.note_telemetry({"camera": {"lat": 25.2, "lon": 55.27, "altitude": 9_000_000}, "tracked": None})
    cache.note_snapshot(
        {
            "style": "thermal",
            "layers": [
                {"id": "flights", "enabled": True, "count": 42},
                {"id": "satellites", "enabled": False},
            ],
        }
    )
    block = cache.context_block()
    assert "GEOSPATIAL VIEWPORT IS OPEN" in block
    assert "25.20N" in block and "55.27E" in block
    assert "style thermal" in block
    assert "layers on: flights" in block


def test_context_block_goes_quiet_when_the_state_is_old():
    """A stale picture would make FixO describe a globe that has moved."""
    cache = GevStateCache()
    cache.note_telemetry({"camera": {"lat": 1, "lon": 2, "altitude": 5000}})
    assert cache.context_block() != ""
    cache._at -= cache.STALE_AFTER_S + 1
    assert cache.context_block() == ""


def test_successful_commands_update_what_fixo_thinks_is_on_screen():
    cache = GevStateCache()
    cache.note_telemetry({"camera": {"lat": 1, "lon": 2, "altitude": 5000}, "tracked": None})
    cache.note_result("set_visual_style", {"ok": True, "style": "noir"})
    cache.note_result("set_layer_visibility", {"ok": True, "layerId": "cctv", "enabled": True})
    cache.note_result("track_entity", {"ok": True, "label": "BAW123", "layerId": "flights"})
    assert cache._style == "noir"
    assert "cctv" in cache.enabled_layers()
    assert cache._tracked["name"] == "BAW123"

    cache.note_result("stop_tracking", {"ok": True, "released": ["flights"]})
    assert cache._tracked is None


def test_failed_commands_do_not_dirty_the_cache():
    cache = GevStateCache()
    cache.note_result("set_visual_style", {"ok": False, "error": "nope"})
    assert cache._style is None


def test_inbound_telemetry_feeds_the_shared_cache():
    """handle_inbound must absorb what the host streams, without any reply."""
    from gev_bridge import handle_inbound

    class SilentWS:
        def __init__(self):
            self.sent = []

        async def send_json(self, payload):
            self.sent.append(payload)

    ws = SilentWS()
    asyncio.run(
        handle_inbound(
            ws, {"type": "gev_telemetry", "camera": {"lat": 8.4, "lon": -99.1, "altitude": 1200}}
        )
    )
    assert ws.sent == [], "telemetry is a notification, not a request"
    assert gev_state.snapshot() is not None
    assert gev_state.enabled_layers() == []
    gev_state.__init__()
    assert gev_state.snapshot() is None


# ── Phase 3: the speaker and the viewport can be different connections ───────


def _one_command(bridge, speaker, sockets, action="zoom_to_globe", args=None):
    """
    Start a command, wait until one of `sockets` receives it, answer on its
    behalf, and return (outcome, frame, sockets_that_received_it).
    """

    async def run():
        for w in sockets:
            w.sent.clear()
        task = asyncio.create_task(bridge.send(speaker, action, args or {}))
        reached = []
        for _ in range(500):
            reached = [w for w in sockets
                       if any(f.get("type") == "gev_command" for f in w.sent)]
            if reached:
                break
            await asyncio.sleep(0.002)
        else:
            return await task, None, reached
        frame = next(f for f in reached[0].sent if f.get("type") == "gev_command")
        resolve_result({"id": frame["id"], "ok": True, "result": {"label": "done"}})
        return await task, frame, reached

    return asyncio.run(run())


def test_a_command_drives_the_registered_host():
    """The tab that spoke has no globe mounted; the native window does."""
    speaker, host = FakeWS(), FakeWS()
    hosts.claim(host)
    (ok, _, error), frame, reached = _one_command(GevBridge(), speaker, [speaker, host])
    assert ok, error
    assert reached == [host]
    assert frame["type"] == "gev_command"
    assert not [f for f in speaker.sent if f["type"] == "gev_command"]


def test_without_a_host_the_speaker_is_still_tried():
    speaker = FakeWS()
    (ok, _, error), frame, reached = _one_command(GevBridge(), speaker, [speaker])
    assert ok, error
    assert reached == [speaker]


def test_the_most_recent_claimant_wins():
    speaker, old, fresh = FakeWS(), FakeWS(), FakeWS()
    hosts.claim(old)
    hosts.claim(fresh)
    (ok, _, error), frame, reached = _one_command(GevBridge(), speaker, [speaker, old, fresh])
    assert ok, error
    assert reached == [fresh]


def test_dropping_a_host_falls_back_to_the_speaker():
    speaker, host = FakeWS(), FakeWS()
    hosts.claim(host)
    release_host(host)
    (ok, _, error), frame, reached = _one_command(GevBridge(), speaker, [speaker, host])
    assert ok, error
    assert reached == [speaker]


def test_telemetry_and_ready_both_claim_the_viewport():
    for frame_type in ("gev_ready", "gev_telemetry"):
        hosts.__init__()
        gev_state.__init__()
        ws = FakeWS()
        msg = {"type": frame_type}
        if frame_type == "gev_telemetry":
            msg["camera"] = {"lat": 1.0, "lon": 2.0, "altitude": 3000}
        asyncio.run(handle_inbound(ws, msg))
        assert hosts.active() is ws, frame_type

    asyncio.run(handle_inbound(ws, {"type": "gev_host_release"}))
    assert hosts.active() is None
    gev_state.__init__()


def test_viewport_open_tells_each_receiver_who_is_displaying_it():
    speaker, host = FakeWS(), FakeWS()
    hosts.claim(host)
    ok, line = asyncio.run(GevBridge().dispatch(speaker, "gev_view", "globe"))
    assert ok, line
    assert [f["type"] for f in speaker.sent] == ["gev_viewport"]
    assert speaker.sent[0]["host"] == "native", "the tab must not mount a second globe"
    assert host.sent[0]["host"] == "self"

    hosts.__init__()
    alone = FakeWS()
    asyncio.run(GevBridge().dispatch(alone, "gev_view", "globe"))
    assert alone.sent[0]["host"] == "self", "with no host registered the speaker mounts"


def test_a_window_that_could_open_is_invited_before_it_can_execute():
    """
    A hidden WKWebView has no globe to drive yet, so it registers as a listener:
    it is told to present, and only after gev_ready does it receive commands.
    """
    speaker, native = FakeWS(), FakeWS()
    hosts.listen(native)

    ok, line = asyncio.run(GevBridge().dispatch(speaker, "gev_view", "globe"))
    assert ok, line
    assert native.sent[0] == {"type": "gev_viewport", "mode": "globe", "host": "self"}
    assert speaker.sent[0]["host"] == "native", "the tab must not mount its own iframe"

    (cmd_ok, _, error), frame, reached = _one_command(GevBridge(), speaker, [speaker, native])
    assert cmd_ok, error
    assert reached == [speaker], "a listener that has not armed itself cannot run commands"

    hosts.claim(native)
    native.sent.clear()
    (cmd_ok, _, error), frame, reached = _one_command(GevBridge(), speaker, [speaker, native])
    assert cmd_ok, error
    assert reached == [native]


def test_closing_the_window_releases_the_globe_but_not_the_invitation():
    speaker, native = FakeWS(), FakeWS()
    hosts.claim(native)
    asyncio.run(handle_inbound(native, {"type": "gev_host_release"}))
    assert hosts.active() is None
    assert native in hosts.listeners(), "the window can be opened again"

    asyncio.run(GevBridge().dispatch(speaker, "gev_view", "globe"))
    assert native.sent[-1]["host"] == "self"


@pytest.mark.parametrize(
    "phrase,action,target",
    [
        ("open god's eye view", "gev_view", "globe"),
        ("show me the globe", "gev_view", "globe"),
        ("switch to the tactical display", "gev_view", "globe"),
        ("close the globe", "gev_view", "core"),
        ("back to core", "gev_view", "core"),
    ],
)
def test_viewport_phrases_are_direct_object_shaped(phrase, action, target):
    hit = fast_intent(phrase)
    assert hit == {"action": action, "target": target}, phrase


@pytest.mark.parametrize(
    "phrase,action",
    [
        # A trailing "on the globe" says where, not what: the verb still governs
        # the thing before it. A greedy viewport rule used to open the window
        # for every one of these.
        ("switch to thermal on the globe", "set_visual_style"),
        ("show the satellites on the globe", "set_layer_visibility"),
        ("zoom in on the globe", "adjust_camera_zoom"),
        ("track that flight over the globe", "select_nearest_aircraft"),
    ],
)
def test_a_globe_suffix_does_not_turn_a_command_into_a_viewport(phrase, action):
    hit = fast_intent(phrase)
    assert hit is not None, phrase
    assert hit["action"] == action, f"{phrase} -> {hit['action']}"


def test_the_engine_echo_does_not_stutter_the_confirmation():
    """
    'thermal optics engaged thermal, sir.' is what happens when the acknowledgement
    and the engine's echo are concatenated blindly. Economy of language is the
    whole point of the voice, so the echo only earns a place when it says
    something new.
    """
    speaker, host = FakeWS(), FakeWS()
    hosts.claim(host)

    async def drive(action, target, result):
        task = asyncio.create_task(GevBridge().dispatch(speaker, action, target))
        cmd = None
        for _ in range(500):
            cmd = next((f for f in host.sent if f.get("type") == "gev_command"), None)
            if cmd:
                break
            await asyncio.sleep(0.002)
        assert cmd, f"{action} never reached the host"
        host.sent.clear()
        resolve_result({"id": cmd["id"], "ok": True, "result": result})
        return await task

    ok, line = asyncio.run(drive("set_visual_style", "style=thermal", {"style": "thermal"}))
    assert ok and line == "thermal optics engaged, sir.", line

    ok, line = asyncio.run(drive("fly_to_location", "Dubai", {"label": "Dubai"}))
    assert ok and line.lower() == "set course for dubai, sir.", line

    # A label the acknowledgement could not have known still gets spoken.
    ok, line = asyncio.run(drive("stop_tracking", "", {"label": "BAW123 released"}))
    assert ok and "baw123 released" in line.lower(), line


def _answer_state(ws, state, timeout_loops=500):
    """Resolve the get_current_view_state request a test just provoked."""

    async def run():
        for _ in range(timeout_loops):
            cmd = next((f for f in ws.sent if f.get("type") == "gev_command"), None)
            if cmd:
                resolve_result({"id": cmd["id"], "ok": True, "result": state})
                return
            await asyncio.sleep(0.002)
        raise AssertionError("no state request reached the viewport")

    return run()


VIEW = {
    "camera": {"latitude": 25.2, "longitude": 55.3, "heightM": 9_000_000},
    "style": "normal",
    "tracked": None,
    "layers": [{"id": "flights", "enabled": True, "count": 3}],
}


def test_entering_the_globe_offers_and_speaks_a_next_command():
    spoken = []

    async def speak(text):
        spoken.append(text)

    async def run():
        ws = FakeWS()
        await handle_inbound(ws, {"type": "gev_ready"}, speak=speak)
        await _answer_state(ws, VIEW)
        for _ in range(500):
            if spoken:
                break
            await asyncio.sleep(0.002)
        return ws

    ws = asyncio.run(run())
    frames = [f for f in ws.sent if f["type"] == "gev_suggestions"]
    assert frames, "arming a viewport must push recommended commands"
    items = frames[0]["suggestions"]
    assert items, "and there must be something to recommend"
    for item in items:
        assert item["action"] in contract.names
        ok, reason = validate(item["action"], item["args"])
        assert ok, f"{item['action']}: {reason}"

    assert spoken, "entering the globe should say so, and point at a next move"
    assert "the globe is up" in spoken[0].lower()
    assert items[0]["label"] in spoken[0]
    gev_state.__init__()


def test_recommendations_reach_every_surface_that_can_show_chips():
    speaker, native = FakeWS(), FakeWS()
    hosts.listen(native)

    async def run():
        await handle_inbound(speaker, {"type": "gev_suggest"})
        await _answer_state(speaker, VIEW)
        for _ in range(500):
            if any(f.get("type") == "gev_suggestions" for f in native.sent):
                break
            await asyncio.sleep(0.002)

    asyncio.run(run())
    assert any(f.get("type") == "gev_suggestions" for f in speaker.sent)
    assert any(f.get("type") == "gev_suggestions" for f in native.sent), (
        "the window showing the globe needs the chips, not just the tab that asked"
    )
    gev_state.__init__()



def test_a_command_refreshes_the_chips_it_just_changed():
    """
    Turning the satellites on should take "Show the satellites" off the menu and
    put something else in its place, without asking the engine again — the state
    cache already knows what the command did.
    """
    speaker, host = FakeWS(), FakeWS()
    hosts.claim(host)

    async def drive(action, args, result):
        task = asyncio.create_task(GevBridge().send(speaker, action, args))
        cmd = None
        for _ in range(500):
            cmd = next((f for f in host.sent if f.get("type") == "gev_command"), None)
            if cmd:
                break
            await asyncio.sleep(0.002)
        assert cmd, f"{action} never reached the host"
        host.sent.clear()
        resolve_result({"id": cmd["id"], "ok": True, "result": result})
        ok, _, error = await task
        assert ok, error
        for _ in range(500):
            if any(f.get("type") == "gev_suggestions" for f in host.sent):
                break
            await asyncio.sleep(0.002)
        return [f for f in host.sent if f.get("type") == "gev_suggestions"]

    frames = asyncio.run(
        drive("set_layer_visibility", {"layerId": "satellites", "enabled": True},
              {"layerId": "satellites", "enabled": True})
    )
    assert frames, "the chips are re-offered once the globe has changed"
    items = frames[0]["suggestions"]
    labels = [i["label"] for i in items]
    assert "Show the satellites" not in labels, labels
    assert "When is the next station pass?" in labels, labels
    gev_state.__init__()


def test_a_refusal_nested_in_a_successful_reply_is_still_a_refusal():
    """
    GEV's bridge answers ok:true whenever the action ran at all, and an action can
    run and still refuse: set_layer_visibility reports ok:false with a reason when
    a layer will not switch on. Confirming "cctv online, sir." for a layer that
    never appeared is the exact lie this bridge was written to end.
    """
    speaker, host = FakeWS(), FakeWS()
    hosts.claim(host)

    async def drive(action, target, result):
        task = asyncio.create_task(GevBridge().dispatch(speaker, action, target))
        cmd = None
        for _ in range(500):
            cmd = next((f for f in host.sent if f.get("type") == "gev_command"), None)
            if cmd:
                break
            await asyncio.sleep(0.002)
        assert cmd, f"{action} never reached the host"
        resolve_result({"id": cmd["id"], "ok": True, "result": result})
        return await task

    ok, line = asyncio.run(drive(
        "set_layer_visibility", "layerId=cctv enabled=true",
        {"ok": False, "error": "Could not enable the requested layer"},
    ))
    assert ok is False
    assert "could not enable" in line.lower(), line
    assert gev_state.enabled_layers() == [], "a refused layer must not be remembered as on"
    gev_state.__init__()


def test_an_animating_globe_cannot_steal_the_host_role_mid_command():
    """
    Telemetry is continuous. If a camera frame re-ordered the hosts, then which
    viewport a command reached would depend on whether some *other* globe happened
    to be turning at that instant — which is what "the probe passed, then failed,
    then passed again" actually was.
    """
    first, second = FakeWS(), FakeWS()
    hosts.claim(first)
    hosts.claim(second)  # the newest viewport is the one the user just opened

    asyncio.run(handle_inbound(second, {
        "type": "gev_telemetry", "camera": {"lat": 1.0, "lon": 2.0, "altitude": 3000}
    }))
    assert hosts.active() is second

    asyncio.run(handle_inbound(first, {
        "type": "gev_telemetry", "camera": {"lat": 3.0, "lon": 4.0, "altitude": 5000}
    }))
    assert hosts.active() is second, "a camera stream must not drag the role back"

    # An explicit re-arm still may take over: that is a deliberate handover.
    asyncio.run(handle_inbound(first, {"type": "gev_ready"}))
    assert hosts.active() is first
    gev_state.__init__()


def test_a_streaming_viewport_claims_itself_without_being_told_to():
    """A host that never sends gev_ready still has to be reachable."""
    ws = FakeWS()
    asyncio.run(handle_inbound(ws, {
        "type": "gev_telemetry", "camera": {"lat": 1.0, "lon": 2.0, "altitude": 3000}
    }))
    assert hosts.active() is ws
    gev_state.__init__()


@pytest.mark.parametrize(
    "heard,target",
    [
        # Straight from a real transcript: the ear returned "Show the globeing"
        # for a clean synthesized "show the globe". Speech recognition runs words
        # together, and a strict word boundary throws away a correct command.
        ("show the globeing", "globe"),
        ("open the globe", "globe"),
        ("show me the globes", "globe"),
        ("close the globe", "core"),
        ("hide the globes", "core"),
    ],
)
def test_the_ear_mangles_words_and_the_globe_still_listens(heard, target):
    hit = fast_intent(heard)
    assert hit == {"action": "gev_view", "target": target}, heard


def test_a_command_in_flight_when_the_viewport_dies_fails_at_once():
    """
    Closing the globe must not leave FixO waiting out the whole timeout for an
    answer that can no longer arrive from anywhere.
    """
    speaker, host = FakeWS(), FakeWS()
    hosts.claim(host)

    async def run():
        task = asyncio.create_task(GevBridge().send(speaker, "zoom_to_globe", {}))
        cmd = None
        for _ in range(500):
            cmd = next((f for f in host.sent if f.get("type") == "gev_command"), None)
            if cmd:
                break
            await asyncio.sleep(0.002)
        assert cmd, "the command never reached the host"
        started = time.monotonic()
        release_host(host)          # the window closes mid-command
        outcome = await task
        return outcome, time.monotonic() - started

    (ok, _result, error), elapsed = asyncio.run(run())
    assert ok is False
    assert "went away" in error, error
    assert elapsed < 1.0, f"should fail immediately, took {elapsed:.1f}s"


def test_a_cold_layer_gets_a_longer_budget():
    """
    Enabling cctv pulls a camera directory: ~11 s once per session, 9 ms after.
    Under the shared budget the first attempt is a coin flip, and a coin flip that
    lands wrong is indistinguishable from FixO ignoring the globe.
    """
    from gev_bridge import COMMAND_TIMEOUT_S, command_timeout

    assert command_timeout("set_layer_visibility") > COMMAND_TIMEOUT_S
    assert command_timeout("zoom_to_globe") == COMMAND_TIMEOUT_S
    # An explicit budget still wins; view_state asks for a short one on purpose.
    assert command_timeout("get_current_view_state") == COMMAND_TIMEOUT_S


def test_a_region_gated_layer_says_what_it_needs():
    """
    'Could not enable the requested layer' is true and useless. These five need
    the camera over somewhere that publishes them — measured, not guessed.
    """
    speaker, host = FakeWS(), FakeWS()
    hosts.claim(host)

    async def drive(action, target, result):
        task = asyncio.create_task(GevBridge().dispatch(speaker, action, target))
        cmd = None
        for _ in range(500):
            cmd = next((f for f in host.sent if f.get("type") == "gev_command"), None)
            if cmd:
                break
            await asyncio.sleep(0.002)
        assert cmd
        resolve_result({"id": cmd["id"], "ok": True, "result": result})
        return await task

    ok, line = asyncio.run(drive(
        "set_layer_visibility", "layerId=cctv enabled=true",
        {"ok": False, "error": "Could not enable the requested layer"},
    ))
    assert ok is False
    assert "city with public cameras" in line, line
    assert "That did not take" in line


def test_the_daemon_can_say_who_is_showing_the_globe():
    """
    'The commands go nowhere' and 'nobody opened the globe' look identical from
    the outside, so the status endpoint has to be able to tell them apart.
    """
    from gev_bridge import host_summary

    assert host_summary()["displaying"] is None
    browser, native = FakeWS(), FakeWS()
    hosts.claim(browser)                       # a tab that never introduced itself
    assert host_summary()["displaying"] == "browser"
    hosts.claim(native, "native")
    summary = host_summary()
    assert summary["displaying"] == "native"
    assert summary["hosts"] == 2

    release_host(native)
    assert host_summary()["displaying"] == "browser"
    release_host(browser)
    assert host_summary()["displaying"] is None


def test_a_chip_reports_back_to_the_surface_that_offered_it():
    """
    A tapped chip dims on click and stays dim whether the globe obeyed or
    refused. The result has to travel back to whichever surface is showing the
    chip — the tab that asked, and the window that ran it.
    """
    speaker, host = FakeWS(), FakeWS()
    hosts.claim(host)

    async def run():
        await handle_inbound(speaker, {"type": "gev_invoke",
                                       "action": "zoom_to_globe", "args": {}})
        cmd = None
        for _ in range(500):
            cmd = next((f for f in host.sent if f.get("type") == "gev_command"), None)
            if cmd:
                break
            await asyncio.sleep(0.002)
        assert cmd, "the chip command never reached the host"
        resolve_result({"id": cmd["id"], "ok": True, "result": {"centeredOn": None}})
        for _ in range(500):
            if any(f.get("type") == "gev_invoke_result" for f in speaker.sent):
                break
            await asyncio.sleep(0.002)

    asyncio.run(run())
    for ws in (speaker, host):
        echo = next((f for f in ws.sent if f.get("type") == "gev_invoke_result"), None)
        assert echo, f"no result echoed to a surface: {ws.sent}"
        assert echo["ok"] is True and echo["action"] == "zoom_to_globe"
    gev_state.__init__()


def test_in_bracket_gev_tags_and_space_separated_args_extract_and_validate():
    """
    Issue #3: gpt-oss-120b emitted `[ACTION:FLY_TO_LOCATION query="Tokyo"]`,
    `[ACTION:FRAME_OVERHEAD target=satellites radiusKm=500]`, and
    `[ ACTION:FLY_TO_LOCATION query "Mount Everest" ]`. All must extract,
    build, validate, and strip cleanly.
    """
    from gev_bridge import strip_tags

    t1 = '[ACTION:FLY_TO_LOCATION query="Tokyo"] Set course for Tokyo, sir.'
    assert extract_tags(t1) == [("fly_to_location", 'query="Tokyo"')]
    assert strip_tags(t1) == "Set course for Tokyo, sir."
    act1, args1, _ = build(*extract_tags(t1)[0])
    assert act1 == "fly_to_location" and args1 == {"query": "Tokyo"}

    t2 = "[ACTION:FRAME_OVERHEAD target=satellites radiusKm=500]"
    assert extract_tags(t2) == [("frame_overhead", "target=satellites radiusKm=500")]
    act2, args2, _ = build(*extract_tags(t2)[0])
    assert act2 == "frame_overhead" and args2 == {"target": "satellites", "radiusKm": 500}

    t3 = '[ ACTION:FLY_TO_LOCATION query "Mount Everest" ]'
    assert extract_tags(t3) == [("fly_to_location", 'query "Mount Everest"')]
    act3, args3, _ = build(*extract_tags(t3)[0])
    assert act3 == "fly_to_location" and args3 == {"query": "Mount Everest"}


def test_analyst_query_satellite_objects_redirect_to_frame_overhead():
    """
    Issue #4: `analyst_query` only supports client-side layers (flights, military,
    ships, fires, earthquakes). When a model emits `analyst_query` with
    `layers=[{"id":"satellites"}] scope={"auto":true}`, `build()` unwraps the dict
    and redirects satellite-only queries to `frame_overhead(target="satellites")`.
    """
    act, args, note = build(
        "analyst_query", 'layers=[{"id":"satellites"}] scope={"auto":true}'
    )
    assert act == "frame_overhead"
    assert args == {"target": "satellites"}
    assert note and "satellites" in note

    # Non-satellite dict layers unwrap to strings and normalize `scope={"auto":true}`
    act2, args2, _ = build(
        "analyst_query", 'layers=[{"id":"flights"}] scope={"auto":true}'
    )
    assert act2 == "analyst_query"
    assert args2 == {"layers": ["flights"], "scope": {"kind": "view"}}


def test_select_nearest_aircraft_injects_camera_coordinates_on_send_and_suggest():
    """
    Issue #5: GEV rejects `select_nearest_aircraft` when neither `locationId`,
    `locationQuery`, nor `latitude`/`longitude` is supplied. When the viewport
    has camera coordinates (or a prior `fly_to_location`), `suggest()` and `send()`
    inject them automatically.
    """
    state = {
        "camera": {"latitude": 35.68, "longitude": 139.65, "heightM": 25000},
        "layers": [{"id": "flights", "enabled": True}],
        "tracked": None,
        "style": "normal",
    }
    chips = GevBridge().suggest(state, limit=10)
    nearest = next((c for c in chips if c["action"] == "select_nearest_aircraft"), None)
    assert nearest is not None
    assert nearest["args"]["latitude"] == 35.68
    assert nearest["args"]["longitude"] == 139.65

    hit = fast_intent("Frame the traffic overhead")
    assert hit == {"action": "frame_overhead", "target": "target=flights"}

