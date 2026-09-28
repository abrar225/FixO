#!/usr/bin/env python3
"""
End-to-end probe for the FixO <-> God's Eye View bridge.

Drives the server the way a real viewport host is driven: the probe sends
gev_invoke / gev_suggest, the server pushes gev_command frames out, the probe
answers them exactly like the WebView would, and we assert on what happened.

FixO must be running on :8340 (./start.sh).

    .venv/bin/python scripts/gev_e2e_probe.py
"""
import asyncio
import json
import os
import sys

import websockets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gev_bridge import contract  # noqa: E402

WS_URL = os.environ.get("FIXO_WS", "ws://127.0.0.1:8340/ws/voice")

VIEW_STATE = {
    "camera": {"latitude": 25.2, "longitude": 55.27, "heightM": 9_000_000},
    "style": "normal",
    "tracked": None,
    "layers": [{"id": "flights", "enabled": True, "count": 42}],
}


class Host:
    """Pretends to be the geospatial viewport: answers every command truthfully."""

    def __init__(self, ws):
        self.ws = ws
        self.received = []
        self.task = None

    async def start(self):
        self.task = asyncio.create_task(self._loop())
        # A viewport announces itself, and the bridge then routes commands to it
        # instead of to whichever session happens to be speaking.
        await self.ws.send(json.dumps({"type": "gev_ready"}))

    async def _loop(self):
        async for raw in self.ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            self.received.append(msg)
            if msg.get("type") != "gev_command":
                continue
            action = msg.get("action")
            args = msg.get("args") or {}
            result = (
                VIEW_STATE
                if action == "get_current_view_state"
                else {"action": action, "label": args.get("query") or args.get("style") or args.get("layerId")}
            )
            await self.ws.send(
                json.dumps({"type": "gev_result", "id": msg.get("id"), "ok": True, "result": result})
            )

    def stop(self):
        if self.task:
            self.task.cancel()

    def commands(self):
        return [m for m in self.received if m.get("type") == "gev_command"]

    def of_type(self, kind):
        return [m for m in self.received if m.get("type") == kind]

    def clear(self):
        self.received.clear()


async def settle(host, seconds=1.5):
    await asyncio.sleep(seconds)


# The contract records an argument's type but not the shape inside a nested
# object, so the few actions that genuinely need structured values carry an
# explicit example. Everything else is generated from its schema.
NESTED_EXAMPLES = {
    "annotate_map": {
        "annotations": [{"type": "pin", "target": "Eiffel Tower", "label": "FixO mark"}]
    },
    "analyst_query": {
        "layers": ["flights"],
        "scope": {"kind": "view"},
        "filters": [{"field": "altitudeM", "op": "gt", "value": 9000}],
    },
    "set_post_processing": {"bloom": {"enabled": True, "intensityPct": 60}},
}


def example_args(spec: dict) -> dict:
    """
    Build one plausible argument set for an action straight from its schema, so
    the parity sweep exercises every command without hand-writing 28 fixtures.
    """
    name = spec.get("name", "")
    if name in NESTED_EXAMPLES:
        return dict(NESTED_EXAMPLES[name])
    out = {}
    for key, arg in (spec.get("args") or {}).items():
        enum = arg.get("enum")
        if enum:
            out[key] = enum[0]
        elif arg.get("type") == "boolean":
            out[key] = True
        elif arg.get("type") in ("number", "integer"):
            out[key] = arg.get("minimum") if arg.get("minimum") is not None else 1
        elif arg.get("type") in ("object", "array"):
            out[key] = [] if arg.get("type") == "array" else {}
        elif arg.get("type") == "string":
            out[key] = "test"
    return out


async def main():
    if not contract.ensure_loaded():
        print("FAIL  contract missing — run scripts/extract_gev_contract.mjs")
        return 1
    print(f"contract: {len(contract.names)} actions @ {contract.pinned_sha[:8]}")

    checks = []
    async with websockets.connect(WS_URL, max_size=None) as ws:
        host = Host(ws)
        await host.start()
        await asyncio.sleep(0.4)

        async def invoke(action, args):
            host.clear()
            await ws.send(json.dumps({"type": "gev_invoke", "action": action, "args": args}))
            await settle(host, 3.0)

        # 1. A real command must reach the viewport.
        await invoke("fly_to_location", {"query": "Dubai"})
        cmds = host.commands()
        ok = len(cmds) == 1 and cmds[0]["action"] == "fly_to_location"
        checks.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  fly_to_location reached the viewport"
              + (f" (id {cmds[0]['id'][:12]}...)" if ok else ""))

        # 2. A verb GEV has never heard of must be refused before it is sent.
        await invoke("track_aircraft", {"query": "ISS"})
        ok = not host.commands()
        spoken = host.of_type("audio") + host.of_type("chat_event") + host.of_type("text")
        checks.append(ok)
        correction = (spoken[0].get("text") if spoken else "") or ""
        print(f"{'PASS' if ok else 'FAIL'}  ghost verb track_aircraft blocked before send")
        print(f"        correction spoken: {correction[:90] or '(none)'}")

        # 3. A valid action with an invalid argument must also be caught.
        await invoke("set_layer_visibility", {"layerId": "weather", "enabled": True})
        ok = not host.commands()
        checks.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  'weather' rejected as a layer before send")

        # 4. A bad enum value must not go on the wire either.
        await invoke("set_visual_style", {"style": "plasma"})
        ok = not host.commands()
        checks.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  invented style 'plasma' rejected before send")

        # 5. Entering the globe must ask for live state and return executable items.
        host.clear()
        await ws.send(json.dumps({"type": "gev_suggest"}))
        await settle(host, 2.5)
        asks = {c["action"] for c in host.commands()}
        sugg = host.of_type("gev_suggestions")
        items = sugg[0]["suggestions"] if sugg else []
        valid = all(i["action"] in contract.names for i in items)
        ok = "get_current_view_state" in asks and bool(items) and valid
        checks.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  suggestions read live state, returned {len(items)} executable commands")
        for item in items:
            print(f"        · {item['label']}  [{item['action']}]")

        # 6. An unmatched result must be ignored, not looped.
        host.clear()
        await ws.send(json.dumps({"type": "gev_result", "id": "nobody-home", "ok": True}))
        await settle(host, 0.6)
        ok = not host.commands()
        checks.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  stray gev_result ignored, no feedback loop")

        # 7. Parity: every action in the contract must survive a tag, validation
        # and the round trip. This is the Phase 2 acceptance criterion — FixO can
        # reach the whole engine, not the six verbs it started with.
        print("\n  capability parity across the contract:")
        parity_failures = []
        for name, spec in sorted(contract.actions.items()):
            host.clear()
            await ws.send(json.dumps({"type": "gev_invoke", "action": name, "args": example_args(spec)}))
            await settle(host, 0.15)
            cmds = host.commands()
            if len(cmds) != 1 or cmds[0]["action"] != name:
                parity_failures.append((name, cmds or host.of_type("chat_event")))
        if parity_failures:
            for name, what in parity_failures:
                print(f"        FAIL  {name}: {what}")
        checks.append(not parity_failures)
        print(
            f"{'PASS' if not parity_failures else 'FAIL'}  "
            f"{len(contract.names) - len(parity_failures)}/{len(contract.names)} actions reached the viewport"
        )

        # 8. A malformed nested argument must be caught here, not by GEV.
        await invoke("annotate_map", {"annotations": "pins please"})
        ok = not host.commands()
        checks.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  non-JSON nested argument rejected before send")

        host.stop()

    print()
    passed = sum(checks)
    print(f"{passed}/{len(checks)} end-to-end checks passed")
    return 0 if passed == len(checks) else 1


sys.exit(asyncio.run(main()))
