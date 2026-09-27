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

    def start(self):
        self.task = asyncio.create_task(self._loop())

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


async def main():
    if not contract.ensure_loaded():
        print("FAIL  contract missing — run scripts/extract_gev_contract.mjs")
        return 1
    print(f"contract: {len(contract.names)} actions @ {contract.pinned_sha[:8]}")

    checks = []
    async with websockets.connect(WS_URL, max_size=None) as ws:
        host = Host(ws)
        host.start()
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
        spoken = host.of_type("audio") or host.of_type("text")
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

        host.stop()

    print()
    passed = sum(checks)
    print(f"{passed}/{len(checks)} end-to-end checks passed")
    return 0 if passed == len(checks) else 1


sys.exit(asyncio.run(main()))
