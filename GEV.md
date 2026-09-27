# God's Eye View — FixO Integration

God's Eye View (GEV) is the 3D geospatial engine FixO drives by voice: fly to a place,
track a flight or satellite, switch optics, toggle data layers, ask analytical
questions about what's on screen.

**GEV is third-party software.** It is a clone of
[bilawalsidhu/gods-eye-view](https://github.com/bilawalsidhu/gods-eye-view) (MIT,
code only — the data is separately licensed). FixO owns three things: a patch, a
generator, and a bridge. Everything else is upstream.

---

## Layout

```
spike/gods-eye-view/            third-party app — git-ignored, reproduced by bootstrap
patches/gev-pin.txt             the exact upstream SHA we run
patches/gev-tactical-bridge.patch   our 90-line postMessage bridge + CSP relaxation
patches/files/                  local scratch backup — git-ignored, re-derivable
scripts/gev-bootstrap.sh        clone @ SHA + apply patch + npm ci + regenerate contract
scripts/extract_gev_contract.mjs    reads GEV's real schema -> config/gev_contract.json
config/gev_contract.json        generated: 28 actions, args, enums, bounds. DO NOT HAND-EDIT
gev_bridge.py                   FixO's side: build, validate, send, await, suggest
GEV.md                          this file
```

Set up from a fresh clone:

```bash
./scripts/gev-bootstrap.sh            # build it
./scripts/gev-bootstrap.sh --check    # verify, change nothing
```

---

## Why a patch file and not a fork or a submodule

The bridge is ~90 lines in `src/main.js`. Forking means permanently owning a
7,800-line `vite.config.js` and 100k lines of app. A submodule pins a commit but
still leaves the patch as untracked work on someone's laptop — which is exactly the
state this repo was in. So the checkout stays ignored and **the patch is the tracked
artefact**. Drift becomes a loud failure at bootstrap instead of a silent mystery.

`spike/` was previously gitignored wholesale, which also hid `spike/main.swift` (the
SpeechAnalyzer ear daemon source). The ignore is now narrowed to
`spike/gods-eye-view/` plus its binaries and `.wav` fixtures, so FixO's own spike
code is tracked.

### After taking an upstream update

```bash
cd spike/gods-eye-view
git fetch origin && git stash && git checkout <new-sha>
git apply ../../patches/gev-tactical-bridge.patch   # a conflict here is the point
# resolve, then re-baseline everything:
git stash drop
git rev-parse HEAD > ../../patches/gev-pin.txt
git diff > ../../patches/gev-tactical-bridge.patch
node ../../scripts/extract_gev_contract.mjs
```

---

## Wire protocol

`postMessage` in both directions. The contract lives in
`spike/gods-eye-view/src/main.js` (the patched block) and is host-agnostic, which is
why the browser iframe and the native `WKWebView` both work without GEV changing.

**FixO → GEV**, `source: 'fixo_jarvis'`

| type | payload | effect |
|---|---|---|
| `gev_command` | `id`, `action`, `args` | runs the action, replies `gev_response` |
| `gev_pause` / `gev_resume` | — | toggles `viewer.useDefaultRenderLoop` |

**GEV → FixO**, `source: 'gods_eye_view'`

| type | payload | when |
|---|---|---|
| `gev_ready` | — | engine initialised |
| `gev_response` | `id`, `ok`, `result` \| `error` | one command answered |
| `gev_telemetry` | `camera{lat,lon,altitude,heading,pitch}`, `tracked` | `viewer.camera.changed` |
| `gev_tracked_change` | `tracked` | `trackedEntityChanged` |

Server side, `gev_bridge.py` sends `{"type":"gev_command","id":...}` over `/ws/voice`
and parks an `asyncio.Future` keyed by that id; the host resolves it by sending
`{"type":"gev_result","id":...,"ok":...}` back. `pending.resolve` matches them up.

---

## The command surface: 28 actions

`config/gev_contract.json` is generated from GEV's `GEV_REALTIME_TOOLS` — the same
array GEV hands to its own voice model, so it is authoritative by construction.

**Every action declares `additionalProperties: false`.** An unexpected key is a
contract violation, not an ignored hint, and `gevActions.js` closes with
`throw new Error('Unknown GEV tool: ...')`. `gev_bridge.validate()` rejects locally,
before the round-trip, and returns a reason that is speakable.

What that caught, that hand-written lists had missed:

| FixO used to send | GEV actually has |
|---|---|
| `track_aircraft`, `track_satellite` | `track_entity` with `{query, layerId}` — **no such tool as track_aircraft** |
| `set_style` | `set_visual_style` (`flir`→`thermal`, `nvg`→`surveillance` normalize for you) |
| `set_layer_visibility {layerId:'weather'}` | not a layer. 14 valid ids in the contract; atmosphere is `set_post_processing` |
| `track_entity {query, type}` | `type` is ignored — the arg is `layerId` |

Full vocabulary: `fly_to_location` `select_nearest_aircraft` `adjust_camera_zoom`
`zoom_to_globe` `set_layer_visibility` `show_data_layers_menu` `set_panel_open`
`set_context_mode` `control_cockpit` `set_visual_style` `get_entity_context`
`get_current_view_state` `set_hud` `set_detection` `set_map_stack`
`set_post_processing` `control_scene` `control_cctv` `control_radio` `track_entity`
`stop_tracking` `frame_overhead` `annotate_map` `clear_annotations` `move_camera`
`fly_route` `analyst_query` `next_iss_pass`

### Adding a voice verb

Never type a command name into a prompt or dispatch table. Go through the bridge:

```python
from gev_bridge import gev
ok, line = await gev.dispatch(ws, "gev_track", "BAW123 ||| flight")
```

`build()` maps the spoken verb to a contract call, `send()` validates and awaits the
result, and the returned line is the honest one. `gev.prompt_block()` generates the
LLM's action catalogue from the same file, so prompt and engine cannot disagree.

---

## Runtime shape

- **The dev server is mandatory.** Provider keys are brokered by Vite
  `configureServer` middleware; `dist/` is a dead globe that cannot see any key.
  `cd spike/gods-eye-view && npm run dev` → **:4173**. `PORT` in `.env` and the
  hardcoded 4173 in `frontend/src/gevConnector.ts:61` must agree.
- **`spike/gods-eye-view/.env` holds live keys, mode 0600, git-ignored.** Never
  commit, screenshot, or paste it. Rotate at the provider if exposed.
- **`OPENAI_API_KEY` must stay unset.** It arms GEV's own realtime microphone, which
  would compete with FixO for the ear. FixO is the only listener and the only voice.
- **Recommended commands** (`gev.suggest()`) are generated from live
  `get_current_view_state` — camera altitude, enabled layers, tracked entity, style —
  and each candidate is re-validated against the contract before it is offered. A
  suggestion the engine cannot execute is worse than none, because it teaches the
  user that FixO lies.

---

## Testing

```bash
node scripts/extract_gev_contract.mjs --check   # CI drift gate
.venv/bin/pytest tests/test_gev_bridge.py
```

The drift gate fails when `config/gev_contract.json` no longer matches GEV source —
i.e. someone upgraded GEV and forgot to re-baseline.

---

## Licensing

Code is MIT. **Data is not.** See `spike/gods-eye-view/DATA_SOURCES.md`.
TeleGeography submarine cables are CC BY-**NC**-SA and OpenSky is non-commercial;
FixO's own `LICENSE` also requires a license for commercial use. Before any
commercial deployment: delete `src/data/local_data/telegeography_submarine_cables/`
and contact OpenSky. Keep the on-globe Google/Cesium credit and the "Data
attribution" popover intact.
