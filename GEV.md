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
patches/gev-tactical-bridge.patch   our postMessage bridge, ear handover + CSP relaxation
patches/files/                  local scratch backup — git-ignored, re-derivable
scripts/gev-bootstrap.sh        clone @ SHA + apply patch + npm ci + regenerate contract
scripts/extract_gev_contract.mjs    reads GEV's real schema -> config/gev_contract.json
config/gev_contract.json        generated: 28 actions, args, enums, bounds. DO NOT HAND-EDIT
gev_bridge.py                   FixO's side: build, validate, send, await, suggest
FixONative/Sources/FixoLink.swift      the app's one daemon socket (globe + microphone)
FixONative/Sources/GevViewport.swift   native WKWebView host: window, bridge shim, chips
FixONative/Info.plist                  bundle identity, so macOS will grant the microphone
GEV.md                          this file
```

Set up from a fresh clone:

```bash
./scripts/gev-bootstrap.sh            # build it
./scripts/gev-bootstrap.sh --check    # verify, change nothing
```

---

## Why a patch file and not a fork or a submodule

The bridge is ~140 lines in `src/main.js`. Forking means permanently owning a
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
| `fixo_listen` | `mode`, `seconds`, `off` | the on-globe ear button was pressed |

Server side, `gev_bridge.py` sends `{"type":"gev_command","id":...}` over `/ws/voice`
and parks an `asyncio.Future` keyed by that id; the host resolves it by sending
`{"type":"gev_result","id":...,"ok":...}` back. `pending.resolve` matches them up.

---

## Two ways to show the globe

**In the browser tab.** `frontend/src/gevConnector.ts` mounts the `:4173` iframe.
The tab that speaks is the tab that displays, so one socket plays both roles.

**In a native window.** `FixONative/Sources/GevViewport.swift` puts the same page
in a `WKWebView`. Cesium renders there unmodified — WebGL2 is present, the render
loop runs, and the photoreal city tiles load. GEV needs no second patch: its
bridge posts to `window.parent`, and in a web view `window.parent` *is*
`window`, so one `WKUserScript` at document start wraps `window.postMessage` —
outward frames go to Swift, inward frames fall through to the real function and
GEV's own listener fires as it always did. The `gev_response` → `gev_result`
translation lives in Swift, and a window nobody is looking at gets
`gev_pause`, so an idle globe is not burning GPU.

Those are two sockets, and the command spoken on one must reach the globe on the
other. `_Hosts` in `gev_bridge.py` therefore separates three roles:

| frame | meaning |
|---|---|
| `gev_host_listen` | "I can open a globe if asked" — a native app at launch |
| `gev_viewport` + `host: self\|native` | presentation order; only the named receiver displays, so the tab unmounts rather than doubling up |
| `gev_ready`, `gev_telemetry` | claims the **host** role; commands route to the most recent claimant, falling back to the speaker |
| `gev_host_release` | window closed or retired — the globe is handed back, the invitation stands |
| `client: "native"` | on any of the above, says who is sending it, so `/api/status` can name the surface showing the globe |
| `gev_invoke_result` | server → whoever tapped a chip: the answer, so a chip can show ✓ or the refusal instead of just going dim |

A hidden window is never a host: it is invited, presents itself, and only then
announces `gev_ready`. With the native app not running at all, the browser mounts
exactly as before.

`URLSessionWebSocketTask` delivers on a background queue and WebKit treats a call
to `evaluateJavaScript` from anywhere but the main thread as a fatal programming
error — it SIGKILLs the process. Everything inbound crosses to `DispatchQueue.main`
first.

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

## Speaking the whole engine

All 28 actions are reachable from voice, not just the six verbs FixO started with.
Three layers make that work, and all three read `config/gev_contract.json`:

**1. Tags.** `[ACTION:FLY_TO_LOCATION] Dubai` parses for any contract name — the tag
regex is rebuilt from the vocabulary, so adding an upstream action needs no parser
change. `[ACTION:X]` for an unknown `X` is stripped, never executed.

**2. Argument syntax.** One target string, three accepted shapes, tried in order:

| shape | example | notes |
|---|---|---|
| JSON | `{"query":"Dubai","rangeM":900000}` | whole target parsed as one object |
| `key=value` | `query=Dubai rangeM=900000` | quote- and brace-aware; nested JSON survives |
| positional | `BAW123 \|\|\| flight` | fills required args first, then optionals, in schema order |

Bare text with no `=` lands on that action's primary arg (`query` for
`fly_to_location`/`track_entity`, `layerId` for `set_layer_visibility`, …), so
`[ACTION:TRACK_ENTITY] BAW123` needs no ceremony. Values for `object`/`array` args are
JSON-decoded; a malformed or wrongly-typed one is refused with a named reason
(`annotations must be a JSON array.`) instead of being silently stringified and
handed to GEV, which would then reject it with something unspeakable.

**3. Tier-0 intent.** Globe commands answer from regex before any model is called, so
"zoom in", "track that flight", "switch to thermal" cost no tokens and no latency. One
gate covers the whole function: a rule fires only if the sentence names a globe concept
(a globe word, a layer alias, `iss`) **or** a viewport is already open. That is what
lets `detect_action_fast` call Tier 0 at section 3.5 — *above* the flights, maps and
open/close-app rules that share its vocabulary. Without the gate, hoisting would turn
"book a flight to Dubai" into a layer toggle; with it, `close the satellites` hides a
layer instead of quitting an app called *Satellites*, and `track that flight BAW123`
locks a callsign instead of searching for airfares.

**FixO owns the ear.** GEV ships its own microphone button, and it dials
OpenAI Realtime — a second speech model with its own transcript stream and its own
tool calls, on a key we deliberately never set. Two brains listening to one room is
not a feature. The patch hides that control and installs `#fixo-ear-button` in its
place, which posts `fixo_listen` outward: in the native window it opens FixO's
microphone for eight seconds, in the browser tab it wakes the recognizer that is
already running. Either way the words arrive at the same ear as everything else.

**State without a round-trip.** GEV already pushes `gev_telemetry` /
`gev_tracked_change`; `GevStateCache` reduces those into one line ("camera over
25.20N, 55.27E at 9000 km; style thermal; tracking BAW123") that is appended to the
system prompt and goes quiet after `STALE_AFTER_S = 300`. FixO knows where you are
looking without asking, and a failed command never dirties the cache.

---

## What to say next

Entering the globe should tell you what to do with it. `GevBridge.suggest()` is
deterministic — no LLM, no extra round trip — and reads the state the engine
itself reported: camera altitude, enabled layers, tracked entity, optics style.
Every candidate is re-validated against the contract before it is offered,
because a suggestion the engine cannot execute is worse than none: it teaches the
user that FixO lies.

The rules are state-aware, so the menu is never a fixed list. With the satellites
layer on, "Show the satellites" disappears and "When is the next station pass?"
takes its place; below ~12 km you are offered the photoreal city model and a pin;
while tracking something, the cockpit, the zoom and the release come first.

**When they are pushed** — `announce_entry` on `gev_ready` (the only moment a host
is guaranteed to exist), and `push_suggestions` after every command that changes
the globe, built from the state cache rather than by asking again.

**Where they appear** — as chips on every surface that can show them: the browser
tab's `.gev-chip` bar, and a floating bar over the bottom of the native window.
Tapping one sends `gev_invoke`, which the bridge routes to the host like any other
command. One of them is also spoken: *"The globe is up, sir. Try “Show the
satellites.”"* Speech goes to the session that armed the viewport, which is why the
native window plays its own audio instead of assuming a browser is listening.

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
- **Recommended commands** are pushed to every surface that can show them the
  moment a viewport arms itself, and again after every command that changes the
  globe. See *What to say next*.

---

## Provider keys, measured

Verified against the running engine (2026-09-28) by switching each layer on
through the same `gev_command` path FixO uses, then reading
`get_current_view_state`. Counts are global live totals, not local.

| key | unlocks | what came back |
|---|---|---|
| `GOOGLE_MAPS_API_KEY` | photoreal 3D planet, place search | `fly_to_location {query:"Eiffel Tower", waitForArrival:true}` → 48.8541 N, 2.3010 E at 502 m |
| `CESIUM_ION_TOKEN` | Bing stacks, world terrain | all four stacks switch: `bing-labels` `esri-imagery` `osm` `photoreal` |
| `OPENSKY` (oauth) | aircraft | flights **8,179**, military **127** |
| `AISSTREAM_API_KEY` | live ships | vessels **9,451** |
| `FIRMS_MAP_KEY` | active fires | detections **146,126**, 0 of 5,000 API transactions used |
| `TOMTOM_API_KEY` | real traffic | **authenticates but is not entitled.** Requests count against the budget (299 today of 40,000), yet the flow-tile endpoint answers `403 You are not allowed to access this endpoint`, so the layer renders nothing. See *Traffic needs a different TomTom product*. |
| `TFL_APP_KEY` | London street cameras | JamCams work keyless; the key only raises the quota |
| — | earthquakes **58**, satellites **11,516**, radio **750** | keyless sources, working |
| `LAUNCH_LIBRARY` (unset) | higher mission quota | still returns 27 launches on the anonymous allowance |
| `OPENAI_API_KEY` (**unset on purpose**) | GEV's own microphone | FixO stays the only listener and the only voice |

`/api/setup/status` on the dev server reports presence, never the value:
6 of 8 set, the two unset being the deliberate one and the optional one.

**Four behaviours worth knowing before blaming a key:**

1. **Some layers are region-gated.** `cctv`, `bikeshare`,
   `telegeography-submarine-cables`, `local-datacenters` and `local-dams` answer
   `Could not enable the requested layer` when the camera is outside their
   coverage. Over New York every one of them switches on. This is the engine
   being accurate, not broken.
2. **Cold versus warm.** Enabling `cctv` for the first time takes over 11 s
   (directory fetch); afterwards it is 9 ms. `COMMAND_TIMEOUT_S = 15` covers it,
   but that one command can feel slow once per session.
3. **A flight returns when it starts.** Unless `waitForArrival: true` is passed,
   reading the view immediately after `fly_to_location` reports where the camera
   *was*. Telemetry corrects the cache within a second or two.
4. **`OPENSKY_AUTH_MODE`** accepts `basic | oauth | auto | anon` upstream. We run
   `oauth`; `anon` is the no-credentials fallback if the token ever fails.

**Traffic needs a different TomTom product.** The key in `.env` is valid — the dev
broker proxies requests, they succeed authentication and consume daily budget —
but TomTom's `traffic/map/4/tile/flow/relative/{z}/{x}/{y}` endpoint answers
`403 Forbidden: You are not allowed to access this endpoint`. That is an
entitlement on the key, not a FixO or GEV defect, and it is why `traffic` is the
one layer that switches on and then shows nothing. Two ways out, both yours to
choose: enable **Traffic** for the key in the TomTom dashboard, or delete
`TOMTOM_API_KEY` — with no key the layer falls back to its built-in simulation,
which is visibly fake but at least draws something.

The broker deliberately returns a sanitized `{"error":"upstream"}` rather than the
403, so the reason is only visible by asking TomTom directly. Worth knowing before
an hour is spent debugging the globe.

And the rule this sweep produced: GEV's bridge answers `ok: true` whenever the
action *ran*, and an action can run and still refuse. `_Pending.resolve` reads the
inner `ok` too, so a layer that would not switch on is spoken as a failure with
the engine's reason, never as "online, sir."

---

## Testing

```bash
node scripts/extract_gev_contract.mjs --check   # CI drift gate
.venv/bin/pytest tests/test_gev_bridge.py
.venv/bin/python scripts/gev_e2e_probe.py       # needs FixO on :8340
.venv/bin/python scripts/fixo_ear_probe.py      # speaks into the ear, listens for the answer
```

`fixo_ear_probe.py` is the only check that covers the whole voice loop: it
synthesizes a command, streams it in as microphone PCM, and requires a spoken
answer back. No human, no cloud — the phrases are Tier-0, so a reply proves the
ear, the intent matcher and the viewport all fired. Point it at anything:
`scripts/fixo_ear_probe.py "zoom in"`.

The drift gate fails when `config/gev_contract.json` no longer matches GEV source —
i.e. someone upgraded GEV and forgot to re-baseline.

The probe stands in for the viewport host over a real `/ws/voice` session: it answers
`gev_command` truthfully and asserts that bad commands never reach the wire, that every
correction is speakable, and that all 28 actions survive tag → validate → round-trip
(8/8). Note it imports `gev_bridge` itself, so if the running daemon predates your last
edit the parity checks disagree — restart FixO before believing a failure.

---

## Licensing

Code is MIT. **Data is not.** See `spike/gods-eye-view/DATA_SOURCES.md`.
TeleGeography submarine cables are CC BY-**NC**-SA and OpenSky is non-commercial;
FixO's own `LICENSE` also requires a license for commercial use. Before any
commercial deployment: delete `src/data/local_data/telegeography_submarine_cables/`
and contact OpenSky. Keep the on-globe Google/Cesium credit and the "Data
attribution" popover intact.
