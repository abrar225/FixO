# Spike 4.3d — Silero VAD (ONNX) + AEC measurement protocol

**Date:** 2026-09-05 · **Verdict:** ✅ VAD gate works and is wired behind
`FIXO_VAD_GATE` (default **off** until the AEC protocol below passes on real
hardware). Model: `data/models/vad/silero_vad.onnx` (BSD-4-Clause, 2.3 MB).

## 1. Contract (verified against the snakers4 reference wrapper)

The v5 ONNX is **not** a bare 512-sample classifier — the reference wrapper
(`utils_vad.py`) prepends a **64-sample context window** and carries the LSTM
state. Reproducing that exactly is what makes it work; feeding raw 512-sample
chunks yields flat ~0.001 probabilities (verified failure before the fix).

| Item | Value |
|---|---|
| Chunk | 512 samples @ 16 kHz (32 ms) |
| Context | 64 samples prepended, carried from previous chunk tail |
| State | `np.zeros((2,1,128), float32)`, updated from `stateN` output |
| Input dtype | float32 in [-1,1] (int16 / 32768) |
| `sr` input | `int64(16000)` |
| Output | speech probability `[0,1]` per chunk |

`stt.SileroVad` implements this contract with a 3-frame (≈96 ms) minimum-run
debounce so a single noisy frame cannot open the gate.

## 2. Measured on Apple M4 (CPUExecutionProvider)

| Metric | Value |
|---|---|
| Per-frame latency | **0.061 ms p50 / 0.078 ms p95** (32 ms frames → ~0.2% of one core) |
| Speech prob (Daniel TTS sentence) | max **1.000**, mean 0.993 |
| Silence prob (2 s digital silence) | max **0.009** |
| Threshold 0.5 separation | clean |

## 3. Wiring (Phase 4.3d)

- `stt.SileroVad` — lazy ONNX, mirrors `WakeWordDetector` (feed/reset/health).
- Server: when `FIXO_VAD_GATE` and playback active, PCM is fed to the VAD;
  a speech-onset flip sets `barge_state["first"]` so the existing sustain
  timer starts from raw-audio onset (~96 ms) instead of the first STT partial
  (~300–600 ms). Barge-in registration is therefore faster **and** gated by
  real speech energy, cutting echo-driven false barges.
- Default **off**: enabling requires the AEC protocol below to pass on the
  target machine (echo behaviour is room/hardware-specific and cannot be
  asserted in CI).

## 4. AEC measurement protocol (run before enabling `FIXO_VAD_GATE`)

Purpose: quantify false-barge rate when FixO's own TTS leaks through the
browser AEC. The browser `getUserMedia({echoCancellation:true})` is the
primary defence; this protocol measures what survives it.

Manual procedure (no automation can substitute for real speakers+mic):
1. `./start.sh`, open the orb, set Spotify/system volume to a test level.
2. Play a known long reply (e.g. "Tell me about the weather") at 3 volumes:
   quiet (~20%), medium (~50%), loud (~80%).
3. At each volume, run 5 replies and count `barge_in` events that fire with no
   user speech (false barges). Log via the activity feed ("Barge-in").
4. Repeat in two rooms (quiet room, room with fan/TV ambience).
5. **Pass criterion:** 0 false barges across 15 trials per room at ≤50% volume.
   If it fails, raise `FIXO_BARGE_GRACE_S`/`FIXO_BARGE_SUSTAIN_S` or leave the
   VAD gate off (partial-based barge-in from Phase 1.5 remains the default).

Harness skeleton (records the pipeline's own view; run while speaking nothing):
```bash
# server must be up; this streams TTS-to-speaker and watches for barge_in
.venv/bin/python - <<'PY'
import asyncio, json, websockets, subprocess, base64
# 1) trigger a long spoken reply via a typed transcript, 2) send NO mic audio,
# 3) assert no {"type":"barge_in"} arrives during playback.
PY
```
The scripted half (no-mic → expect no barge) is CI-safe; the speaker-leak half
is inherently manual. Both are required before flipping the gate on.

## 5. Reproduction

```bash
mkdir -p data/models/vad && cd data/models/vad
curl -sLO https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
```
