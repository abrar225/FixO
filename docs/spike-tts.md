# Spike 2.0 — TTS bake-off (Apple M4, 16 GB)

**Date:** 2026-09-05 · **Verdict:** ✅ **Kokoro-82M fp16 (ONNX) is the primary neural voice; `say` stays as tier-2 failover.**
**Decision is evidence-based — all numbers measured on this machine, Python 3.14.**

## 1. What was validated

| Item | Result |
|---|---|
| `kokoro-onnx` installs on Python 3.14 | ✅ v0.4.7 + onnxruntime 1.29.0 (wheels exist) |
| Model weights | `data/models/kokoro/kokoro-v1.0.fp16.onnx` (163 MB) + `voices-v1.0.bin` (28 MB), from github.com/thewh1teagle/kokoro-onnx release `model-files-v1.1` (Apache-2.0) |
| British voices confirmed | `bm_george`, `bm_fable`, `bm_daniel`, `bm_lewis` (+ `bf_*` set) — butler-credible ✅ |
| Output format | 24 kHz mono float; written as s16 WAV (44/24 kHz both fine for browser `decodeAudioData`) |
| Model load | **0.5 s** cold (in-process, one-time) |

## 2. Latency numbers (measured, warm loop)

| Engine | Short ack (1.3 s audio) | Long reply (6.2 s audio) | RTF |
|---|---|---|---|
| **Kokoro fp16** (bm_george) | ~1000 ms | 1890 ms | **0.30** |
| Kokoro int8 | ~1500 ms | — | slower (CPU dequant overhead) — **rejected** |
| `say -v Daniel` | **420 ms** (incl. spawn) | **462 ms** | ~0.07 |
| Kokoro `create_stream` | TTFB 2.2 s | — | **not beneficial at reply lengths — rejected** |

## 3. The compatibility landmine (critical for 2.1)

kokoro-onnx 0.4.7's "newer export" code path feeds `speed` as **int32**, but the
v1.1 model exports expect **float** → `INVALID_ARGUMENT` crash. Fixed with a
minimal session wrapper (no library source patching):

```python
class _SpeedFloatSession:            # wraps ort.InferenceSession
    def run(self, output_names, input_feed, *a, **kw):
        if input_feed and "speed" in input_feed:
            input_feed["speed"] = input_feed["speed"].astype(np.float32)
        return self._inner.run(output_names, input_feed, *a, **kw)
    def __getattr__(self, name): return getattr(self._inner, name)

k = Kokoro.from_session(_SpeedFloatSession(raw_session), voices_path)
```

Also: onnxruntime logs ~90 benign `constant fold Reciprocal` warnings at load —
suppress via log severity or `stderr` capture at engine init.

## 4. Latency strategy derived from the numbers

- Kokoro ~1 s TTFB for typical 1–2 sentence butler replies is **acceptable** when combined with:
  1. **Phrase cache (2.3):** formulaic acks ("Right away, sir.", "I'm listening, sir.") pre-synthesized at startup → 0 ms TTFB.
  2. **Sentence streaming (2.2):** for long replies the first sentence starts playing (~1 s) while the rest is generated and the LLM is still writing.
- `say` remains tier-2: engine failure → circuit breaker → `say` (fast, always present).

## 5. Voice selection

Default `bm_george` (deep, measured British male). Alternatives tuned by env:
`bm_fable`, `bm_daniel`, `bm_lewis`, `bf_*` set. Sample files were generated at
`/tmp/kokoro_{voice}_{i}.wav` during the spike for A/B listening; regenerate via:

```bash
.venv/bin/python - <<'EOF'
from kokoro_onnx import Kokoro
import numpy as np, onnxruntime as ort, wave
# (SpeedFloatSession wrapper — see §3)
k = Kokoro("data/models/kokoro/kokoro-v1.0.fp16.onnx", "data/models/kokoro/voices-v1.0.bin")
a, sr = k.create("Right away, sir.", voice="bm_george", lang="en-us")
EOF
```

## 6. Reproduction

```bash
.venv/bin/pip install kokoro-onnx
mkdir -p data/models/kokoro && cd data/models/kokoro
curl -sLO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.fp16.onnx
curl -sLO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin
```

## 7. Phase 2.3–2.4 addendum — cache, ducking, acceptance

- **Phrase cache** (`tts_cache` table in `data/jarvis.db`): keyed on lowercased text, stores WAV BLOB + engine + hit count; dispatcher consults it before engines and stores results for texts ≤64 chars; `preseed_cache()` synthesizes 12 formulaic butler acks at startup (background). Measured cache TTFB: **2.5 ms p95** (vs ~1–2 s fresh Kokoro).
- **Spotify ducking**: `duck_spotify()`/`unduck_spotify()` via the resilient `run_applescript` bridge (own breaker name, quiet mode) — quarters volume while speaking, restores the exact prior level on `playback_state playing:false`, barge-in, or disconnect. No-op when Spotify isn't running or `TTS_DUCKING=false`.
- **Acceptance gates** (`tests/test_tts_acceptance.py`, all green): cache p95 < 50 ms ✓ (2.5); Kokoro prose median < 3000 ms ✓ (~2.0–2.2 idle, load-dependent); say median < 1500 ms ✓ (~1.1 under load, ~0.4 idle); voice-to-voice (WS transcript → first streamed audio) best < 3500 ms ✓ (2.3–2.7 s for a fresh 73-char sentence); failover chain: breaker-open engine is skipped without being called, say keeps serving ✓.
- **Latency honesty**: long digit strings are pathological for neural TTS (each digit becomes audio — a 19-digit number cost 5.3 s). Probes use word-based uniqueness. Absolute numbers vary with system load; gates use median/min accordingly.
- **Bug found & fixed during acceptance**: `fixo_ear` hung forever on stdin EOF when zero audio had been fed (`finalizeAndFinishThroughEndOfInput` never returns without audio; a MainActor-isolated watchdog couldn't fire because finalize blocked the main thread). Fixed with a detached finalize task + 5 s polling watchdog — daemon now always exits. `stt.py stop()` also reaps after kill.
