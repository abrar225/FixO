# Spike 4.0.0 — openWakeWord verification (Apple M4, 16 GB)

**Date:** 2026-09-05 · **Verdict:** ✅ PROCEED to custom `hey_fixo` training + `stt.py` integration.
**Library:** openwakeword 0.6.0 (Apache-2.0) · **Backend:** ONNX via onnxruntime 1.29 (already installed).

## 1. Verified facts (measured, not assumed)

| Item | Result |
|---|---|
| Stock models | `alexa`, `hey_mycroft`, **`hey_jarvis`**, `hey_rhasspy`, `timer`, `weather` (v0.5.1 release) |
| Hey-jarvis ONNX exists | ✅ `hey_jarvis_v0.1.onnx`, 1.27 MB |
| Frontend models exist | ✅ `melspectrogram.onnx` (1.09 MB) + `embedding_model.onnx` (1.33 MB) |
| Total footprint | **~3.6 MB** in `data/models/wakeword/` (git-ignored, Kokoro pattern) |
| tflite runtime on this Mac | ❌ not installed — **ONNX backend is mandatory** (works, verified) |
| Input contract | 16 kHz mono s16le, **1280-sample (80 ms) frames** to `predict()` |
| Frontend paths overridable | ✅ `Model(..., melspec_model_path=, embedding_model_path=)` — no site-packages patching |
| Model init cost | **0.07 s** (negligible; safe to construct per-connection) |

## 2. Latency (M4 CPU, 71 frames of real speech audio)

| Metric | Value |
|---|---|
| Per-inference p50 | **1.28 ms** |
| Per-inference p95 | **1.38 ms** |

At 80 ms frames this is ~1.7% of one core. No threading, batching, or Metal work needed.

## 3. Detection quality (stock hey_jarvis, Daniel TTS voice)

| Audio | Peak score | Frame of peak |
|---|---|---|
| "Hey Jarvis, open the terminal…" | **0.9987** | ~1.0 s (exactly on the phrase) |
| "Hey Fixo, open the terminal…" | 0.0015 | — (no trigger, as expected) |
| Conversational non-wake speech | 0.0001 | — |
| 10 s digital silence | 0.0000 | — |

Score floor is pristine: threshold 0.5 gives ~500× headroom over noise. The
stock model proves the pipeline end-to-end but **does not hear "fixo"** —
custom training is required (user decision, locked).

## 4. Integration shape (validated against current code)

- Frontend streams 640-sample (40 ms) frames in all states while native
  (`main.ts:102-105`) → detector buffers 2 frames → 1 predict per 80 ms.
- Insertion point: `stt.py` beside `EarDaemon` (`feed`/`events`/`health` pattern);
  WS-bytes fan-out (`server.py:3734`) and wake injection (`server.py:3792`)
  already exist — **zero transport/frontend changes**.
- While `native_asleep`: wake hit → `{"type":"wake","source":"voice_fast"}`
  (distinct source for telemetry); transcript-phrase path stays as fallback.

## 5. Custom-training requirements (for Phase 4.0 wiring)

- `train.py` needs **torch + torchinfo + torchmetrics** (none installed;
  CPU wheel ~200 MB, one-time training cost only — never a runtime dep).
- Positives: ~200 TTS clips (`say` Daniel + Kokoro `bm_george`, varied
  speeds/phrasings of "hey fixo"); negatives: 50-phrase WER audio + silence
  + room noise; 20% held out.
- Acceptance (same harness as §3, rerun on the custom model): recall >95%,
  false accepts <1/hour-equivalent, per-inference <5 ms.

## 6. Custom hey_fixo training (Phase 4.0) — what actually worked

**Final model: `data/models/wakeword/hey_fixo_v0.1.onnx` (~870 KB).**
Streaming validation (single long-lived model, continuous audio — the only
honest protocol): **3/3 true wakes, 0 stray events, ~0.4–1.4 s latency,
1.68 ms inference, silence floor 0.03.**

Training data: 175 positives (`say` Daniel 4 rates × 35 phrasings + Kokoro
`bm_george` × 35) + 238 negatives (50 WER + 13 near-miss + 175 hey-variants
across 2 voices). Script: `data/train_wakeword/train_hey_fixo.py`
(git-ignored training dir; procedure recorded here).

Lessons (each verified by a failed run first):
1. **Position variance kills MLP wake words.** The classifier has no translation
   invariance — random phrase offsets in training produce mush. Center every
   phrase; streaming alignment does the rest (sharp single-region peaks).
2. **Never mix negative speech into positives.** It creates contradictory
   supervision ("hey google" present → positive vs pure → negative) that pins
   false accepts at 1.0. Backgrounds for positives: silence/noise only.
3. **Silence handling is Goldilocks**: zero silence negatives → silence
   converges to 0.78 (permanent wake); mixed silence+speech negatives →
   short phrases in silence score 0 (blind after quiet); 10 pure-silence
   windows → floor 0.03 with correct phrase detection.
4. **Validate streaming, not windows.** Window-level val metrics (recall 1.0)
   said "perfect" while streaming fired on everything — the rolling buffer
   dynamics only appear in continuous inference. Cold-buffer transients and
   multi-instance ONNX session leaks (`libc++abi` crash) also only appear
   there; production uses one long-lived instance.
5. **auto_train's negative-weight ramp collapses on small data** (recall 0.0
   twice). Custom loop: balanced batches, plain BCE, best-checkpoint by
   recall-then-maxneg. Bigger net (256/2) did not help — data design did.
6. **Residual weakness (honest)**: "hey google/siri/alexa"-type patterns can
   still spike — mitigated architecturally by the provisional-wake design
   (§7): the model is a high-recall first stage, STT phrase-matching verifies.

## 7. Wiring (Phase 4.0)

- `stt.WakeWordDetector`: lazy openWakeWord ONNX, 40 ms chunks → 80 ms
  windows, threshold 0.5 + 2-frame debounce + ~1.6 s refractory. No subprocess.
- Server feeds it the same PCM in the bytes path **only while asleep**;
  on hit → provisional wake (3 s window) → matching `utterance_end`
  wakes AND routes any trailing command ("hey fixo, open terminal" in one
  breath) via `strip_wake_phrase`. Transcript-phrase wake untouched.
- Tests: `tests/test_wakeword.py` (6: strip cases, missing-model error,
  real-model fire/silence/refractory, WS provisional→remainder flow).
- Flags: `WAKE_ENGINE`, `FIXO_WAKE_MODEL/THRESHOLD/DEBOUNCE/PROVISIONAL_S`.

## 8. Reproduction

```bash
.venv/bin/pip install openwakeword
mkdir -p data/models/wakeword && cd data/models/wakeword
for f in melspectrogram.onnx embedding_model.onnx hey_jarvis_v0.1.onnx; do
  curl -sLO https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/$f
done
.venv/bin/python - <<'EOF'
from openwakeword.model import Model
m = Model(wakeword_models=["data/models/wakeword/hey_jarvis_v0.1.onnx"],
          inference_framework="onnx",
          melspec_model_path="data/models/wakeword/melspectrogram.onnx",
          embedding_model_path="data/models/wakeword/embedding_model.onnx")
import numpy as np
print(m.predict(np.zeros(1280, dtype=np.int16)))  # expect ~0.0 scores
EOF
```

## 8. GAP closure (validation follow-up)

**GAP A — STT power-gating (was: detector advisory only).** Implemented behind
`FIXO_WAKE_GATE_STT` (**default false — opt-in**). While asleep and gated, STT
is **not** fed; PCM accumulates in a ~3 s preroll ring (`wake_preroll`,
75×40 ms frames) and only the wake detector runs. A detector hit flushes the
preroll into STT, arms a `WAKE_CAPTURE_S` (5 s) capture window so the full wake
utterance + trailing command are transcribed even if a flushed non-wake segment
arrives first, and the existing `matches_wake_phrase` transcript check still
confirms the wake (a false detector hit costs one brief STT spin-up, never a
false wake). The gate disarms on wake, on sleep-entry, and on capture-window
expiry. **Why default off:** the real detector needs a few trailing frames after
the word to fire, and preroll-flush timing against real STT is fragile — the
always-on-STT + transcript-match path is the reliability-proven default. Enable
for power saving once validated on your own speech. Test:
`test_wake_gate_preroll_power_gating` (sets the flag true; asserts STT stays
cold for the first two frames, then the detector fire flushes the preroll and
the wake lands).

**GAP B — false wakes from ambiguous phonetic variants.** `matches_wake_phrase`
now applies a context rule to `FIXO_PHONETIC_VARIANTS` (real words like
"fixture", "six o", "fishy", "fixed"): a variant wakes only when it is the whole
utterance, or sits at the start / after a greeting AND is followed by a command
word or end-of-utterance. Unambiguous `WAKE_PHRASES` ("hey fixo", "fixo",
"jarvis", …) still match anywhere. Fixed false wakes: "open the fixture",
"six o clock", "fixed the bug", "a fishy story", "fresco painting",
"fix this bug" — all now rejected; "hey fixer", "hey fishy", "fixo open
terminal", "hey fisica play jazz" still wake. Test:
`test_wake_phrase_no_false_wake_on_ambiguous_variants`.
