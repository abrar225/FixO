# Spike 1.0 — Apple SpeechAnalyzer API Validation (macOS 26.6.2, Apple M4)

**Date:** 2026-09-04 · **Toolchain:** Swift 6.3.3, CLT SDK macOS 26.5 (full Xcode NOT required)
**Spike source:** `spike/main.swift` → `spike/ear_spike` (throwaway; keep until Phase 1.1 lands)
**Verdict:** ✅ PROCEED with Apple SpeechAnalyzer as primary STT. Three plan amendments (see §5).

---

## 1. Module & availability — corrections to assumptions

| Assumption | Reality (compiler-verified) |
|---|---|
| `import SpeechAnalyzer` | ❌ No such module. **`import Speech`** — the analyzer APIs live in `Speech.framework` (macOS 26.0+, watchOS unavailable) |
| `SpeechPauserAnalyzer` exists | ❌ **Not present** in macOS 26.5 SDK. No pause analyzer of any kind in the module |
| `AudioBufferSequence` wrapper needed | ❌ Not needed. Input is `AsyncStream<AnalyzerInput>`; `AnalyzerInput(buffer:)` wraps `AVAudioPCMBuffer` directly |
| Separate framework install | ✅ Works with Command Line Tools SDK alone |

## 2. Verified API surface (exact shapes used by fixo_ear)

```swift
// Construction (live daemon pattern — VERIFIED WORKING)
let transcriber = SpeechTranscriber(
    locale: Locale(identifier: "en-US"),
    transcriptionOptions: [],
    reportingOptions: [.volatileResults, .alternativeTranscriptions, .fastResults],
    attributeOptions: [.audioTimeRange, .transcriptionConfidence])
let analyzer = SpeechAnalyzer(modules: [transcriber],
    options: .init(priority: .userInitiated, modelRetention: .whileInUse))
let (stream, cont) = AsyncStream<AnalyzerInput>.makeStream(of: AnalyzerInput.self)
try await analyzer.setContext(context)          // AnalysisContext
try await analyzer.start(inputSequence: stream) // non-blocking; feed via cont.yield(...)
// ... cont.finish() when mic closes ...
try await analyzer.finalizeAndFinishThroughEndOfInput() // flushes finals, ends results sequence

// Results consumption
for try await r in transcriber.results {
    r.isFinal          // ⚠️ computed, can throw → use (try? r.isFinal) or propagate
    r.text             // AttributedString
    r.alternatives     // [AttributedString] — 2–4 variants on low-confidence words
    r.range            // CMTimeRange (word-level for finals)
    // per-run confidence:
    for run in r.text.runs {
        let conf: Double? = run.attributes[AttributeScopes.SpeechAttributes.ConfidenceAttribute.self]
    }
}

// File mode (for WER harness — VERIFIED WORKING)
let analyzer = SpeechAnalyzer(modules: [transcriber])
try await analyzer.start(inputAudioFile: AVAudioFile(forReading: url), finishAfterFile: true)

// Assets
await AssetInventory.status(forModules: [transcriber])          // .unsupported/.supported/.downloading/.installed
try await AssetInventory.assetInstallationRequest(supporting: [transcriber])?.downloadAndInstall()
await SpeechTranscriber.supportedLocales   // 30 locales
await SpeechTranscriber.installedLocales   // en_GB, en_AU, en_IE, en_SG, en_US?, en_ZA, en_CA, en_IN, en_NZ
```

## 3. Behavioral findings

- **Target audio format:** `SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith:)` → **16 kHz mono Int16**. Matches the planned browser PCM transport exactly.
- **Partial results:** with `.volatileResults`, partials arrive as *growing sentence text* (`final=false`), ~every word, sub-second behind live audio.
- **Final results:** arrive as **word-level chunks** (`final=true`) with per-word confidence + time ranges; a sentence's finals stream in after the sentence ends. `resultsFinalizationTime` marks stability.
- **Confidence quality (excellent gate signal):** correct words 0.90–1.00; misrecognitions flagged low — "Builder" (for "build a") = 0.67, "Openolimo" = 0.39. **Confidence-gating design (plan 1.4) is validated by real data.**
- **Speed:** file mode ≈ 22× realtime (8.76 s in 0.39 s wall). Live mode tracked realtime exactly with partials flowing.
- **Timestamps:** yielding `AnalyzerInput(buffer:bufferStartTime:)` with self-computed times **crashes** the process: `SFSpeechErrorDomain Code=2 "Audio input timestamp overlaps or precedes prior audio input"`. For continuous mic feeds use `AnalyzerInput(buffer:)` and let the analyzer sequence internally.
- **Assets:** en-US reported `.supported` (not `.installed`) yet transcription worked immediately — a compatible installed English asset was used. `supportedLocale(equivalentTo:)` resolves fallbacks. No download prompt observed.
- **Results sequence** terminates cleanly after `finalizeAndFinishThroughEndOfInput()` — safe shutdown for the daemon.

## 4. Negative results (design amendments)

1. **`SpeechDetector` is unusable for turn-taking.** Compiles and pairs with a transcriber, but emitted **zero events** in live mode even with 2.2 s inter-sentence silences. Standalone use aborts: `Fatal error: Cannot create SpeechDetector-only worker; use with a transcriber module`. → **fixo_ear implements its own end-of-utterance heuristic:** utterance complete when no new final/partial word has arrived for ≥ 600 ms after the last final word's range end (configurable), using `resultsFinalizationTime`/wall clock.
2. **`AnalysisContext.contextualStrings[.general]` had no measurable effect** on primaries or alternatives for coined words ("Ollama"→"Openolimo", "Lyzo"→"Lizzo" — unchanged with hotwords, upper or lower case). → **Hotword biasing must be post-processing:** phonetic + edit-distance rescoring of `r.alternatives` against a bias list (projects, apps, contacts) in `stt.py` — exactly the fallback already planned in 1.4, now promoted to the only path.
3. **No `SpeechPauserAnalyzer`** on this OS/SDK — do not code against it.

## 5. Accuracy notes (from sample transcripts)

- TTS-generated speech (Daniel voice) transcribed near-perfectly except connected-speech errors ("and build a" → "and Builder") — all flagged with conf < 0.72. Real human speech should improve; WER harness (1.6) will quantify.
- Punctuation is generated (periods/commas) — strip for intent parsing, keep for TTS re-read.
- Word text arrives with leading spaces; join finals in order, don't re-split.

## 6. Pitfalls for Phase 1.1 implementation

- `isFinal` can throw; `Task { for try await ... }.value` propagates → `try await collect.value`.
- Swift 6 strict concurrency: `AVAudioPCMBuffer` is non-Sendable — capture carefully in converter closures (warnings acceptable in daemon, or `@preconcurrency import AVFoundation`).
- `CMTime` has no `+=` — use `CMTimeAdd`.
- Compile target: `swiftc` defaults to `arm64-apple-macosx26.0` here; no special flags needed beyond `-O`.
- One `SpeechTranscriber` instance per analyzer; reuse analyzer across utterances (modelRetention `.lingering` or `.processLifetime` for the daemon to avoid reload latency between utterances — measure in 1.1).

## 7. Reproduction

```bash
cd spike && swiftc -O main.swift -o ear_spike
say -v Daniel -o sample.wav --data-format=LEI16@22050 "Open Terminal and build a React landing page."
./ear_spike assets
./ear_spike file sample.wav
./ear_spike live sample.wav [hotword...]
./ear_spike detect sample.wav   # demonstrates SpeechDetector fatal
```

## 8. Phase 1.1 addendum — production daemon findings (fixo_ear)

1. **Never feed faster than realtime via `start(inputSequence:)`** — the analyzer's processing pipeline starves and zero results emerge (silent, clean exit). File transcription must use `analyzer.start(inputAudioFile:finishAfterFile:true)` (analyzer-paced, ~38× realtime). Manual feed is only for paced/live streams.
2. **Word finalization requires trailing audio.** If the stream stops at the last phoneme, trailing words never finalize. The browser mic must keep streaming silence while open; `fixo_ear` flushes on EOF as a safety net (`reason:"eof"`).
3. **`dispatchMain()` deadlocks/traps with Swift 6 main-actor Tasks** (SIGTRAP, no message). Keep top-level `await` + `Task.sleep(.max)` to stay alive.
4. Daemon contract implemented: stdin raw PCM s16le 16 kHz mono → stdout JSON lines (`ready|partial|word|utterance_end|error`); silence heuristic default 600 ms (`--silence-ms`, env `FIXO_EAR_SILENCE_MS`); locale default `en-GB` (installed on this host; `supportedLocale(equivalentTo:)` resolves fallbacks).
5. Python side: `stt.py` — `ensure_binary()` auto-compiles stale/missing daemon; `EarDaemon` (start/feed/events/stop/health) with restart budget 3/60 s → circuit breaker `disabled`; `transcribe_file()` for the WER harness. Tests: `tests/test_stt_daemon.py` (4).

## 9. Phase 1.4–1.6 addendum — accuracy, barge-in, acceptance

- **Accuracy pipeline** (`stt_accuracy.py`, wired in the ear pump): bias rescoring (proper-noun-like terms only, ≥5 chars, similarity ≥0.74, high-conf words untouched, alternatives only for single-token chunks with a decisive-improvement margin) → learned corrections (`speech_corrections` in `data/jarvis.db`, taught via "no, I said X") → confidence gate (act / confirm-once / pardon by low-word fraction). Confirmations resolve in the WS main loop so typed + Web Speech answers work too.
- **Barge-in** (Phase 1.5): frontend streams mic PCM in *all* states and reports `playback_state`; server detects sustained user partials during playback (0.4 s AEC grace + 0.35 s sustain) or a completed utterance, emits `barge_in`, client stops audio and returns to listening. Hard interrupt: any `utterance_end` during playback.
- **WER gate** (Phase 1.6): `stt_wer.py` — 50-phrase menu (`tests/data/wer_phrases.txt`), `say`-rendered reference audio → fixo_ear file mode → *the same production accuracy pipeline* → compound-aware WER (symmetric fuzzy mapping: "open code"→"opencode", "abra"→"abrar"). Corpus WER **5.24%** (43/50 perfect), gate = <8% enforced by `tests/test_stt_transport.py::test_wer_acceptance_gate`. The gate caught a real rescoring bug (alternatives mangling multi-token chunks) — fixed + regression-tested.
- Remaining known WER misses are model-level ("Abrar"→"Abra", "Three.js"→"3JS", "rust async"→"ruster sync") — the learned-corrections path fixes these organically as the user corrects them.
