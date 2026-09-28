# FixO — Unified Technical Architecture & System Blueprint

> **Notice to Engineering & AI Agents**: This document is the unified ground truth for the **FixO** repository. Every architecture diagram, dataflow path, variable name, database schema, and protocol specification in this document is derived directly from the audited source code. Do not introduce speculative or non-existent capabilities into this documentation.

---

## 1. System Overview & Purpose

### 1.1 Architectural Narrative
**FixO** is a voice-first, low-latency, autonomous developer workstation and ambient AI companion engineered natively for macOS (Darwin on Apple Silicon / arm64 and x86_64). Rather than functioning as a standard conversational chatbot or a cloud-dependent audio wrapper, FixO operates as an in-process, OS-integrated control plane. It executes full-duplex conversational audio streaming, orchestrates multi-agent coding engines (OpenCode, Ollama) within sandboxed terminal sessions, binds bi-directionally to native macOS services (Apple Calendar via EventKit, Apple Mail, Apple Notes via AppleScript), and visualizes system state through an audio-reactive 3D particle orb alongside an integrated 3D geospatial planetary engine ("God's Eye View" / GEV).

The system enforces a strict butler persona: dry British wit, extreme economy of language (strictly 1–2 sentences per voice response), and immediate autonomous execution without rhetorical customer-service filler.

### 1.2 Primary User Flows & Entry Points
1. **One-Click Orchestrated Launch (`start.sh`)**:
   - Boots the optional OmniRoute AI Gateway daemon (port `20128`).
   - Ensures Ollama is running (`127.0.0.1:11434`) and unloads standby GPU models to ensure zero initial VRAM overhead.
   - Starts the God's Eye View geospatial engine (`spike/gods-eye-view`, Vite dev server) on port `4173`. The dev server — not `dist/` — is required because it brokers every provider key from `spike/gods-eye-view/.env`.
   - Starts the FixO FastAPI daemon (`app.main:app`) on port `8340`.
   - Compiles and launches the native Swift menu-bar agent (`FixONative`, `build/FixONative`).
   - A single `trap` tears all four down together on Ctrl+C.

   > **Migration caveat, verified against `start.sh`:** `server.py` is still the monolith (~30 REST routes, browser automation, research, work mode, dispatch reporting, weather). `app.main:app` is no longer a stub, though: it has the microphone path (`ear_link.py` — streaming STT, wake gate, VAD barge-in), its own speech playback in the native app, all 28 God's Eye View commands via `gev_bridge`, and 21 everyday capabilities via `fixo_actions.py` (memory, tasks, applications, Spotify, terminals, folders, maps, flights, weather, browser, WhatsApp, dispatch status, calendar/mail/Notes lookups, screen description). What is *not* wired answers honestly rather than confirming a lie, and the model is only shown what works. The remaining gap is the browser/research/build cluster plus the REST surface. See `GEV.md`.

2. **Full-Duplex Voice & Ambient Audio Pipeline**:
   - **Intake**: Browser Web Speech API or streaming 16kHz 16-bit PCM mic audio over WebSocket (`/ws/voice`).
   - **Wake Detection**: Multi-mode wake via native ONNX wake word (`hey_fixo_v0.1.onnx`), browser-based acoustic energy impulse detector (triple-clap detector in `frontend/src/clap.ts`), or Web Speech transcript parsing.
   - **Synthesis**: In-process ONNX neural TTS (Kokoro-82M) with fallback to native macOS `/usr/bin/say`. Audio is sliced into sentence chunks, checked against an SQLite binary audio cache (`tts_cache`), ducked against active Spotify playback via AppleScript, and streamed over WebSocket as binary WAV chunks.
   - **Barge-In Interrupt**: Real-time microphone analysis detects user interruption during synthesis, instantly firing a `barge_in` frame that cancels server synthesis and stops client-side playback.

3. **Autonomous Developer Workstation (Work Mode)**:
   - Spawns persistent coding sessions in dedicated Terminal workspaces using `OpenCodeEngine` (cloud models) or `OllamaEngine` (local Qwen models).
   - Injects requirement briefs compiled from YAML blueprints (`templates/prompts/`).
   - Wraps commands with background heartbeat monitors and exit code listeners (`work_mode.py`), logging execution state to `data/sessions/` and `data/jarvis.db`.

4. **Proactive Ambient Event Loop (`ambient.py`)**:
   - Background daemon monitoring system state, Apple Calendar schedules, active build statuses, and hardware telemetry (battery level, CPU load).
   - Dispatches unsolicited voice notifications through an alert queue gated by user focus states.

### 1.3 The 4-Phase Maturity Model (Roadmap Verification)

Based on runtime verification against codebase implementation:

| Phase | Milestone Name | Status | Verified Codebase Capabilities |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **Deterministic Fast Core** | **100% Production** | WebSocket voice duplex (`/ws/voice`), 3-tier intent routing (`intent_router.py`), AppleScript integrations (`applescript.py`, `calendar_access.py`, `mail_access.py`, `notes_access.py`), local SQLite WAL persistence with FTS5 search (`memory.py`), system app management and Spotify playback (`actions.py`). |
| **Phase 1.5**| **Local Audio & Resilient STT** | **100% Production** | Native PCM audio ingestion over WebSocket, Silero VAD gating, OpenWakeWord ONNX integration, `fixo_ear` Swift daemon bridge (Apple SpeechAnalyzer), phonetic hotword rescoring and confidence correction gate (`stt_accuracy.py`, `speech_corrections` table). |
| **Phase 2** | **Neural TTS & Fluid Voice** | **100% Production** | Kokoro-82M ONNX local neural synthesis with circuit breaker (`tts.py`), sentence-level streaming synthesis, binary WAV phrase cache (`tts_cache`), Spotify volume ducking during speech, and client-side barge-in interruption handling. |
| **Phase 3** | **Autonomous Agent Swarm** | **Functional** | Multi-agent task planner (`planner.py`, `orchestrator.py`), YAML prompt blueprint expansion (`templates.py`), autonomous QA evaluation agent (`qa.py`), self-improving prompt template evolution (`evolution.py`, `ab_testing.py`), and skill marketplace ingestion (`skills_ingest.py`, `skills` table). |
| **Phase 4** | **Multimodal Ambient OS** | **Experimental** | Live browser tab DOM and screenshot inspection (`browser_vision.py`), God's Eye View geospatial tracking (`spike/gods-eye-view`, `gevConnector.ts`), proactive background event queue (`ambient.py`), Swift borderless transparent desktop HUD overlay (`desktop-overlay/JarvisOverlay.swift`). |

---

## 2. Technology Stack & Architecture Matrix

### 2.1 Runtime Environments & Languages
- **Backend**: Python 3.10+ (validated through Python 3.14 on macOS arm64/Apple Silicon).
- **Frontend**: TypeScript 5.3+, Vite 5.4+, Vanilla CSS (Custom HUD design system), HTML5 Web Audio API.
- **Native macOS Bridges**: Swift 5.9+ (EventKit, SpeechAnalyzer, AppKit HUD), AppleScript / OSA via `/usr/bin/osascript`.
- **Inference Runtimes**: ONNX Runtime (`onnxruntime`), LiteLLM, Ollama daemon (`127.0.0.1:11434`), OmniRoute proxy (`localhost:20128`).
- **Database**: SQLite 3 (C-extension via Python `sqlite3`), Journal Mode = WAL, Synchronous = NORMAL, FTS5 virtual tables enabled.

### 2.2 Component Architecture Matrix

| Layer | Component / Module | Technology | File Path | Purpose | Key Dependencies |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Server** | FastAPI Core & Hub | FastAPI, Uvicorn, WebSockets | `server.py` | Central HTTP/WS server, session lifecycle, message demuxer | `fastapi`, `uvicorn`, `starlette` |
| **Routing** | 3-Tier Intent Router | Regex, Ollama, LiteLLM | `intent_router.py` | Tier 0 regex -> Tier 1 Ollama -> Tier 2 Cloud routing | `requests`, `litellm` |
| **LLM Gateway**| Hybrid Brain | LiteLLM, OmniRoute | `server.py` | Multi-model invocation across Groq, Gemini, NVIDIA, Ollama | `litellm` |
| **Audio In** | Ear Daemon & VAD | Swift, Silero VAD, openWakeWord | `stt.py` | 16kHz PCM stream processing, wake word detection, VAD gating | `onnxruntime`, `numpy`, `spike/ear_spike` |
| **STT Bias** | STT Accuracy Engine | Levenshtein, Phonetic Map | `stt_accuracy.py` | Hotword rescoring, learned substitutions, confidence gate | `sqlite3`, `difflib` |
| **Audio Out** | Neural TTS & Fallback| Kokoro-82M ONNX, macOS `say` | `tts.py` | Low-latency voice synthesis, sentence streaming, audio ducking | `kokoro-onnx`, `soundfile`, `osascript` |
| **Memory** | Memory & Task DB | SQLite 3, FTS5 | `memory.py` | Structured facts, preferences, tasks, notes with FTS5 search | `sqlite3` |
| **Knowledge** | Graph-RAG Store | NetworkX, SQLite | `memory_graph.py` | Multi-session conversation graph linking entities and tools | `networkx`, `sqlite3` |
| **OS Bridges** | AppleScript Controller | AppleScript, Subprocess | `applescript.py` | Process-isolated osascript execution with circuit breaker | `subprocess`, `asyncio` |
| **Actions** | System Action Engine | Python, AppleScript | `actions.py` | Spotify, apps, terminal, maps, flights, build triggers | `subprocess`, `applescript.py` |
| **Work Mode** | Coding Engine Runner | Shell, OpenCode, Ollama | `work_mode.py` | Persistent coding sessions with terminal and heartbeat hooks | `subprocess`, `dispatch_registry.py` |
| **Dispatch** | Dispatch Registry | SQLite | `dispatch_registry.py`| Tracks asynchronous background builds and CLI sessions | `sqlite3` |
| **Calendar** | Calendar Bridge | Swift EventKit, AppleScript | `calendar_access.py` | Reads and writes calendar events via Swift helper or OSA | `helpers/calendar_helper` |
| **Mail** | Mail Bridge (Read-Only)| AppleScript | `mail_access.py` | Read-only unread counts, subject lists, body extraction | `applescript.py` |
| **Notes** | Notes Bridge | AppleScript | `notes_access.py` | Search, retrieve, and append to native Apple Notes | `applescript.py` |
| **Vision** | Browser & Tab Vision | AppleScript, screencapture | `browser_vision.py` | Active tab URL/DOM extraction, route times, window capture | `applescript.py`, `screencapture` |
| **Agents** | Task Planner | YAML, LLM | `planner.py` | Generates structured implementation plans from blueprints | `pyyaml`, `templates.py` |
| **Agents** | Plan Orchestrator | Asyncio, State Machine | `orchestrator.py` | Multi-step plan execution, dependency graph resolution | `planner.py`, `qa.py`, `skills_ingest.py` |
| **Agents** | QA Verification Agent| Python, Subprocess | `qa.py` | Validates generated code, runs syntax tests and lints | `subprocess` |
| **Agents** | Skill Marketplace | Python, JSON, SQLite | `skills_ingest.py` | Ingests, audits, and scopes external skills from `skills.sh` | `sqlite3`, `hashlib` |
| **Ambient** | Proactive Daemon | Asyncio background task | `ambient.py` | Evaluates background state triggers and queues spoken alerts | `asyncio`, `calendar_access.py` |
| **Frontend** | Orchestration & State | TypeScript, Web Audio | `frontend/src/main.ts` | State machine, WebSocket management, audio playback | `orb.ts`, `voice.ts`, `ws.ts` |
| **Frontend** | 3D Arc Reactor Orb | Three.js | `frontend/src/orb.ts` | Quantum particle sphere with audio-frequency displacement | `three` |
| **Frontend** | Audio Oscilloscope | HTML5 Canvas | `frontend/src/audioVisualizer.ts`| Real-time frequency and waveform visualizer | Vanilla Canvas 2D |
| **Frontend** | Planetary Connector | TypeScript, postMessage | `frontend/src/gevConnector.ts` | Bridges main UI with God's Eye View 3D Cesium iframe | `window.postMessage` |
| **Frontend** | Tactical HUD | TypeScript, DOM | `frontend/src/hud.ts` | Gyroscopic parallax, system telemetry, diagnostics | Vanilla DOM |
| **Spike** | God's Eye View | CesiumJS, Vite, WebGL | `spike/gods-eye-view` | 3D Earth globe with live flight, satellite, and sensor HUD | `cesium`, `vite` |
| **Desktop** | Transparent Desktop HUD| Swift, AppKit | `desktop-overlay/JarvisOverlay.swift`| Borderless, click-through desktop overlay window | AppKit, WebKit |

### 2.3 External Service Integrations & Boundaries

```mermaid
flowchart LR
    subgraph LocalMachine [Local Host - macOS Darwin]
        direction TB
        Backend[FixO Backend :8340]
        Ollama[Ollama Server :11434]
        OmniRoute[OmniRoute Gateway :20128]
        GEV[God's Eye View :4173]
        Frontend[Vite UI :5173]
        OS[macOS Subsystems: Calendar / Mail / Notes / Spotify]
        Kokoro[Kokoro-82M ONNX Local TTS]
        VAD[Silero VAD / OpenWakeWord ONNX]
        
        Backend <--> Frontend
        Backend <--> GEV
        Backend <--> OS
        Backend <--> Ollama
        Backend <--> Kokoro
        Backend <--> VAD
        Backend <--> OmniRoute
    end

    subgraph CloudAPIs [External Cloud Boundaries]
        Groq[Groq Cloud: Llama 3.3 70B]
        Gemini[Google AI Studio: Gemini 2.5 Flash]
        Nvidia[NVIDIA NIM: Llama 3.2 3B]
        Firecrawl[Firecrawl Web Scraper]
    end

    OmniRoute -->|Round-Robin API Keys| Groq
    OmniRoute -->|Round-Robin API Keys| Gemini
    Backend -->|Direct Fallback| Groq
    Backend -->|Direct Fallback| Gemini
    Backend -->|Fallback Routing| Nvidia
    Backend -->|Deep Scraping| Firecrawl
```

- **Local Execution Boundary**:
  - File system operations, terminal process execution, and SQLite data remain 100% confined to `data/` and active project directories.
  - Apple Mail is strictly read-only: no write or send operations exist in `mail_access.py`.
  - Ollama binds exclusively to IPv4 `127.0.0.1:11434` to prevent `::1` IPv6 connection timeouts in LiteLLM.
- **Cloud Execution Boundary**:
  - User text prompts are sent to Groq or Google Gemini. When `USE_LOCAL_BRAIN=true` is set, all inference shifts to Ollama, enforcing a zero-data-egress airgap.
  - Audio recording and synthesis occur entirely locally: mic audio is parsed in-browser or in-process, and Kokoro or `say` generates speech without external audio streaming APIs.

---

## 3. Complete Directory & Module Blueprint

### 3.1 Annotated Directory Tree (Depth 3)

```
/Users/abrarakhunji/Desktop/Abrar-Portfolio/Jarvis/
├── AGENTS.md                         # Operational rules, persona guidelines, and system constraints
├── CLAUDE.md                         # Project development conventions and architecture brief
├── CONTRIBUTING.md                   # Contribution workflow and PR guidelines
├── LICENSE                           # MIT License
├── Modelfile.gemma                   # Ollama modelfile for Gemma 2B (butler persona)
├── Modelfile.qwen                    # Ollama modelfile for Qwen 2.5 Coder 14B (local coding brain)
├── Modelfile.think                   # Ollama modelfile for Qwen 2.5 14B (deep reasoning brain)
├── PROJECT_CONTEXT.md                # This document: unified technical truth for FixO
├── README.md                         # User-facing installation and quickstart guide
├── SESSION_CONTEXT.md                # Development status and implementation log
├── ab_testing.py                     # A/B evaluation harness for prompt templates
├── actions.py                        # Central system action execution engine (apps, Spotify, terminal)
├── ambient.py                        # Proactive ambient event queue and background daemon
├── applescript.py                    # Hard-timeout, circuit-breaker wrapped AppleScript bridge
├── browser.py                        # Playwright headless browser automation
├── browser_vision.py                 # Live frontmost browser tab DOM, route extraction, screen capture
├── calendar_access.py                # Apple Calendar integration via Swift EventKit and AppleScript
├── conversation.py                   # Multi-turn conversational planning state tracker
├── db.py                             # Centralized SQLite WAL connection manager
├── dispatch_registry.py              # SQLite store for asynchronous background jobs and coding tasks
├── evolution.py                      # Prompt template evolution and failure auto-patcher
├── flights.py                        # Airline flight aggregator and card renderer
├── intent_router.py                  # 3-tier intent classification engine (Regex, Ollama, Cloud)
├── learning.py                       # Usage pattern tracker and project frequency predictor
├── local_models.py                   # Local Ollama model lifecycle and warm-up management
├── mail_access.py                    # Apple Mail integration via AppleScript (Strictly Read-Only)
├── memory.py                         # SQLite FTS5 semantic memory, task, and note management
├── memory_graph.py                   # NetworkX Graph-RAG knowledge graph and chat session storage
├── migrate_db.py                     # Database schema migration and index verification script
├── monitor.py                        # Real-time server log analyzer and conversation metrics monitor
├── notes_access.py                   # Apple Notes integration via AppleScript
├── orchestrator.py                   # Multi-agent plan execution and task lifecycle engine
├── planner.py                        # Task blueprint classifier and YAML specification generator
├── qa.py                             # Automated code verification and lint checking agent
├── requirements.txt                  # Python dependencies manifest
├── screen.py                         # Native macOS screen capture and window inspection
├── server.py                         # Monolithic FastAPI core: WebSocket hub, HTTP routes, HybridBrain
├── skills-lock.json                  # Ingested external skill dependency locks
├── skills_ingest.py                  # External skill ingestion, security auditing, and sandbox runner
├── start.sh                          # Master bash boot script for all processes
├── stt.py                            # Native audio intake: Silero VAD, OpenWakeWord, Swift Ear daemon
├── stt_accuracy.py                   # Phonetic hotword rescoring, learned substitutions, confidence gate
├── stt_wer.py                        # Word Error Rate (WER) benchmarking tool for STT engines
├── suggestions.py                    # Heuristic proactive follow-up suggestion engine
├── templates.py                      # YAML prompt template loader and variable interpolator
├── tracking.py                       # Task execution latency and outcome logger
├── tts.py                            # Neural Kokoro-82M ONNX & say TTS engine with caching and ducking
├── work_mode.py                      # Coding engine runners (OpenCode / Ollama) and session tracker
├── data/                             # Runtime persistence directory (git-ignored)
│   ├── active_session.json           # Currently running Work Mode session metadata
│   ├── jarvis.db                     # Primary SQLite 3 database (WAL mode)
│   ├── knowledge_graph.json          # Serialized NetworkX Graph-RAG snapshot
│   ├── modelfiles/                   # Local Ollama custom build scripts
│   ├── models/                       # ONNX model assets (Kokoro, Silero, openWakeWord)
│   ├── sessions/                     # Per-session stdout/stderr logs and PID markers
│   ├── train_wakeword/               # Wake-word synthetic training datasets
│   └── usage_log.jsonl               # Streaming JSONL query and latency log
├── desktop-overlay/                  # Native macOS transparent HUD overlay
│   ├── JarvisOverlay                 # Compiled Swift overlay binary
│   └── JarvisOverlay.swift           # Native AppKit borderless, click-through window source
├── frontend/                         # Vite + TypeScript + Three.js client application
│   ├── index.html                    # Single-page application root
│   ├── package.json                  # Frontend dependencies and scripts
│   ├── vite.config.ts                # Bundler configuration and proxy rules
│   └── src/
│       ├── activity.ts               # Activity feed drawer and real-time execution log
│       ├── audioVisualizer.ts        # Canvas 2D audio oscilloscope and spectrum visualizer
│       ├── chat.ts                   # Chat drawer, message renderer, and tactical cards
│       ├── clap.ts                   # Web Audio API acoustic triple-clap impulse detector
│       ├── cursor.ts                 # Holographic custom cursor tracking
│       ├── gevConnector.ts           # PostMessage bridge to God's Eye View planetary engine
│       ├── hud.ts                    # Tactical telemetry overlay, clock, and parallax reticles
│       ├── main.ts                   # Master client orchestrator, WebSocket handler, state machine
│       ├── orb.ts                    # Three.js quantum particle orb and audio deformation
│       ├── settings.ts               # Settings drawer: API keys, system status, diagnostics
│       ├── soundFx.ts                # Synthesized Web Audio UI sound effects
│       ├── style.css                 # 49KB custom sci-fi dark glassmorphic stylesheet
│       ├── voice.ts                  # Web Speech API wrapper, audio player, mic PCM streamer
│       └── ws.ts                     # Resilient WebSocket connection manager
├── helpers/                          # Compiled native binaries and automation scripts
│   ├── calendar_helper               # Compiled Swift EventKit binary
│   ├── calendar_helper.swift         # Swift EventKit calendar query source
│   ├── get_events.py                 # Python fallback calendar retrieval script
│   ├── get_events.sh                 # Shell execution wrapper for calendar helper
│   └── get_todays_events.js          # JavaScript for Automation (JXA) calendar fallback
├── spike/                            # Experimental prototypes and sub-applications
│   ├── ear_spike                     # Compiled Swift SpeechAnalyzer daemon binary
│   ├── main.swift                    # Swift SpeechAnalyzer daemon source code
│   └── gods-eye-view/                # Complete CesiumJS 3D planetary tracking web app
│       ├── index.html                # Planetary dashboard root
│       ├── package.json              # GEV dependencies (Cesium, Vite, Lucide)
│       ├── vite.config.js            # GEV Vite bundler configuration
│       └── src/                      # CesiumJS planetary tracking sources
├── templates/                        # Coding blueprints and prompt schemas
│   └── prompts/                      # Task-specific YAML briefs (bug fix, landing page, etc.)
└── tests/                            # Automated test suite (59+ unit/integration tests)
    ├── test_app_actions.py           # Action execution and Spotify tests
    ├── test_classifier.py            # Intent classification tests
    ├── test_hybrid_brain.py          # LiteLLM routing and failover tests
    └── test_work_mode_engines.py     # OpenCode and Ollama workspace tests
```

### 3.2 Module Taxonomy by Domain

```mermaid
graph TD
    subgraph VoicePipeline [Voice & Audio Pipeline]
        V1[frontend/src/voice.ts]
        V2[stt.py - EarDaemon & VAD]
        V3[stt_accuracy.py - Gating & Bias]
        V4[tts.py - Kokoro & Say Engine]
        V5[frontend/src/clap.ts]
    end

    subgraph CognitiveRouting [LLM Routing & Inference]
        R1[intent_router.py - 3-Tier Router]
        R2[server.py - HybridBrain]
        R3[local_models.py - Ollama Lifecycle]
        R4[conversation.py - State Tracker]
    end

    subgraph Automation [Tool Execution & Automation]
        A1[actions.py - Central Dispatcher]
        A2[applescript.py - Circuit Breaker]
        A3[calendar_access.py / mail_access.py / notes_access.py]
        A4[browser_vision.py - Tab & DOM]
        A5[work_mode.py - Coding Workspaces]
    end

    subgraph MemoryState [Persistence & Context Layer]
        M1[db.py - SQLite WAL Engine]
        M2[memory.py - FTS5 Context]
        M3[memory_graph.py - Graph-RAG]
        M4[dispatch_registry.py - Dispatches]
        M5[ambient.py - Proactive Queue]
    end

    subgraph FrontendUI [Frontend & Visual Systems]
        F1[frontend/src/main.ts - Master]
        F2[frontend/src/orb.ts - Three.js Orb]
        F3[frontend/src/hud.ts - Tactical Overlay]
        F4[frontend/src/gevConnector.ts]
        F5[spike/gods-eye-view - 3D Earth]
    end
```

---

## 4. Execution Lifecycle & Runtime Dataflows

### 4.1 Boot & Initialization Lifecycle (`start.sh` -> `server.py`)

```mermaid
sequenceDiagram
    autonumber
    participant SH as start.sh
    participant OR as OmniRoute (:20128)
    participant OL as Ollama (:11434)
    participant GEV as God's Eye View (:4173)
    participant PY as FixO daemon (:8340)
    participant SW as FixONative (Swift)
    participant DB as SQLite (jarvis.db)

    SH->>OR: Check/Launch OmniRoute AI Gateway
    SH->>OL: Check/Launch Ollama Daemon
    SH->>OL: Stop pinned models (Free GPU VRAM)
    SH->>GEV: npm --prefix spike/gods-eye-view run dev
    activate GEV
    GEV->>GEV: Load .env provider keys (Vite middleware brokers /api/*)
    GEV-->>SH: Health check on http://localhost:4173/
    deactivate GEV
    SH->>PY: uvicorn app.main:app --port 8340
    activate PY
    PY->>DB: Open jarvis.db (WAL Mode, synchronous=NORMAL)
    PY->>PY: Load config/gev_contract.json (28 GEV commands)
    PY->>PY: Bind native IPC socket /tmp/fixo_native.sock
    PY-->>SH: Health check returns 200 OK (/api/health)
    deactivate PY
    SH->>SW: swiftc FixONative/Sources/*.swift -> build/FixONative
    activate SW
    SW->>SW: Menu bar item + screen perimeter glow overlay
    SW-->>SH: Ctrl+C trap tears down GEV + daemon + overlay together
```

**Legacy path:** `python server.py --port 8340` still runs the full monolith — action
dispatch, memory, calendar/mail/notes lookups, and ~30 REST routes — and serves
`frontend/dist`. It shares `gev_bridge` with the native daemon, so the globe behaves
identically under both. The Vite UI on :5173 is started manually, not by `start.sh`.

### 4.2 Voice Intake Loop (Audio In)

```mermaid
flowchart TD
    A[Browser Microphone] -->|Option A: Web Speech API| B[Final/Interim Text Transcript]
    A -->|Option B: 16kHz Mono PCM| C[Binary WebSocket Frame]
    
    C -->|Streamed to /ws/voice| D[server.py WebSocket Handler]
    D --> E[Silero VAD ONNX Gate]
    E -->|Speech Detected| F[openWakeWord ONNX Detector hey_fixo_v0.1]
    
    F -->|Wake Word Detected| G[EarDaemon Swift Bridge spike/ear_spike]
    G -->|Raw Text Output| H[stt_accuracy.py Gating Engine]
    
    B -->|Sent as JSON transcript| H
    
    subgraph AccuracyRefinement [STT Accuracy Refinement Layer]
        H --> I[Confidence Gate Filter]
        I --> J[Learned Corrections Lookup speech_corrections]
        J --> K[Phonetic Hotword Rescoring Levenshtein]
    end
    
    K --> L[Refined User Utterance]
    L --> M[intent_router.py]
```

1. **Intake Modes**:
   - **Web Speech API (`webspeech`)**: Default mode. Captures browser-level speech recognition transcripts with continuous listening and sends finalized text frames over WebSocket.
   - **Native PCM Stream (`native`)**: Client-side `AudioWorklet` records raw 16kHz 1-channel PCM audio and streams binary chunks directly over WebSocket.
2. **Server-Side VAD & Wake Word**:
   - `SileroVad` calculates speech probabilities on 512-sample chunks.
   - `WakeWordDetector` feeds speech frames into `hey_fixo_v0.1.onnx` using an activation threshold of `0.5`.
3. **Swift Apple SpeechAnalyzer (`spike/ear_spike`)**:
   - Streams PCM audio into Apple's native speech recognition pipeline via standard input and outputs JSON transcripts over standard output.
4. **Accuracy & Hotword Bias (`stt_accuracy.py`)**:
   - Gating: Rejects empty or low-confidence noise.
   - Correction Map: Intercepts historical misrecognitions recorded in the `speech_corrections` table (e.g., "fix oh" -> "FixO", "open code" -> "OpenCode").
   - Hotword Rescoring: Evaluates phonetic similarity against known project names, system commands, and user contacts.

### 4.3 Cognitive & Routing Flow (`intent_router.py` -> `HybridBrain`)

```mermaid
flowchart TD
    U[Refined Utterance] --> T0{Tier 0: Fast Regex / Keywords}
    
    T0 -->|Deterministic Action Match| DA[Direct Action Payload: Spotify, Sleep, Apps, GEV]
    T0 -->|No Direct Match| T1{Tier 1: Local Ollama llama3.1:8b}
    
    T1 -->|Confident Local Classification| IC[Structured Intent Dict]
    T1 -->|Ollama Offline or Timeout| T2[Tier 2: Cloud HybridBrain]
    
    IC -->|Needs Full Conversational Synthesis| T2
    IC -->|Direct Executable Action| EA[Execute Action via actions.py]
    
    subgraph HybridBrainRouting [HybridBrain Multi-Tier Orchestrator]
        T2 --> HB[HybridBrain.generate_response]
        HB --> MC[Memory Context Injection: FTS5 + Graph]
        MC --> PR{Provider Selection}
        PR -->|Primary Voice Brain| GROQ["Groq Cloud: Llama 3.3 70B (TTFT < 350ms)"]
        PR -->|Vision / Complex Reasoning| GEMINI["Google AI Studio: Gemini 2.5 Flash"]
        PR -->|Analytical Fallback| NVIDIA["NVIDIA NIM: Llama 3.2 3B"]
        PR -->|Airgap / Offline Mode| OLLAMA["Local Ollama: Gemma 2B / Qwen 14B"]
        
        GROQ -->|429 RateLimit or Timeout| GEMINI
        GEMINI -->|Failure| NVIDIA
        NVIDIA -->|Failure| OLLAMA
    end

    HB --> RESP[Raw Assistant Output]
    RESP --> AP{Action Tag Present?}
    AP -->|Yes: [ACTION:XYZ]| EX[Parse & Dispatch Action]
    AP -->|No| TTS[Pass Clean Text to Voice Output Loop]
    EX --> TTS
```

### 4.4 Tool & Action Dispatch Flow

When an action tag (`[ACTION:NAME] target`) or an intent payload is extracted:
1. `actions.py` receives the action name and parameter string.
2. The action is routed to the corresponding subsystem controller:
   - **Spotify**: Controlled via AppleScript (`tell application "Spotify"...`).
   - **macOS Applications**: Resolved through `APP_ALIASES` and launched via `open -a` or AppleScript.
   - **Browser Vision**: Injects JavaScript into the active browser tab via OSA Apple Events to scrape URLs or route summaries.
   - **Work Mode**: Spawns terminal sessions running `opencode` or `ollama`.
3. Circuit breaker protection in `applescript.py` wraps `osascript` execution with a 5-second hard timeout to prevent hangs.
4. Execution results are serialized into chat event cards (`chat_event`) and pushed to the client WebSocket for display in the chat drawer.
5. **God's Eye View actions bypass `actions.py`.** `gev_owns(action)` routes any of the 28 contract names through `gev_bridge.GevBridge.dispatch`, which validates against `config/gev_contract.json`, sends one `gev_command` frame, and awaits the host's `gev_result` before speaking. Tier 0 (`gev_bridge.fast_intent`) is consulted at section 3.5 of `detect_action_fast` — above the flights, maps and app rules whose vocabulary the globe shares — and self-gates on a globe word or an open viewport. See `GEV.md`.

### 4.5 Voice Output Loop (Audio Out)

```mermaid
sequenceDiagram
    autonumber
    participant HB as HybridBrain
    participant TTS as tts.py (TTS Controller)
    participant CACHE as SQLite (tts_cache)
    participant SPOT as Spotify (AppleScript)
    participant KOKO as Kokoro-82M ONNX
    participant SAY as macOS /usr/bin/say
    participant WS as WebSocket (/ws/voice)
    participant CLI as Browser Client (AudioPlayer)

    HB->>TTS: Emit synthesized response text
    TTS->>TTS: Sanitize text (strip markdown, action tags, emojis)
    TTS->>TTS: Chunk text into sentence segments
    TTS->>SPOT: Duck Spotify volume (50% reduction)
    
    loop For each sentence chunk
        TTS->>CACHE: Lookup MD5/phrase in tts_cache
        alt Cache Hit
            CACHE-->>TTS: Return cached WAV binary
        else Cache Miss
            alt Kokoro Engine Available & Healthy
                TTS->>KOKO: Synthesize raw float32 audio via ONNX
                KOKO-->>TTS: Audio waveform (24kHz mono)
            else Kokoro Error / Tripped Breaker
                TTS->>SAY: Exec /usr/bin/say -o chunk.aiff
                TTS->>TTS: Convert AIFF to 22.05kHz WAV via afconvert / ffmpeg
                SAY-->>TTS: Audio bytes
            end
            TTS->>CACHE: Store synthesized WAV binary in tts_cache
        end
        TTS->>WS: Send JSON: {type: "audio", data: base64, stream: true}
        WS->>CLI: Enqueue audio chunk in AudioPlayer
        CLI->>CLI: Decode audio & update Three.js Orb amplitude
    end
    
    TTS->>WS: Send JSON: {type: "stream_end"}
    CLI->>SPOT: Restore original Spotify volume upon playback end
```

#### Barge-In Interruption Handling:
If the user speaks while `currentState === "speaking"`:
1. Client microphone worklet or speech recognition detects incoming speech energy.
2. Client sends `{type: "barge_in"}` over WebSocket.
3. Client immediately calls `audioPlayer.stop()` to purge the playback queue.
4. Server cancels ongoing sentence generation tasks and drops pending audio chunks.
5. Server resets speech synthesis state and immediately transitions to `listening`.

---

## 5. Tooling & Action Execution Engine

### 5.1 Comprehensive Tool & Action Catalog

Every action tag supported by FixO is cataloged below with its invocation mechanism and safety boundaries:

| Action Name | Tag Syntax | Invocation Mechanism | Supported Parameters | Safety Constraints & Boundaries |
| :--- | :--- | :--- | :--- | :--- |
| **Open App** | `[ACTION:OPEN] app_name` | AppleScript / `open -a` | Application name or alias (e.g. `slack`, `code`, `terminal`) | Restricted to apps installed in `/Applications` or `/System/Applications`. Resolves aliases via `APP_ALIASES`. |
| **Close App** | `[ACTION:CLOSE] app_name` | AppleScript `tell application "..." to quit` | Application name or alias | Graceful quit attempt; falls back to `killall` if hung. |
| **Spotify Play** | `[ACTION:SPOTIFY] play` | AppleScript `tell application "Spotify" to play` | None | Spotify must be running or allowed to launch. |
| **Spotify Pause** | `[ACTION:SPOTIFY] pause` | AppleScript `tell application "Spotify" to pause` | None | None. |
| **Spotify Next** | `[ACTION:SPOTIFY] next` | AppleScript `tell application "Spotify" to next track` | None | None. |
| **Spotify Search**| `[ACTION:SPOTIFY_SEARCH] query` | AppleScript `open location "spotify:search:..."` | Search term, artist, or song title | Plays first top search result. |
| **Calendar Read**| `[ACTION:CALENDAR] read` | Swift `calendar_helper` or AppleScript | Optional date filter (e.g. `today`, `tomorrow`) | Read-only. Requires macOS Calendar permissions. |
| **Calendar Event**| `[ACTION:CALENDAR_EVENT] title \|\|\| start_time` | AppleScript `tell application "Calendar"...` | Event title and ISO start/end datetime | Prompts for macOS Calendar authorization. |
| **Mail Read** | `[ACTION:MAIL] unread` | AppleScript `tell application "Mail"...` | `unread`, `search <term>`, `summarize <id>` | **Strictly Read-Only**. Mail cannot be sent, drafted, or deleted. |
| **Notes Read** | `[ACTION:NOTES] read` | AppleScript `tell application "Notes"...` | Note search title or folder | Read-only access to existing notes. |
| **Notes Write**| `[ACTION:NOTES] create \|\|\| body` | AppleScript `make new note...` | Note title and body text | Appends to default Apple Notes account. |
| **Terminal Exec**| `[ACTION:TERMINAL] command` | AppleScript `tell application "Terminal" to do script...` | Shell command string | Opens in a dedicated visible Terminal window with a 10-second timeout. |
| **Work Mode** | `[ACTION:BUILD] project_name \|\|\| brief` | Shell execution wrapper via `work_mode.py` | Project name, task prompt, optional tech stack | Injects requirements brief into `opencode` or `ollama`. Tracks PID in `data/sessions/`. |
| **Stop Work** | `[ACTION:STOP]` | Process kill via PID in `data/active_session.json` | None | Gracefully terminates the running coding engine process. |
| **Maps Route** | `[ACTION:MAPS] origin to destination` | AppleScript DOM query or Google Maps URL open | Origin address, destination address | Scrapes driving time, distance, and traffic congestion. |
| **Browse Web** | `[ACTION:BROWSE] url` | Playwright or AppleScript frontmost browser open | Target URL or search query | Headless or active tab navigation. |
| **Research** | `[ACTION:RESEARCH] query` | Firecrawl API or Playwright scraper | Research topic query | Fetches clean markdown; synthesizes summary card. |
| **Flight Search**| `[ACTION:FLIGHTS] origin to destination` | In-process flight aggregator (`flights.py`) | Route cities and dates | Curated regional schedules; outputs structured flight card. |
| **GEV Fly** | `[ACTION:GEV_FLY] location` | WebSocket -> GEV iframe postMessage | City, coordinates, or landmark | Flies Cesium 3D camera to location. |
| **GEV Track** | `[ACTION:GEV_TRACK] target_id \|\|\| type`| WebSocket -> GEV iframe postMessage | Flight number (`UAL123`) or satellite (`ISS`) | Locks and tracks entity trajectory. |
| **GEV Sensor** | `[ACTION:GEV_SENSOR] mode` | WebSocket -> GEV iframe postMessage | `flir`, `nvg`, `surveillance`, `noir`, `normal` | Activates tactical post-processing shader. |
| **GEV View** | `[ACTION:GEV_VIEW] mode` | WebSocket -> GEV iframe postMessage | `globe`, `core`, `pip` | Toggles UI viewport layout. |
| **GEV Reset** | `[ACTION:GEV_RESET]` | WebSocket -> GEV iframe postMessage | None | Resets planetary camera to orbital view. |
| **GEV Layer** | `[ACTION:GEV_LAYER] layer \|\|\| state` | WebSocket -> GEV iframe postMessage | `flights`, `satellites`, `earthquakes`, `weather` | Toggles real-time data ingestion layers. |

### 5.2 Circuit Breaker Implementation (`applescript.py`)
To prevent unhandled system hangs when macOS permission dialogs appear or an application becomes unresponsive:
```python
class AppleScriptBreaker:
    def __init__(self, failure_threshold: int = 3, reset_timeout: float = 30.0):
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self.failure_count = 0
        self.state = "CLOSED"  # CLOSED, OPEN, HALF-OPEN
        self.last_state_change = time.time()
```
- **Execution Rules**: Every `osascript` call is executed asynchronously with `asyncio.wait_for(..., timeout=5.0)`.
- **Trip Condition**: If 3 consecutive AppleScript executions time out or return exit code errors, the breaker flips to `OPEN`. All subsequent calls immediately fail fast with a cached error response, preventing backend thread starvation.
- **Self-Healing**: After 30 seconds, the breaker enters `HALF-OPEN` and permits a single test execution to verify system recovery.

### 5.3 Work Mode Session Lifecycle Tracking
Coding sessions launched via `work_mode.py` are wrapped using a shell tracking harness:
```bash
# Injected shell lifecycle wrapper
echo $$ > data/sessions/{session_id}.pid
(
  while kill -0 $$ 2>/dev/null; do
    echo $(date +%s) > data/sessions/{session_id}.heartbeat
    sleep 2
  done
) &
HEARTBEAT_PID=$!
{actual_command}
EXIT_CODE=$?
echo $EXIT_CODE > data/sessions/{session_id}.exit
kill $HEARTBEAT_PID 2>/dev/null
```
- **Tracking**: The backend monitors the `.heartbeat` file. If the heartbeat is stale (> 6 seconds), the session is marked dead.
- **Log Streaming**: Session stdout and stderr are continuously piped to `data/sessions/{session_id}.log` and indexed in the `dispatches` table.

---

## 6. Memory, State & Context Management

### 6.1 Database Schema Reference (`data/jarvis.db`)

All persistent data is stored in a single SQLite 3 database (`data/jarvis.db`) operating in Write-Ahead Logging (WAL) mode with `PRAGMA synchronous = NORMAL`.

```mermaid
erDiagram
    chat_sessions ||--o{ chat_messages : contains
    plans ||--o{ plan_tasks : contains
    skills ||--o{ plan_tasks : utilizes
    graph_entities ||--o{ graph_relations : originates
    graph_entities ||--o{ graph_relations : targets

    memories {
        INTEGER id PK
        TEXT type
        TEXT content
        TEXT source
        INTEGER importance
        REAL created_at
        REAL last_accessed
        INTEGER access_count
    }

    tasks {
        INTEGER id PK
        TEXT title
        TEXT description
        TEXT priority
        TEXT status
        TEXT due_date
        TEXT due_time
        TEXT project
        TEXT tags
        TEXT notes
        REAL created_at
        REAL completed_at
    }

    notes {
        INTEGER id PK
        TEXT title
        TEXT content
        TEXT topic
        TEXT tags
        REAL created_at
        REAL updated_at
    }

    dispatches {
        INTEGER id PK
        TEXT project_name
        TEXT project_path
        TEXT original_prompt
        TEXT refined_prompt
        TEXT status
        TEXT claude_response
        TEXT summary
        REAL created_at
        REAL updated_at
        REAL completed_at
    }

    tts_cache {
        TEXT phrase PK
        BLOB audio
        TEXT engine
        INTEGER hits
        REAL created_at
    }

    speech_corrections {
        INTEGER id PK
        TEXT wrong UK
        TEXT right
        INTEGER is_token
        INTEGER count
        REAL updated_at
    }
```

#### Table Definitions:

1. **`memories`**: Stores atomic facts, preferences, project details, and user decisions.
   - `id INTEGER PRIMARY KEY AUTOINCREMENT`
   - `type TEXT NOT NULL`: `'fact'`, `'preference'`, `'project'`, `'person'`, `'decision'`
   - `content TEXT NOT NULL`: Memory content string
   - `source TEXT DEFAULT ''`: Originating context or conversation
   - `importance INTEGER DEFAULT 5`: Weighting from 1 to 10
   - `created_at REAL NOT NULL`, `last_accessed REAL`, `access_count INTEGER DEFAULT 0`
   - *FTS Virtual Table*: `memory_fts USING fts5(content, type, source, content='memories', content_rowid='id')`

2. **`tasks`**: Actionable user tasks and reminders.
   - `id INTEGER PRIMARY KEY AUTOINCREMENT`
   - `title TEXT NOT NULL`, `description TEXT DEFAULT ''`
   - `priority TEXT DEFAULT 'medium'`: `'high'`, `'medium'`, `'low'`
   - `status TEXT DEFAULT 'open'`: `'open'`, `'in_progress'`, `'done'`, `'cancelled'`
   - `due_date TEXT`, `due_time TEXT`, `project TEXT DEFAULT ''`, `tags TEXT DEFAULT '[]'`, `notes TEXT DEFAULT ''`
   - `created_at REAL NOT NULL`, `completed_at REAL`
   - *FTS Virtual Table*: `task_fts USING fts5(title, description, project, notes, content='tasks', content_rowid='id')`

3. **`notes`**: Internal user scratchpads and documentation.
   - `id INTEGER PRIMARY KEY AUTOINCREMENT`
   - `title TEXT DEFAULT ''`, `content TEXT NOT NULL`, `topic TEXT DEFAULT ''`, `tags TEXT DEFAULT '[]'`
   - `created_at REAL NOT NULL`, `updated_at REAL`
   - *FTS Virtual Table*: `note_fts USING fts5(title, content, topic, content='notes', content_rowid='id')`

4. **`dispatches`**: Records long-running Work Mode software engineering tasks.
   - `id INTEGER PRIMARY KEY AUTOINCREMENT`
   - `project_name TEXT NOT NULL`, `project_path TEXT NOT NULL`, `original_prompt TEXT NOT NULL`, `refined_prompt TEXT DEFAULT ''`
   - `status TEXT DEFAULT 'pending'`: `'pending'`, `'running'`, `'completed'`, `'failed'`
   - `claude_response TEXT DEFAULT ''`, `summary TEXT DEFAULT ''`
   - `created_at REAL NOT NULL`, `updated_at REAL NOT NULL`, `completed_at REAL`
   - *Indexes*: `idx_dispatch_status`, `idx_dispatch_updated`

5. **`chat_sessions` & `chat_messages`**: Persistent conversational history.
   - `chat_sessions`: `id TEXT PRIMARY KEY`, `title TEXT NOT NULL`, `created_at REAL NOT NULL`, `updated_at REAL NOT NULL`, `summary TEXT DEFAULT ''`
   - `chat_messages`: `id TEXT PRIMARY KEY`, `session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE`, `role TEXT NOT NULL`, `text TEXT NOT NULL`, `action_json TEXT DEFAULT ''`, `model TEXT DEFAULT ''`, `latency_ms REAL DEFAULT 0`, `timestamp TEXT NOT NULL`, `created_at REAL NOT NULL`
   - *Indexes*: `idx_messages_session`, `idx_messages_created`

6. **`plans` & `plan_tasks`**: Multi-agent task planning and execution state.
   - `plans`: `id INTEGER PRIMARY KEY AUTOINCREMENT`, `goal TEXT NOT NULL`, `status TEXT DEFAULT 'draft'`, `cancellation_reason TEXT DEFAULT ''`, `created_at REAL NOT NULL`, `updated_at REAL NOT NULL`
   - `plan_tasks`: `id INTEGER PRIMARY KEY AUTOINCREMENT`, `plan_id INTEGER NOT NULL REFERENCES plans(id) ON DELETE CASCADE`, `sequence_index INTEGER NOT NULL`, `description TEXT NOT NULL`, `agent_type TEXT NOT NULL`, `skill_id INTEGER REFERENCES skills(id)`, `depends_on TEXT DEFAULT '[]'`, `status TEXT DEFAULT 'pending'`, `result TEXT DEFAULT '{}'`, `qa_verdict TEXT DEFAULT ''`, `qa_reason TEXT DEFAULT ''`, `qa_model TEXT DEFAULT ''`, `executor_model TEXT DEFAULT ''`, `retry_count INTEGER DEFAULT 0`, `max_retries INTEGER DEFAULT 2`, `created_at REAL NOT NULL`, `updated_at REAL NOT NULL`

7. **`skills`**: Ingested and sandboxed agent skills.
   - `id INTEGER PRIMARY KEY AUTOINCREMENT`, `name TEXT UNIQUE NOT NULL`, `source TEXT DEFAULT 'skills.sh'`, `version TEXT DEFAULT '1.0.0'`, `description TEXT DEFAULT ''`, `agent_type_scope TEXT DEFAULT 'skill_task'`, `local_path TEXT DEFAULT ''`, `content_hash TEXT DEFAULT ''`, `status TEXT DEFAULT 'pending_review'`, `has_scripts INTEGER DEFAULT 0`, `audit_notes TEXT DEFAULT ''`, `installed_at REAL NOT NULL`, `reviewed_at REAL`

8. **`tts_cache`**: Synthesized binary WAV audio cache.
   - `phrase TEXT PRIMARY KEY`: Normalized, lowercased sentence text
   - `audio BLOB NOT NULL`: 24kHz / 22.05kHz clean WAV binary bytes
   - `engine TEXT NOT NULL`: `'kokoro'` or `'say'`
   - `hits INTEGER NOT NULL DEFAULT 0`: Cache hit count
   - `created_at REAL NOT NULL`

9. **`speech_corrections`**: Learned phonetic and STT substitutions.
   - `id INTEGER PRIMARY KEY AUTOINCREMENT`
   - `wrong TEXT NOT NULL UNIQUE`: Recognized incorrect string
   - `right TEXT NOT NULL`: Target correction string
   - `is_token INTEGER NOT NULL DEFAULT 1`, `count INTEGER NOT NULL DEFAULT 1`, `updated_at REAL NOT NULL`

10. **`intent_log` & `intent_examples`**: Routing analytics and few-shot examples for Tier 1 Ollama classifier.

### 6.2 Context Assembly Pipeline
Before each conversational LLM generation, `build_memory_context()` in `memory.py` executes:
1. **FTS5 Semantic Recall**: Queries `memory_fts` using the user's current utterance keywords to retrieve up to 5 relevant memory records.
2. **Preference Injection**: Selects high-importance user preferences (`importance >= 8`).
3. **Active Task Summary**: Ingests open high-priority tasks (`status = 'open' AND priority = 'high'`).
4. **Knowledge Graph Expansion**: Queries `memory_graph.py` to retrieve immediate entity neighbors connected to identified entities.
5. **System Prompt Synthesis**: Assembles context into an ephemeral system prompt header, keeping total memory injection strictly under 600 tokens.

---

## 7. Configuration, Environment & Model Routing Matrix

### 7.1 Environment Variables (`.env`)

| Variable Name | Status | Default Value | Fallback Behavior if Unset | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `GROQ_API_KEY` | **Required** (Cloud) | `""` | Bypasses Groq; falls back to Gemini or local brain | API key for high-speed conversational LLM generation |
| `GEMINI_API_KEY` | **Required** (Cloud) | `""` | Bypasses Gemini; falls back to NVIDIA or local brain | API key for reasoning, persona grounding, and vision |
| `NVIDIA_API_KEY` | Optional | `""` | Disables NVIDIA NIM fallback routing | API key for secondary analytical reasoning |
| `FIRECRAWL_API_KEY` | Optional | `""` | Falls back to Playwright headless web scraping | API key for Firecrawl clean web markdown extraction |
| `USER_NAME` | Optional | `"sir"` | Defaults to British butler address (`"sir"`) | Custom name used by FixO to address the user |
| `USE_LOCAL_BRAIN` | Optional | `"false"` | Uses cloud APIs (Groq + Gemini) | Forces 100% of LLM inference to local Ollama |
| `OLLAMA_HOST` | Optional | `"http://127.0.0.1:11434"` | Uses local IPv4 Ollama instance | URL of the local or remote Ollama server |
| `DEFAULT_CHAT_MODEL` | Optional | `"groq/llama-3.3-70b-versatile"` | Internal LiteLLM default | Model identifier for primary conversational responses |
| `FALLBACK_CHAT_MODEL`| Optional | `"gemini/gemini-2.5-flash"` | Internal LiteLLM default | Model identifier when primary brain fails |
| `VISION_MODEL` | Optional | `"gemini/gemini-2.5-flash"` | Vision actions disabled | Model identifier for image/screenshot inspection |
| `OPENCODE_MODEL` | Optional | `"openai/gpt-5.1-codex-mini"` | OpenCode CLI default | Model override for OpenCode Work Mode sessions |
| `OLLAMA_MODEL` | Optional | `"qwen2.5-coder:14b"` | Falls back to `llama3.1:8b` | Model override for local Ollama coding sessions |
| `CALENDAR_ACCOUNTS` | Optional | `""` | Reads all authorized macOS calendars | Comma-separated email accounts to filter in Calendar |
| `KOKORO_VOICE` | Optional | `"bm_lewis"` | Uses default British butler voice (`"bm_lewis"`)| Kokoro-82M ONNX voice identifier |

### 7.2 Model Routing Matrix

| Engine / Role | Primary Model Identifier | Fallback Model Identifier | Routing Trigger Condition | Latency / Resource Profile |
| :--- | :--- | :--- | :--- | :--- |
| **Fast Conversational** | `groq/llama-3.3-70b-versatile` | `gemini/gemini-2.5-flash` | General voice queries without images | TTFT: ~280ms, Cloud token usage |
| **Soul / Reasoning** | `gemini/gemini-2.5-flash` | `nvidia_nim/meta/llama-3.2-3b-instruct` | Complex explanations, persona recovery | TTFT: ~650ms, Cloud token usage |
| **Multimodal Vision** | `gemini/gemini-2.5-flash` | None (Fails with notification) | User asks about screen, tab, or image | TTFT: ~900ms, Ingests base64 image |
| **Tier 1 Intent Classifier**| `ollama/llama3.1:8b` | Tier 2 Cloud HybridBrain | Short text intent classification | TTFT: ~120ms, Local Metal GPU |
| **Local Offline Brain** | `ollama/jarvis-gemma` (Gemma 2B) | `ollama/qwen2.5-coder:7b` | `USE_LOCAL_BRAIN=true` | TTFT: ~210ms, Local Metal GPU |
| **Cloud Coding Engine** | `openai/gpt-5.1-codex-mini` | None (Terminal logs failure) | Work Mode via `OpenCodeEngine` | Long-running asynchronous execution |
| **Local Coding Engine** | `ollama/qwen2.5-coder:14b` | `ollama/qwen2.5-coder:7b` | Work Mode via `OllamaEngine` | High local GPU/RAM consumption |

### 7.3 Hardcoded System Constraints & Guards
1. **Ollama IPv4 Binding**: Code explicitly connects to `127.0.0.1` rather than `localhost` because macOS resolves `localhost` to `::1` (IPv6) by default, causing 2-second connection delays in Python `urllib3`/`httpx`.
2. **Audio Buffer Constraints**: Audio playback buffers in the browser must remain $\ge 512$ bytes to prevent audio crackling in the Web Audio API context.
3. **Say Subprocess Isolation**: macOS `say` must output to an AIFF temporary file on disk rather than streaming stdout, because `/usr/bin/say` does not support streaming raw PCM to standard output on macOS.

---

## 8. Interfaces, Protocols & IPC Specifications

### 8.1 WebSocket Message Protocol (`/ws/voice`)

The WebSocket endpoint operates full-duplex on `/ws/voice`. It ingests JSON events or binary audio frames and outputs JSON event messages and binary audio streams.

```mermaid
classDiagram
    class InboundMessages {
        +transcript(text: string, isFinal: boolean)
        +wake(source: string)
        +sleep()
        +barge_in()
        +playback_state(playing: boolean)
        +binary PCM 16kHz audio
    }
    class OutboundMessages {
        +audio(data: base64, stream: boolean, text: string)
        +stream_end(text: string)
        +barge_in()
        +status(state: string, text: string)
        +stt_mode(mode: string, reason: string)
        +stt_partial(text: string)
        +gev_command(id: string, action: string, args: object)
        +gev_viewport(mode: string)
        +gev_suggestions(suggestions: object[], camera: object, tracked: object)
        +chat_event(message: object)
        +task_spawned(task_id: string)
        +task_complete(task_id: string)
    }
```

#### Inbound JSON Message Schemas (Client -> Server):
- **User Transcript**:
  ```json
  { "type": "transcript", "text": "What is on my calendar today?", "isFinal": true }
  ```
- **Wake Trigger**:
  ```json
  { "type": "wake", "source": "voice" } // source: "voice", "clap", "server"
  ```
- **Sleep Trigger**:
  ```json
  { "type": "sleep" }
  ```
- **Barge-In Interrupt**:
  ```json
  { "type": "barge_in" }
  ```
- **Playback State Report**:
  ```json
  { "type": "playback_state", "playing": true }
  ```

#### Outbound JSON Message Schemas (Server -> Client):
- **Audio Stream Chunk**:
  ```json
  {
    "type": "audio",
    "data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEA...",
    "stream": true,
    "text": "You have three events scheduled today, sir."
  }
  ```
- **Stream Complete**:
  ```json
  { "type": "stream_end", "text": "You have three events scheduled today, sir." }
  ```
- **System State Notification**:
  ```json
  { "type": "status", "state": "thinking", "text": "PROCESSING // NEURAL SYNAPSE ACTIVE" }
  ```
- **STT Mode Switch**:
  ```json
  { "type": "stt_mode", "mode": "native", "reason": "Native Ear daemon active" }
  ```
- **Barge-In Interrupt** (also sent **server -> client**, meaning "stop playing, the user is talking": the client stops its own playback and reports `playback_state: false`. Same frame name in both directions, as `server.py` has always done):
  ```json
  { "type": "barge_in" }
  ```
- **God's Eye View Command** (server -> host; `action`/`args` come straight from `config/gev_contract.json`, validated by `gev_bridge` before they are ever sent):
  ```json
  { "type": "gev_command", "id": "cmd_1790538293749_89d840", "action": "fly_to_location", "args": { "query": "Tokyo" } }
  { "type": "gev_command", "id": "cmd_...", "action": "track_entity", "args": { "query": "ISS", "layerId": "satellites" } }
  { "type": "gev_command", "id": "cmd_...", "action": "set_visual_style", "args": { "style": "thermal" } }
  { "type": "gev_command", "id": "cmd_...", "action": "set_layer_visibility", "args": { "layerId": "flights", "enabled": true } }
  ```
- **God's Eye View Viewport** (server -> host; presentation is host chrome, never a GEV command. `host` names the receiver that should display the globe, so a browser tab defers to the native window instead of mounting a second one):
  ```json
  { "type": "gev_viewport", "mode": "globe", "host": "self" }
  ```
- **God's Eye View chip result** (server -> the surface that tapped, and to the host; without it a dimmed button looks identical whether the globe obeyed or refused):
  ```json
  { "type": "gev_invoke_result", "action": "set_layer_visibility", "ok": false, "error": "Could not enable the requested layer" }
  ```
- **FixO listens** (host -> server: opens the native microphone for a window of seconds. `mode: "push_to_talk"` skips the wake gate; an always-open ear sends `mode: "wake"` instead):
  ```json
  { "type": "fixo_listen", "mode": "push_to_talk", "seconds": 8 }
  ```
- **God's Eye View Suggestions** (server -> host; generated from live engine state and re-checked against the contract, so every item is executable):
  ```json
  { "type": "gev_suggestions", "suggestions": [ { "label": "Show the satellites", "action": "set_layer_visibility", "args": { "layerId": "satellites", "enabled": true } } ], "camera": {}, "tracked": null }
  ```
- **Host -> server frames** (`gev_result` correlates to a `gev_command` id and is what lets FixO report failure instead of promising success; `gev_suggest` and `gev_invoke` are emitted when the viewport opens or a suggestion chip is tapped; the last three are the continuous state stream that `GevStateCache` reduces into the system prompt, so FixO knows what it is looking at without a round trip):
  ```json
  { "type": "gev_result", "id": "cmd_...", "ok": true, "result": { "label": "Dubai" } }
  { "type": "gev_result", "id": "cmd_...", "ok": false, "error": "Nothing matched \"XX999\"" }
  { "type": "gev_suggest" }
  { "type": "gev_invoke", "action": "zoom_to_globe", "args": {} }
  { "type": "gev_host_listen", "client": "native" }
  { "type": "gev_host_release" }
  { "type": "gev_telemetry", "camera": { "lat": 25.2, "lon": 55.27, "altitude": 900000 }, "tracked": null }
  { "type": "fixo_listen", "mode": "push_to_talk", "seconds": 8 }
  { "type": "gev_tracked_change", "tracked": { "id": "BAW123", "name": "BAW123" } }
  { "type": "gev_ready" }
  ```
  The old `{ "type": "gev_action", ... }` frame is gone: it carried hand-mapped verbs
  (`track_aircraft`, `set_style`) that God's Eye View does not implement, and nothing
  ever read the reply. See `GEV.md`.
- **Chat Feed Event**:
  ```json
  {
    "type": "chat_event",
    "message": {
      "id": "fixo_1711200000_abcd",
      "role": "fixo",
      "text": "Opening Spotify now, sir.",
      "timestamp": "14:20:00",
      "card": { "type": "spotify", "action": "play" }
    }
  }
  ```

### 8.2 REST API Specification

| Endpoint | Method | Request Payload | Response Schema | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `/api/health` | GET | None | `{"status": "ok", "providers": {...}, "db": "ok"}` | System liveness probe and provider readiness |
| `/api/intent/stats`| GET | None | `{"tier0_hits": int, "tier1_hits": int, "tier2_hits": int, "accuracy": float}`| Intent classifier routing metrics |
| `/api/tts-test` | GET | Query: `?text=...&engine=...` | `{"latency_ms": float, "engine": str, "bytes": int}` | Verifies TTS synthesis speed and engine health |
| `/api/usage` | GET | None | `{"patterns": [...], "task_logs": [...]}` | Ingests usage frequencies and common actions |
| `/api/tasks` | GET | Query: `?status=...&priority=...`| `[{"id": int, "title": str, "status": str, ...}]` | Lists tasks stored in SQLite |
| `/api/tasks` | POST | `{"title": str, "priority": str, "due_date": str}` | `{"id": int, "status": "created"}` | Creates a new task |
| `/api/tasks/{id}` | DELETE| None | `{"id": int, "status": "deleted"}` | Deletes or cancels a task |
| `/api/skills` | GET | None | `[{"id": int, "name": str, "status": str, ...}]` | Lists registered agent skills |
| `/api/skills/ingest`| POST | `{"source": str, "name": str}` | `{"skill_id": int, "status": "pending_review"}`| Ingests external skill for audit |
| `/api/skills/{id}/approve`| POST | None | `{"skill_id": int, "status": "active"}` | Approves audited skill for execution |
| `/api/plans` | GET | None | `[{"id": int, "goal": str, "status": str, ...}]` | Lists multi-agent execution plans |
| `/api/plans/create`| POST | `{"goal": str, "context": dict}` | `{"plan_id": int, "tasks": [...]}` | Generates autonomous multi-step plan |
| `/api/plans/{id}/start`| POST | None | `{"plan_id": int, "status": "running"}` | Dispatches plan tasks to agent swarm |
| `/api/plans/{id}/cancel`| POST | `{"reason": str}` | `{"plan_id": int, "status": "cancelled"}` | Halts active plan execution |
| `/api/settings/keys`| POST | `{"groq_key": str, "gemini_key": str, ...}` | `{"status": "updated"}` | Securely persists API keys to `.env` |
| `/api/settings/status`| GET| None | `{"system": {...}, "bridges": {...}, "models": {...}}` | Comprehensive hardware, bridge, and model telemetry |
| `/api/system/activity`| GET| None | `{"cpu": float, "memory": float, "sessions": [...]}` | Live active Work Mode sessions and system load |
| `/api/chat/history`| GET | Query: `?session_id=...` | `[{"role": str, "text": str, "timestamp": str}]` | Retrieves conversation history |
| `/api/chat/send` | POST | `{"text": str, "session_id": str}` | `{"text": str, "action": dict, "latency_ms": float}`| Headless REST interaction endpoint |
| `/api/restart` | POST | None | `{"status": "restarting"}` | Triggers graceful backend server reboot |
| `/api/fix-self` | POST | None | `{"status": "repairing", "log": str}` | Initiates autonomous self-diagnostic and git repair |

### 8.3 Subprocess IPC Interfaces

1. **Native Ear Daemon (`spike/ear_spike`)**:
   - **Mechanism**: In-process standard I/O pipe (`subprocess.Popen`).
   - **Input Protocol**: 16,000Hz, 16-bit, single-channel signed little-endian raw PCM streamed continuously to `stdin`.
   - **Output Protocol**: Line-delimited JSON messages written to `stdout`:
     ```json
     {"type": "transcript", "text": "hey fixo", "confidence": 0.94, "is_final": true}
     ```
2. **macOS AppleScript Bridge (`applescript.py`)**:
   - **Mechanism**: Spawns `/usr/bin/osascript -e "{script}"`.
   - **Safety Boundary**: Wrapped with a 5-second asynchronous timeout and execution circuit breaker to isolate system crashes.
3. **Work Mode Terminal Lifecycle Wrapper (`work_mode.py`)**:
   - **Mechanism**: Injects background tracking subshells into Terminal windows.
   - **Heartbeat Protocol**: Background loop writes epoch timestamp to `data/sessions/{id}.heartbeat` every 2 seconds.
   - **Exit Trap**: Traps process completion and writes return code to `data/sessions/{id}.exit`.

---

## 9. Known Technical Debt, Vulnerabilities & Operational Risks

### 9.1 Architectural Anti-Patterns Identified

1. **Monolithic `server.py` File Structure**:
   - **Issue**: `server.py` is over 5,700 lines long, combining HTTP route declarations, WebSocket event handling, LLM router logic (`HybridBrain`), in-memory queues, and UI payload formatters.
   - **Risk**: High coupling makes unit testing difficult and increases merge conflict probability.
   - **Recommendation**: Factor out WebSocket handlers into `routers/websocket.py`, REST endpoints into `routers/api.py`, and cognitive routing into `core/hybrid_brain.py`.

2. **Dual Database Fragmentation (Historical Debt)**:
   - **Issue**: While `memory.py` and `memory_graph.py` write to `data/jarvis.db`, legacy modules (`learning.py`, `tracking.py`, `evolution.py`) previously contained fallback references to the legacy root database.
   - **Risk**: Database operations can fail or write metrics into disconnected database files if legacy scripts are triggered directly.
   - **Status**: `db.py` was introduced to unify connections to `data/jarvis.db`, but legacy scripts must be permanently refactored to consume `db.py`.

3. **Global Mutable State in `tts.py` and `ambient.py`**:
   - **Issue**: TTS engine circuit breakers and proactive queue workers use module-level globals (`_KOKORO_ENGINE`, `_AMBIENT_WORKER_TASK`).
   - **Risk**: Unpredictable behavior if the server process re-initializes or during parallel integration test runs.

### 9.2 Potential Failure Modes & Operational Risks

1. **AppleScript Permission Deadlocks**:
   - **Failure Mode**: When macOS displays a TCC (Transparency, Consent, and Control) security dialog (e.g. "Terminal wants to control Calendar"), execution blocks indefinitely.
   - **Mitigation in Place**: `applescript.py` implements a 5-second hard timeout and circuit breaker that fails fast after 3 sequential timeouts.
   - **Remaining Risk**: If permissions are denied permanently by the user, the corresponding subsystem remains permanently tripped until manually cleared in macOS System Settings.

2. **Audio Sync & Race Conditions on Barge-In**:
   - **Failure Mode**: Rapid speech bursts while FixO is speaking can cause a race between the client's `barge_in` frame and a server audio frame that was already in transit over the network.
   - **Mitigation in Place**: The client's `audioPlayer.stop()` purges both active playback and enqueued buffers immediately upon local voice activity detection.

3. **Ollama GPU Memory Exhaustion on 8GB/16GB Machines**:
   - **Failure Mode**: Spawning large local models (e.g. `qwen2.5-coder:14b`) in Work Mode while running Kokoro ONNX and the Three.js frontend can exhaust unified memory on base Apple Silicon Macs, causing system memory pressure and swapping.
   - **Mitigation in Place**: `start.sh` explicitly issues `ollama stop` commands on startup to ensure zero models are pinned in GPU RAM during idle companion operation.

### 9.3 Documentation vs. Code Discrepancies Resolved
- **Discrepancy**: Older documentation claimed Fish Audio API was used for TTS.
  - **Code Truth**: Fish Audio was completely removed in favor of local neural Kokoro-82M ONNX and native macOS `say`, achieving 0ms network latency and 100% offline capability.
- **Discrepancy**: Legacy README files referenced Anthropic Claude APIs.
  - **Code Truth**: The active routing pipeline uses Groq (`llama-3.3-70b-versatile`) as the primary fast brain and Google Gemini (`gemini-2.5-flash`) as the soul/vision brain via LiteLLM.
- **Discrepancy**: Early specifications implied mail could be sent or archived.
  - **Code Truth**: `mail_access.py` is strictly read-only. Write and delete operations are intentionally omitted for data security.

### 9.4 Prioritized Engineering Recommendations

1. **Modularize `server.py`**: Decompose the 5,700-line monolith into dedicated routers and controllers within an `app/` package structure.
2. **Complete Native STT Migration**: Finalize the deprecation of Chrome's Web Speech API by making the native `EarDaemon` (`spike/ear_spike`) the unconditional default across all browsers.
3. **Unify Legacy SQLite Databases**: Enforce `db.py` as the sole database accessor across all tools, with canonical storage in `data/jarvis.db`.
4. **Sandboxed Terminal Execution**: Transition Work Mode terminal execution from direct AppleScript Terminal windows to an isolated pseudo-terminal (pty) or headless container for granular process control and security.
