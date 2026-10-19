# FixO — Voice AI Assistant

## Overview
FixO is a voice-first AI assistant and autonomous developer workstation for macOS. It runs locally on your machine, connects to Apple Calendar, Mail, and Notes, and can open coding workspaces with OpenCode or Ollama for development tasks.

## Quick Start
When a user clones this repo and starts Codex, help them:
1. Copy `.env.example` to `.env`
2. Get a Groq API key from `console.groq.com`
3. Get a Gemini API key from Google AI Studio
4. Optionally add an NVIDIA API key for analytical/fallback routing
5. Install Python dependencies: `pip install -r requirements.txt`
6. Install frontend dependencies: `cd frontend && npm install`
7. Generate SSL certs if HTTPS is needed: `openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem -days 365 -nodes -subj '/CN=localhost'`
8. Run the backend: `python server.py --port 8340`
9. Run the frontend: `cd frontend && npm run dev`
10. Open Chrome to `http://localhost:5173`
11. Click to enable audio, speak to FixO

## Architecture
- **Backend**: FastAPI + Python. Two entry points: `server.py` (the full monolith) and `app.main:app` (the native daemon `start.sh` boots). Shared modules — `gev_bridge.py` (globe), `ear_link.py` (microphone), `fixo_actions.py` (capabilities) — belong to neither entry point; put new capability there rather than duplicating it into either.
- **Frontend**: Vite + TypeScript + Three.js (audio-reactive orb)
- **Communication**: WebSocket (JSON messages + binary audio)
- **AI Routing**: LiteLLM in-process, pointed at **OmniRoute** (`http://localhost:20128/v1`) as the single cloud entry point. OmniRoute owns the account pools — 5 free Google AI Studio keys, 5 free Groq keys, 2 Antigravity CLI pro connections — and rotates accounts and models itself. **Do not add per-account or per-provider retry logic to FixO; that job belongs to the gateway.**
- **Tier order** (`FIXO_CLOUD_FREE_MODELS` → `FIXO_CLOUD_PRO_MODELS` → local): free tier first, the Antigravity pro accounts only as a backup and only via `openai/agy/gemini-3.6-flash-low` (they carry day-to-day coding work), then `llama3.1:8b` on Ollama.
- **Model ids must be `openai/`-prefixed.** The prefix is litellm's "generic OpenAI-compatible" marker; `gemini/...` or `groq/...` without it is parsed as a litellm-native provider and silently bypasses the gateway, its pooled keys and its rotation. `HybridBrain._via_gateway()` enforces the prefix.
- **Local brain is loaded on demand only** — never at boot — and is evicted as soon as the cloud recovers (`app/core/hybrid_brain.py`, `mode: cloud|local|offline`).
- **TTS**: Local macOS voice synthesis via `say` (captured to binary audio for orb reaction)
- **System**: AppleScript for Calendar, Mail, Notes, and Terminal integration
- **Coding Engines**: OpenCode and Ollama


## Key Files
- `server.py` — Main server, WebSocket handler, provider routing, action system
- `frontend/src/orb.ts` — Three.js particle orb visualization
- `frontend/src/voice.ts` — Web Speech API + audio playback
- `frontend/src/main.ts` — Frontend state machine
- `frontend/src/settings.ts` — Provider setup and system status panel
- `memory.py` — SQLite memory system with FTS5 search
- `calendar_access.py` — Apple Calendar integration via AppleScript
- `mail_access.py` — Apple Mail integration (READ-ONLY)
- `notes_access.py` — Apple Notes integration
- `actions.py` — System actions (Terminal, Chrome, OpenCode, Ollama)
- `browser.py` — Playwright web automation
- `work_mode.py` — Persistent coding-engine sessions

## Environment Variables
- `OMNIROUTE_API_KEY` (required) — the gateway is the only cloud path; without it FixO has no cloud brain
- `OMNIROUTE_BASE_URL` (required) — usually `http://localhost:20128/v1`
- `FIXO_CLOUD_FREE_MODELS` — comma-separated free-tier ids, tried first (default `openai/groq/openai/gpt-oss-120b,openai/gemini/gemini-2.5-flash,openai/auto/best-free`)
- `FIXO_CLOUD_PRO_MODELS` — comma-separated Antigravity pro ids, tried only after the free tier fails (default `openai/agy/gemini-3.6-flash-low`)
- `VISION_MODEL` — must be vision-capable and free-tier; Groq's gpt-oss cannot see images
- `FIXO_CLOUD_TURN_BUDGET_S` / `FIXO_CLOUD_COOLDOWN_S` — one cloud budget per turn, and how long the whole tier stays stepped-down
- `FIXO_LOCAL_MAX_TOKENS` / `FIXO_LOCAL_KEEP_ALIVE_S` / `FIXO_LOCAL_MIN_AVAILABLE_GB` — the 16 GB memory budget for the fallback brain
- `GROQ_API_KEY` / `GEMINI_API_KEY` / `NVIDIA_API_KEY` — **unused for routing.** The pooled accounts live in OmniRoute. The Groq key in `.env` is rejected outright by Groq.
- `USER_NAME` (optional) — Your name for FixO to use
- `CALENDAR_ACCOUNTS` (optional) — Comma-separated calendar emails
- `OPENCODE_MODEL` (optional) — Override the OpenCode model
- `OLLAMA_MODEL` (optional) — FixO's local last-resort brain (`llama3.1:8b`), the only model this install carries
- `OLLAMA_HOST` (optional) — Remote Ollama host

## Conventions
- FixO personality: British butler, dry wit, economy of language
- Max 1-2 sentences per voice response
- Action tags: `[ACTION:BUILD]`, `[ACTION:BROWSE]`, `[ACTION:RESEARCH]`, etc.
- AppleScript for all macOS integrations
- Mail stays read-only
- SQLite for all local data storage
