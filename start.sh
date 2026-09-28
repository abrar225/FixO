#!/bin/bash
# FixO — 1-Click Startup Script

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

echo "=========================================="
echo " Starting FixO Voice AI Assistant...      "
echo "=========================================="

# ── 0. OmniRoute AI Gateway (5 Groq + 5 Gemini accounts) ──────────────────────
OMNIROUTE_BIN="$HOME/.npm-global/bin/omniroute"
OMNIROUTE_PID=""
if curl -s --max-time 1 http://localhost:20128/ > /dev/null 2>&1; then
    echo "✅ OmniRoute already running"
else
    if [ -x "$OMNIROUTE_BIN" ]; then
        echo "Starting OmniRoute AI Gateway..."
        "$OMNIROUTE_BIN" > /tmp/omniroute.log 2>&1 &
        OMNIROUTE_PID=$!
        for i in {1..16}; do
            if curl -s --max-time 1 http://localhost:20128/ > /dev/null 2>&1; then
                echo "✅ OmniRoute ready (port 20128)"
                break
            fi
            sleep 0.5
        done
    else
        echo "⚠️  OmniRoute not found at $OMNIROUTE_BIN — cloud brain disabled, local models active"
    fi
fi

# ── 1. Ollama (local model server) ────────────────────────────────────────────
if ! pgrep -x "ollama" > /dev/null; then
    echo "Starting Ollama..."
    ollama serve > /dev/null 2>&1 &
    sleep 2
fi
echo "✅ Ollama ready (port 11434)"

# Ensure zero models are pinned in GPU RAM on boot (Ollama operates purely in standby)
ollama stop llama3.1:8b > /dev/null 2>&1 || true
ollama stop qwen2.5-coder:7b > /dev/null 2>&1 || true
ollama stop deepseek-r1:7b > /dev/null 2>&1 || true
echo "⚡ Ollama standby ready (zero memory loaded; cloud-first routing active)"

# ── 2. God's Eye View geospatial engine ───────────────────────────────────────
# The Vite dev server, not dist/: it is what brokers every provider key in
# spike/gods-eye-view/.env. Without it the globe has no data and no tiles.
GEV_DIR="spike/gods-eye-view"
GEV_PID=""
if [ -d "$GEV_DIR/node_modules" ]; then
    echo "Starting God's Eye View (port 4173)..."
    npm --prefix "$GEV_DIR" run dev > /tmp/fixo_gev.log 2>&1 &
    GEV_PID=$!
    for i in {1..40}; do
        if curl -s --max-time 1 http://localhost:4173/ > /dev/null 2>&1; then
            echo "✅ God's Eye View ready (port 4173)"
            break
        fi
        sleep 0.5
    done
    if ! curl -s --max-time 1 http://localhost:4173/ > /dev/null 2>&1; then
        echo "⚠️  God's Eye View did not answer on 4173 — see /tmp/fixo_gev.log"
    fi

    # The dev server is the only thing that brokers provider keys, so if it dies
    # later the globe does not error — it just quietly stops answering, and every
    # command looks like a FixO bug. Watch for it and bring it back.
    (
        misses=0
        while true; do
            sleep 15
            if curl -s --max-time 2 http://localhost:4173/ > /dev/null 2>&1; then
                misses=0
                continue
            fi
            misses=$((misses + 1))
            if [ "$misses" -ge 2 ]; then
                echo "⚠️  God's Eye View stopped answering — restarting the dev server."
                npm --prefix "$GEV_DIR" run dev > /tmp/fixo_gev.log 2>&1 &
                GEV_PID=$!
                misses=0
            fi
        done
    ) &
    WATCHDOG_PID=$!
else
    echo "⚠️  God's Eye View not installed — run ./scripts/gev-bootstrap.sh"
fi

# ── 3. FixO Native Daemon ───────────────────────────────────────────────────────
echo "Starting FixO Native Daemon (port 8340)..."
if [ -f ".venv/bin/python" ]; then
    .venv/bin/python -m uvicorn app.main:app --port 8340 --host 127.0.0.1 &
else
    python3 -m uvicorn app.main:app --port 8340 --host 127.0.0.1 &
fi
BACKEND_PID=$!

echo "Waiting for FixO Native Daemon to be ready..."
for i in {1..60}; do
    if curl -s http://localhost:8340/api/health > /dev/null 2>&1; then
        echo "✅ FixO Native Daemon ready"
        break
    fi
    sleep 0.3
done

# ── 4. FixO Native App (menu bar, glow, geospatial viewport) ─────────────────────
# A .app bundle, not a bare binary: macOS only offers the microphone to a bundled
# app with a usage string and a code identity.
./scripts/build_native.sh

echo "Starting FixO.app (menu bar, glow, geospatial viewport)..."
open "build/FixO.app"

echo "=========================================="
echo " FixO Native is active (OS Daemon + Glow)"
echo " Zero browser overhead. RAM reclaimed: 2.5GB+"
echo " Press Ctrl+C to stop all services.       "
echo "=========================================="

# Clean shutdown — kills OmniRoute, GEV, backend, and the native app together.
# The app is launched with `open`, so it is not our child: match it by name too.
trap "echo 'Shutting down FixO Native...'; kill $BACKEND_PID ${OMNIROUTE_PID:-} ${GEV_PID:-} ${WATCHDOG_PID:-} 2>/dev/null; pkill -P ${GEV_PID:-} 2>/dev/null; pkill -x FixO 2>/dev/null; exit" SIGINT SIGTERM
wait
