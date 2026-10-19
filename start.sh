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
if command -v ollama > /dev/null 2>&1; then
    if ! pgrep -x "ollama" > /dev/null; then
        echo "Starting Ollama..."
        ollama serve > /dev/null 2>&1 &
        sleep 2
    fi
    if curl -s --max-time 1 http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo "✅ Ollama ready (port 11434)"
        # llama3.1:8b is the only model FixO carries, and it is the last-resort
        # brain: boot must not pre-load it. Phase 2 loads it on a degradation
        # event instead, so an idle FixO costs zero GPU memory.
        ollama stop llama3.1:8b > /dev/null 2>&1 || true
        echo "⚡ Ollama standby ready (zero memory loaded; cloud-first routing active)"
    else
        echo "ℹ️  Ollama not active on 11434 — OmniRoute cloud routing active"
    fi
else
    echo "ℹ️  Ollama not installed — OmniRoute cloud routing active"
fi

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
mkdir -p data/logs
TODAY_LOG="data/logs/fixo_$(date +%Y-%m-%d).log"
touch "$TODAY_LOG"
ln -sf "fixo_$(date +%Y-%m-%d).log" data/logs/latest.log
ln -sf "latest.log" data/logs/fixo.log 2>/dev/null || true

PY_BIN=".venv/bin/python"; [ -f "$PY_BIN" ] || PY_BIN="python3"
"$PY_BIN" -m uvicorn app.main:app --port 8340 --host 127.0.0.1 --no-access-log --log-level info \
    > /tmp/fixo_uvicorn_boot.log 2>&1 &
BACKEND_PID=$!
echo "📄 Daily log:    $PWD/$TODAY_LOG"
echo "📄 Symlinked as: $PWD/data/logs/latest.log"

echo "Waiting for FixO Native Daemon to be ready..."
for i in {1..60}; do
    if curl -s http://localhost:8340/api/health > /dev/null 2>&1; then
        echo "✅ FixO Native Daemon ready"
        break
    fi
    sleep 0.3
done

# Optional cursor companion. Auto-build if sources changed.
COMPANION_BIN="FixOCompanion/build/FixOCompanion.app/Contents/MacOS/FixOCompanion"
if [ -f "FixOCompanion/Sources/main.swift" ]; then
    if [ ! -f "$COMPANION_BIN" ] || [ "FixOCompanion/Sources/main.swift" -nt "$COMPANION_BIN" ]; then
        echo "Building FixOCompanion..."
        ./FixOCompanion/build.sh >/dev/null 2>&1 || true
    fi
fi
if [ -f "$COMPANION_BIN" ]; then
    pkill -x FixOCompanion 2>/dev/null || true
    open "FixOCompanion/build/FixOCompanion.app" &
    echo "✅ FixO Blue-Dot Companion running (expandable co-pilot)"
fi

# ── 4. FixO Native App (menu bar, glow, geospatial viewport) ─────────────────────
# A .app bundle, not a bare binary: macOS only offers the microphone to a bundled
# app with a usage string and a code identity.
./scripts/build_native.sh

if pgrep -x FixO > /dev/null 2>&1; then
    pkill -x FixO 2>/dev/null || true
    for _ in {1..20}; do
        pgrep -x FixO > /dev/null 2>&1 || break
        sleep 0.1
    done
    pkill -9 -x FixO 2>/dev/null || true
    sleep 0.2
fi
echo "Starting FixO.app (menu bar, glow, geospatial viewport)..."
open "build/FixO.app" 2>/dev/null || "./build/FixO.app/Contents/MacOS/FixO" >/dev/null 2>&1 &

echo "=========================================="
echo " FixO Native is active (OS Daemon + Glow)"
echo " Zero browser overhead. RAM reclaimed: 2.5GB+"
echo " Streaming logs below (Press Ctrl+C to stop)"
echo "=========================================="

# Stream clean daemon logs directly to terminal
tail -n 15 -f "$TODAY_LOG" &
LOG_TAIL_PID=$!

# Clean shutdown — kills OmniRoute, GEV, backend, native app, cursor companion, and log tail together.
trap "echo 'Shutting down FixO Native...'; kill $LOG_TAIL_PID $BACKEND_PID ${OMNIROUTE_PID:-} ${GEV_PID:-} ${WATCHDOG_PID:-} 2>/dev/null; pkill -P ${GEV_PID:-} 2>/dev/null; pkill -x FixO 2>/dev/null; pkill -x FixOCompanion 2>/dev/null; exit" SIGINT SIGTERM EXIT
wait $BACKEND_PID
