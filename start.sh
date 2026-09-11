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

# ── 2. FixO Backend ────────────────────────────────────────────────────────────
echo "Starting FixO Backend (port 8340)..."
if [ -f ".venv/bin/python" ]; then
    .venv/bin/python server.py --port 8340 &
else
    python3 server.py --port 8340 &
fi
BACKEND_PID=$!

echo "Waiting for FixO Backend to be ready..."
for i in {1..60}; do
    if curl -s http://localhost:8340/api/health > /dev/null 2>&1; then
        echo "✅ FixO Backend ready"
        break
    fi
    sleep 0.3
done

# ── 2.5. God's Eye View Planetary Engine (port 4173) ───────────────────────────
GEV_PID=""
if [ -d "spike/gods-eye-view" ]; then
    echo "Starting God's Eye View Planetary Subsystem (port 4173)..."
    cd spike/gods-eye-view
    npx vite --port 4173 &
    GEV_PID=$!
    cd "$DIR"
    
    echo "Waiting for God's Eye View to be ready..."
    for i in {1..30}; do
        if curl -s http://localhost:4173/ > /dev/null 2>&1; then
            echo "✅ God's Eye View ready (port 4173)"
            break
        fi
        sleep 0.2
    done
fi

# ── 3. FixO Frontend ───────────────────────────────────────────────────────────
echo "Starting FixO Frontend (port 5173)..."
cd frontend
npm run dev -- --host &
FRONTEND_PID=$!
cd "$DIR"

echo "Waiting for FixO Frontend to be ready..."
for i in {1..30}; do
    if curl -s http://localhost:5173/ > /dev/null 2>&1; then
        echo "✅ FixO Frontend ready"
        break
    fi
    sleep 0.2
done

# ── 4. Open Chrome ─────────────────────────────────────────────────────────────
echo "Opening FixO in Google Chrome..."
open -a "Google Chrome" "http://localhost:5173"

echo "=========================================="
echo " FixO is active at http://localhost:5173  "
echo " Press Ctrl+C to stop all services.       "
echo "=========================================="

# Clean shutdown — kills OmniRoute, backend, GEV, and frontend together
trap "echo 'Shutting down FixO...'; kill $BACKEND_PID $FRONTEND_PID ${GEV_PID:-} ${OMNIROUTE_PID:-} 2>/dev/null; exit" SIGINT SIGTERM
wait
