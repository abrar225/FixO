#!/bin/bash
# FixO Log Inspector & Diagnostic CLI
# Usage:
#   ./scripts/logs.sh              # Follow current live logs (tail -f)
#   ./scripts/logs.sh -f           # Follow live logs
#   ./scripts/logs.sh --today      # Show all logs for today
#   ./scripts/logs.sh --turns      # Show user utterances, model routing, and outcomes
#   ./scripts/logs.sh --errors     # Show errors, exceptions, and warnings
#   ./scripts/logs.sh --actions    # Show tool/action executions
#   ./scripts/logs.sh --list       # List available daily log files
#   ./scripts/logs.sh YYYY-MM-DD   # Show log for a specific date

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

LOGS_DIR="data/logs"
mkdir -p "$LOGS_DIR"

TODAY_LOG="$LOGS_DIR/fixo_$(date +%Y-%m-%d).log"
LATEST_LOG="$LOGS_DIR/latest.log"

TARGET_LOG="$LATEST_LOG"
[ -f "$TARGET_LOG" ] || TARGET_LOG="$TODAY_LOG"

MODE="follow"
LINES=50

while [[ $# -gt 0 ]]; do
    case "$1" in
        -f|--follow)
            MODE="follow"
            shift
            ;;
        --today)
            MODE="today"
            TARGET_LOG="$TODAY_LOG"
            shift
            ;;
        --turns)
            MODE="turns"
            shift
            ;;
        --errors|--err)
            MODE="errors"
            shift
            ;;
        --actions|--act)
            MODE="actions"
            shift
            ;;
        --list)
            MODE="list"
            shift
            ;;
        -n)
            LINES="$2"
            shift 2
            ;;
        -h|--help)
            echo "FixO Log Inspector"
            echo "Usage: ./scripts/logs.sh [option]"
            echo "  -f, --follow     Follow live logs (default)"
            echo "  --today          Show all logs from today"
            echo "  --turns          Show voice and HTTP turns, routing tiers, and outcomes"
            echo "  --errors         Show errors, warnings, and exceptions"
            echo "  --actions        Show action triggers and tool executions"
            echo "  --list           List all daily log files"
            echo "  -n <N>           Show last N lines (default: 50)"
            echo "  YYYY-MM-DD       Inspect logs for a specific date"
            exit 0
            ;;
        [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9])
            TARGET_LOG="$LOGS_DIR/fixo_$1.log"
            MODE="view"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Run ./scripts/logs.sh --help for usage."
            exit 1
            ;;
    esac
done

if [ "$MODE" = "list" ]; then
    echo "Available FixO daily logs in $LOGS_DIR:"
    ls -lh "$LOGS_DIR"/fixo_*.log 2>/dev/null || echo "No daily logs found."
    exit 0
fi

if [ ! -f "$TARGET_LOG" ]; then
    echo "Log file not found: $TARGET_LOG"
    echo "Logs will be created when FixO starts (./start.sh)."
    exit 1
fi

case "$MODE" in
    follow)
        echo "📡 Streaming FixO logs from $TARGET_LOG (Ctrl+C to stop)..."
        tail -n "$LINES" -f "$TARGET_LOG"
        ;;
    today)
        cat "$TARGET_LOG"
        ;;
    view)
        cat "$TARGET_LOG"
        ;;
    turns)
        echo "🎯 Filtered Turns from $TARGET_LOG:"
        grep -E "\[TURN:|_turn|Utterance:|record_turn" "$TARGET_LOG" || echo "No turn entries found."
        ;;
    errors)
        echo "⚠️ Filtered Errors & Warnings from $TARGET_LOG:"
        grep -E "\[ERROR\]|\[WARNING\]|Traceback|Error:|Exception:" "$TARGET_LOG" || echo "No errors found."
        ;;
    actions)
        echo "⚡ Filtered Actions from $TARGET_LOG:"
        grep -E "\[ACTION|Actions:|ActionRunner|executing action" "$TARGET_LOG" || echo "No actions found."
        ;;
esac
