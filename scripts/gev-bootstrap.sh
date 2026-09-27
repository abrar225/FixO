#!/usr/bin/env bash
# FixO — God's Eye View bootstrap
#
# Rebuilds spike/gods-eye-view from tracked inputs alone:
#   upstream clone @ pinned SHA  +  patches/gev-tactical-bridge.patch  +  npm ci
#
# Idempotent. Never silently discards local edits in the nested checkout.
#
#   ./scripts/gev-bootstrap.sh            # clone/verify + patch + install
#   ./scripts/gev-bootstrap.sh --check    # report state, change nothing

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GEV="$REPO/spike/gods-eye-view"
UPSTREAM="https://github.com/bilawalsidhu/gods-eye-view.git"
PIN_FILE="$REPO/patches/gev-pin.txt"
PATCH_FILE="$REPO/patches/gev-tactical-bridge.patch"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

fail() { echo "❌ $*"; exit 1; }
note() { echo "   $*"; }

[ -f "$PIN_FILE" ]   || fail "missing patches/gev-pin.txt"
[ -f "$PATCH_FILE" ] || fail "missing patches/gev-tactical-bridge.patch"

SHA="$(tr -d '[:space:]' < "$PIN_FILE")"

echo "FixO · God's Eye View bootstrap"
echo   upstream: $UPSTREAM
echo   pinned:   $SHA
echo

# ── 1. The third-party checkout ──────────────────────────────────────────────
if [ ! -d "$GEV/.git" ]; then
  if [ "$CHECK_ONLY" = 1 ]; then
    echo "⚠️  Not cloned yet. Run without --check to bootstrap."
    exit 1
  fi
  echo "Cloning God's Eye View..."
  mkdir -p "$(dirname "$GEV")"
  rm -rf "${GEV:?}"
  git clone --quiet "$UPSTREAM" "$GEV"
  echo "Checking out pinned commit..."
  git -C "$GEV" checkout --quiet --detach "$SHA"
else
  CURRENT="$(git -C "$GEV" rev-parse HEAD)"
  if [ "$CURRENT" = "$SHA" ]; then
    echo "✅ Checkout at pinned commit ${SHA:0:8}"
  else
    echo "⚠️  Checkout is at ${CURRENT:0:8} but the pinned contract is ${SHA:0:8}."
    note "FixO's command contract may not match what GEV actually accepts."
    note "If voice commands fail with 'Unknown GEV tool', re-pin:"
    note "  git -C spike/gods-eye-view rev-parse HEAD > patches/gev-pin.txt"
    note "  git -C spike/gods-eye-view diff > patches/gev-tactical-bridge.patch"
    note "  node scripts/extract_gev_contract.mjs"
  fi
fi

# ── 2. The tactical bridge (FixO's own code, lives in patches/) ──────────────
if grep -q "fixo_jarvis" "$GEV/src/main.js" 2>/dev/null; then
  echo "✅ Tactical bridge present (src/main.js)"
elif [ "$CHECK_ONLY" = 1 ]; then
  echo "❌ Tactical bridge MISSING — voice commands to the globe cannot work"
  exit 1
else
  DIRTY="$(git -C "$GEV" status --porcelain -- src/main.js vite.config.js | wc -l | tr -d ' ')"
  if [ "$DIRTY" != "0" ]; then
    fail "src/main.js or vite.config.js has uncommitted edits but no bridge.
   Refusing to overwrite. Inspect with:
     git -C spike/gods-eye-view diff
   Then re-run, or restore a clean checkout with:
     git -C spike/gods-eye-view checkout -- src/main.js vite.config.js"
  fi
  echo "Applying tactical bridge patch..."
  git -C "$GEV" apply --whitespace=nowarn "$PATCH_FILE" || fail "patch did not apply cleanly against this commit"
  echo "✅ Bridge applied"
fi

# ── 3. Dependencies ──────────────────────────────────────────────────────────
if [ ! -d "$GEV/node_modules" ]; then
  if [ "$CHECK_ONLY" = 1 ]; then
    echo "⚠️  node_modules missing"
  else
    echo "Installing dependencies (~180 packages; Cesium is large)..."
    ( cd "$GEV" && (npm ci --no-audit --no-fund || npm install --no-audit --no-fund) )
    echo "✅ Dependencies installed"
  fi
else
  echo "✅ node_modules present"
fi

# ── 4. Provider keys ─────────────────────────────────────────────────────────
if [ -f "$GEV/.env" ]; then
  COUNT=$(grep -cE '^[A-Z0-9_]+=.+' "$GEV/.env" || true)
  echo "✅ .env present ($COUNT configured values; git-ignored, never commit)"
else
  echo "⚠️  No .env — every layer runs keyless/anonymous. Copy .env.example to .env"
  note "for photoreal 3D tiles, live vessels, active fires, and traffic flow."
fi
if [ -f "$GEV/.env" ] && grep -qE '^OPENAI_API_KEY=.+' "$GEV/.env"; then
  echo "⚠️  OPENAI_API_KEY is set: that arms GEV's own microphone panel,"
  note "which competes with FixO for the ear. Leave it blank."
fi

# ── 5. FixO's command contract ───────────────────────────────────────────────
if command -v node >/dev/null 2>&1; then
  if [ "$CHECK_ONLY" = 1 ]; then
    ( cd "$REPO" && node scripts/extract_gev_contract.mjs --check )
  else
    ( cd "$REPO" && node scripts/extract_gev_contract.mjs )
  fi
else
  echo "⚠️  node not found — cannot (re)generate config/gev_contract.json"
fi

echo
cat <<'TXT'
Ready. Run the geospatial engine (start.sh does this for you):
  cd spike/gods-eye-view && npm run dev        # http://localhost:4173

The dev server, not dist/, is required: it brokers every provider key.
See GEV.md for the bridge contract and how to re-apply it after upgrades.
TXT
