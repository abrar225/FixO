#!/usr/bin/env bash
# Build build/FixO.app from FixONative/Sources.
#
# The bundle is not packaging polish. macOS will not offer microphone access to
# an unbundled binary, so until FixO is a real .app with a usage string and a
# code identity, the native client cannot have an ear — it can only have a mouth.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

APP="build/FixO.app"
BIN="$APP/Contents/MacOS/FixO"

needs_build() {
    [ -x "$BIN" ] || return 0
    [ -n "$(find FixONative/Sources -name '*.swift' -newer "$BIN" 2>/dev/null)" ] && return 0
    [ "FixONative/Info.plist" -nt "$BIN" ] && return 0
    return 1
}

if [ "${FORCE:-0}" != "1" ] && ! needs_build; then
    echo "✅ FixO.app up to date"
    exit 0
fi

mkdir -p "$APP/Contents/MacOS" .swift_cache

echo "Compiling FixONative..."
swiftc -parse-as-library -D MULTI_FILE -module-cache-path .swift_cache \
    FixONative/Sources/*.swift \
    -o "$BIN"

cp FixONative/Info.plist "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"

# Ad-hoc signature: TCC attaches the microphone grant to the code identity, and
# an unsigned bundle has none worth attaching it to.
codesign --force --sign - --timestamp=none "$APP" >/dev/null

echo "✅ Built build/FixO.app (ad-hoc signed, com.fixo.native)"
