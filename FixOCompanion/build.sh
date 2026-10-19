#!/bin/bash
# Optional overlay. FixO runs if this binary is absent.
set -euo pipefail
cd "$(dirname "$0")"
APP="build/FixOCompanion.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS"
swiftc -O -o "$APP/Contents/MacOS/FixOCompanion" Sources/main.swift -framework AppKit
cp Info.plist "$APP/Contents/Info.plist"
echo "Built $APP"
