import AppKit
import Foundation
import QuartzCore

/// FixO Living Neural Companion — Minimal, Professional Assistant Orb
///
/// Designed with Apple Design principles and strict O(1) per-frame performance:
/// 1. Pure Circular Geometry: 44x44 transparent interaction canvas with centered
///    20px high-precision glass orb. Guaranteed zero square clipping at any pulse level.
/// 2. Click-Through Pass-Through: hitTest only captures clicks within circular 16px radius;
///    all edge/outside clicks pass straight through to underlying windows/buttons.
/// 3. Damped Physics Engine: 60Hz exponential spring damping with subpixel deadband
///    to completely eliminate jitter while keeping fluid responsiveness.
/// 4. State Reactive:
///    - Idle: Electric Cyan-Blue
///    - Listening: Solar Amber
///    - Thinking: Royal Violet
///    - Speaking: Emerald Green
/// 5. Global Hotkeys: Double-tap Option (⌥) to expand/collapse HUD anywhere. Escape to close.
/// 6. Auto-Shutdown Watchdog: Terminates within ~1.5s when FixO daemon exits.
final class Companion: NSObject, NSApplicationDelegate, NSTextFieldDelegate {
    private let base = URL(string: "http://127.0.0.1:8340")!

    // 44x44 transparent canvas allows 32px aura to breathe without clipping
    private let collapsedSize = NSSize(width: 44, height: 44)
    private let expandedSize = NSSize(width: 296, height: 116)

    private var panel: KeyablePanel!
    private var rootView: NSView!

    // Collapsed living orb layers
    private var dotContainer: DotClickView!
    private var outerAura: NSView!
    private var innerCore: NSView!
    private var specularHighlight: NSView!

    // Expanded HUD card
    private var hudCard: NSView!
    private var statusDot: NSView!
    private var statusLabel: NSTextField!
    private var collapseBtn: NSButton!
    private var field: NSTextField!

    // Transparent click-through subtitle caption
    private var captionPanel: NSPanel!
    private var captionLabel: NSTextField!
    private var fadeTimer: Timer?

    // Target beacon ring (shown when FixO points to an on-screen element)
    private var beaconPanel: NSPanel!
    private var beaconRing: NSView!
    private var lastBeaconTs: Double = 0
    private var beaconHideTimer: Timer?

    // State tracking
    private var expanded = false
    private var followCursor = true
    private var anchor = "cursor"
    private var shownReply = ""
    private var currentState = "idle"

    // Motion physics state (O(1) memory)
    private var currentPos: NSPoint = .zero
    private var isPosInitialized = false
    private var targetDx: CGFloat = 14
    private var targetDy: CGFloat = -36
    private var isHovered = false

    // Hotkey tracking
    private var lastOptionPress: Date = .distantPast

    // High-precision display timer
    private var motionTimer: DispatchSourceTimer?

    // Daemon lifecycle watchdog
    private var hasConnected = false
    private var missedPolls = 0

    func applicationDidFinishLaunching(_ notification: Notification) {
        let env = ProcessInfo.processInfo.environment
        let enabled = (env["FIXO_COMPANION_ENABLED"] ?? "true").lowercased()
        if enabled == "0" || enabled == "false" || enabled == "no" {
            NSApp.terminate(nil)
            return
        }
        anchor = (env["FIXO_COMPANION_ANCHOR"] ?? "cursor").lowercased()
        followCursor = (anchor == "cursor")

        buildMainPanel()
        buildCaptionPanel()
        buildBeaconPanel()
        setupHotkeys()
        setupMotionLoop()

        // Poll daemon every 0.5s for state & reply
        Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            self?.poll()
        }
        poll()
    }

    // MARK: - Panel Construction

    private func buildMainPanel() {
        panel = KeyablePanel(
            contentRect: NSRect(origin: .zero, size: collapsedSize),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.level = .statusBar
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.isMovable = false
        panel.becomesKeyOnlyIfNeeded = true

        rootView = NSView(frame: NSRect(origin: .zero, size: collapsedSize))
        rootView.wantsLayer = true
        rootView.layer?.backgroundColor = NSColor.clear.cgColor
        panel.contentView = rootView

        // ── 1. The Living Neural Orb (44x44 canvas, centered 20px core) ─────
        dotContainer = DotClickView(frame: NSRect(origin: .zero, size: collapsedSize))
        dotContainer.wantsLayer = true
        dotContainer.layer?.backgroundColor = NSColor.clear.cgColor
        dotContainer.onClick = { [weak self] in
            self?.setExpanded(true)
        }

        // Layer A: Soft Circular Aura (32x32 centered at 6, 6)
        // With 6px margin to panel edge, scaling up to 1.15x never clips!
        outerAura = NSView(frame: NSRect(x: 6, y: 6, width: 32, height: 32))
        outerAura.wantsLayer = true
        outerAura.layer?.cornerRadius = 16
        outerAura.layer?.masksToBounds = true
        outerAura.layer?.backgroundColor = NSColor(calibratedRed: 0.04, green: 0.52, blue: 1.0, alpha: 0.22).cgColor
        dotContainer.addSubview(outerAura)

        // Layer B: Precision Glass Core (20x20 centered at 12, 12)
        innerCore = NSView(frame: NSRect(x: 12, y: 12, width: 20, height: 20))
        innerCore.wantsLayer = true
        innerCore.layer?.cornerRadius = 10
        innerCore.layer?.masksToBounds = false
        innerCore.layer?.backgroundColor = NSColor(calibratedRed: 0.05, green: 0.50, blue: 1.0, alpha: 0.96).cgColor
        innerCore.layer?.borderWidth = 1.0
        innerCore.layer?.borderColor = NSColor.white.withAlphaComponent(0.40).cgColor
        innerCore.layer?.shadowColor = NSColor(calibratedRed: 0.04, green: 0.52, blue: 1.0, alpha: 0.8).cgColor
        innerCore.layer?.shadowRadius = 4.0
        innerCore.layer?.shadowOpacity = 0.5
        innerCore.layer?.shadowOffset = .zero

        // Layer C: Jewel Specular Iris (4x4 highlight dot at 4, 11)
        specularHighlight = NSView(frame: NSRect(x: 4, y: 11, width: 4, height: 4))
        specularHighlight.wantsLayer = true
        specularHighlight.layer?.cornerRadius = 2
        specularHighlight.layer?.backgroundColor = NSColor.white.withAlphaComponent(0.85).cgColor
        innerCore.addSubview(specularHighlight)

        dotContainer.addSubview(innerCore)
        rootView.addSubview(dotContainer)

        startOrbAnimations()

        // ── 2. Expanded Action Hub HUD Card ───────────────────────────
        hudCard = NSView(frame: NSRect(origin: .zero, size: expandedSize))
        hudCard.wantsLayer = true
        hudCard.layer?.backgroundColor = NSColor(calibratedWhite: 0.08, alpha: 0.94).cgColor
        hudCard.layer?.cornerRadius = 14
        hudCard.layer?.borderWidth = 1.2
        hudCard.layer?.borderColor = NSColor(calibratedRed: 0.04, green: 0.52, blue: 1.0, alpha: 0.55).cgColor
        hudCard.isHidden = true

        // Top bar: Status dot + Title + Minimize button
        statusDot = NSView(frame: NSRect(x: 14, y: 88, width: 10, height: 10))
        statusDot.wantsLayer = true
        statusDot.layer?.cornerRadius = 5
        statusDot.layer?.backgroundColor = NSColor(calibratedRed: 0.04, green: 0.52, blue: 1.0, alpha: 1.0).cgColor
        hudCard.addSubview(statusDot)

        statusLabel = NSTextField(labelWithString: "FixO • Ready")
        statusLabel.frame = NSRect(x: 30, y: 84, width: 215, height: 18)
        statusLabel.textColor = NSColor.white.withAlphaComponent(0.94)
        statusLabel.font = .systemFont(ofSize: 12, weight: .semibold)
        statusLabel.backgroundColor = .clear
        hudCard.addSubview(statusLabel)

        collapseBtn = NSButton(frame: NSRect(x: 260, y: 82, width: 24, height: 22))
        collapseBtn.title = "—"
        collapseBtn.bezelStyle = .inline
        collapseBtn.isBordered = false
        collapseBtn.contentTintColor = NSColor.white.withAlphaComponent(0.8)
        collapseBtn.font = .systemFont(ofSize: 13, weight: .bold)
        collapseBtn.target = self
        collapseBtn.action = #selector(collapseAction)
        hudCard.addSubview(collapseBtn)

        // Row 2: 4 Quick Action Pills
        let actions: [(String, Selector)] = [
            ("🧭 Guide", #selector(guideScreenAction)),
            ("👁️ Explain", #selector(explainScreenAction)),
            ("🛠️ Errors", #selector(checkErrorsAction)),
            ("🎤 Talk", #selector(listenAction)),
        ]
        let btnW: CGFloat = 65
        let gap: CGFloat = 6
        var xOffset: CGFloat = 10
        for (title, sel) in actions {
            let btn = NSButton(frame: NSRect(x: xOffset, y: 46, width: btnW, height: 26))
            btn.title = title
            btn.bezelStyle = .inline
            btn.isBordered = false
            btn.wantsLayer = true
            btn.layer?.backgroundColor = NSColor.white.withAlphaComponent(0.12).cgColor
            btn.layer?.cornerRadius = 7
            btn.font = .systemFont(ofSize: 11, weight: .medium)
            btn.contentTintColor = .white
            btn.target = self
            btn.action = sel
            hudCard.addSubview(btn)
            xOffset += btnW + gap
        }

        // Row 3: Command Input Field
        field = NSTextField(frame: NSRect(x: 10, y: 10, width: 276, height: 26))
        field.placeholderString = "Ask FixO to guide, click, or run… (Esc to close)"
        field.font = .systemFont(ofSize: 12)
        field.textColor = .white
        field.backgroundColor = NSColor.black.withAlphaComponent(0.50)
        field.isBezeled = true
        field.bezelStyle = .roundedBezel
        field.target = self
        field.action = #selector(submitField)
        field.delegate = self
        hudCard.addSubview(field)

        rootView.addSubview(hudCard)
        panel.orderFrontRegardless()
    }

    private func buildCaptionPanel() {
        captionPanel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 360, height: 50),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        captionPanel.level = .statusBar
        captionPanel.isOpaque = false
        captionPanel.backgroundColor = .clear
        captionPanel.hasShadow = false
        captionPanel.hidesOnDeactivate = false
        captionPanel.ignoresMouseEvents = true
        captionPanel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]

        let container = NSView(frame: NSRect(x: 0, y: 0, width: 360, height: 50))
        container.wantsLayer = true
        container.layer?.backgroundColor = NSColor.clear.cgColor
        captionPanel.contentView = container

        captionLabel = NSTextField(wrappingLabelWithString: "")
        captionLabel.frame = NSRect(x: 4, y: 4, width: 352, height: 42)
        captionLabel.textColor = .white
        captionLabel.font = .systemFont(ofSize: 13, weight: .semibold)
        captionLabel.backgroundColor = .clear
        captionLabel.drawsBackground = false
        captionLabel.isBezeled = false
        captionLabel.isEditable = false
        captionLabel.maximumNumberOfLines = 2

        let shadow = NSShadow()
        shadow.shadowColor = NSColor.black.withAlphaComponent(0.95)
        shadow.shadowOffset = NSSize(width: 0, height: -1)
        shadow.shadowBlurRadius = 4.0
        captionLabel.shadow = shadow
        captionLabel.wantsLayer = true

        container.addSubview(captionLabel)
        captionPanel.alphaValue = 0
        captionPanel.orderFrontRegardless()
    }

    private func buildBeaconPanel() {
        beaconPanel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 44, height: 44),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        beaconPanel.level = .screenSaver
        beaconPanel.isOpaque = false
        beaconPanel.backgroundColor = .clear
        beaconPanel.hasShadow = false
        beaconPanel.hidesOnDeactivate = false
        beaconPanel.ignoresMouseEvents = true
        beaconPanel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]

        beaconRing = NSView(frame: NSRect(x: 2, y: 2, width: 40, height: 40))
        beaconRing.wantsLayer = true
        beaconRing.layer?.cornerRadius = 20
        beaconRing.layer?.backgroundColor = NSColor(calibratedRed: 0.04, green: 0.80, blue: 1.0, alpha: 0.18).cgColor
        beaconRing.layer?.borderWidth = 2.5
        beaconRing.layer?.borderColor = NSColor(calibratedRed: 0.04, green: 0.80, blue: 1.0, alpha: 0.95).cgColor
        beaconPanel.contentView = beaconRing
        beaconPanel.alphaValue = 0
        beaconPanel.orderFrontRegardless()
    }

    // MARK: - CoreAnimation Effects

    private func startOrbAnimations() {
        // 1. Subtle, continuous breathing aura (strictly within bounds)
        let auraPulse = CABasicAnimation(keyPath: "transform.scale")
        auraPulse.fromValue = 0.94
        auraPulse.toValue = 1.08
        auraPulse.duration = 2.8
        auraPulse.autoreverses = true
        auraPulse.repeatCount = .infinity
        auraPulse.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        outerAura.layer?.add(auraPulse, forKey: "auraPulse")

        let auraAlpha = CABasicAnimation(keyPath: "opacity")
        auraAlpha.fromValue = 0.50
        auraAlpha.toValue = 0.85
        auraAlpha.duration = 2.8
        auraAlpha.autoreverses = true
        auraAlpha.repeatCount = .infinity
        auraAlpha.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        outerAura.layer?.add(auraAlpha, forKey: "auraAlpha")

        // 2. Micro respiration of the precision core
        let coreBreathe = CABasicAnimation(keyPath: "transform.scale")
        coreBreathe.fromValue = 0.98
        coreBreathe.toValue = 1.02
        coreBreathe.duration = 2.2
        coreBreathe.autoreverses = true
        coreBreathe.repeatCount = .infinity
        coreBreathe.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        innerCore.layer?.add(coreBreathe, forKey: "coreBreathe")
    }

    // MARK: - Hotkeys & Interactions

    private func setupHotkeys() {
        // Double-tap Option (⌥) toggles the expanded Action Hub from anywhere
        NSEvent.addGlobalMonitorForEvents(matching: .flagsChanged) { [weak self] event in
            guard let self = self else { return }
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            if flags == .option {
                let now = Date()
                if now.timeIntervalSince(self.lastOptionPress) < 0.38 {
                    self.setExpanded(!self.expanded)
                    self.lastOptionPress = .distantPast
                } else {
                    self.lastOptionPress = now
                }
            }
        }
        // Pressing Escape while expanded collapses back to the tiny blue dot
        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            if event.keyCode == 53 { // Escape
                self?.setExpanded(false)
                return nil
            }
            return event
        }
    }

    // MARK: - 60Hz Physics Motion Engine (O(1) Time, O(1) Allocations)

    private func setupMotionLoop() {
        let timer = DispatchSource.makeTimerSource(flags: .strict, queue: .main)
        timer.schedule(deadline: .now(), repeating: .milliseconds(16), leeway: .milliseconds(1))
        timer.setEventHandler { [weak self] in
            self?.stepPhysics()
        }
        timer.resume()
        motionTimer = timer
    }

    private func stepPhysics() {
        guard panel != nil else { return }

        // When expanded, the HUD is anchored in place for user interaction
        if expanded {
            placeCaption(near: panel.frame.origin, baseSize: panel.frame.size)
            return
        }

        let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let mouse = NSEvent.mouseLocation

        if !followCursor {
            let fixedOrigin: NSPoint
            if anchor == "top-right" {
                fixedOrigin = NSPoint(x: screen.maxX - collapsedSize.width - 18, y: screen.maxY - collapsedSize.height - 18)
            } else {
                fixedOrigin = NSPoint(x: screen.maxX - collapsedSize.width - 18, y: screen.minY + 18)
            }
            currentPos = fixedOrigin
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            panel.setFrameOrigin(fixedOrigin)
            CATransaction.commit()
            placeCaption(near: fixedOrigin, baseSize: collapsedSize)
            return
        }

        // ── 1. Smart Edge-Dodge with smooth hysteresis ─────────────────
        // Default target offset: (+14, -36) sits cleanly below cursor arrow
        if mouse.x + 14 + collapsedSize.width > screen.maxX - 10 {
            targetDx = -collapsedSize.width - 12
        } else if mouse.x - 30 < screen.minX + 10 {
            targetDx = 14
        }

        if mouse.y - 36 < screen.minY + 10 {
            targetDy = 16
        } else if mouse.y + 16 + collapsedSize.height > screen.maxY - 10 {
            targetDy = -collapsedSize.height - 12
        }

        var targetX = mouse.x + targetDx
        var targetY = mouse.y + targetDy
        targetX = min(max(targetX, screen.minX + 4), screen.maxX - collapsedSize.width - 4)
        targetY = min(max(targetY, screen.minY + 4), screen.maxY - collapsedSize.height - 4)

        if !isPosInitialized {
            currentPos = NSPoint(x: targetX, y: targetY)
            isPosInitialized = true
        }

        // ── 2. Interactive Proximity & Hover Detection ──────────────────
        let orbCenter = NSPoint(x: currentPos.x + collapsedSize.width / 2, y: currentPos.y + collapsedSize.height / 2)
        let distToMouse = hypot(mouse.x - orbCenter.x, mouse.y - orbCenter.y)
        let optionHeld = NSEvent.modifierFlags.contains(.option)
        let nearOrb = (distToMouse < 24)

        // Visual hover state toggle
        if nearOrb != isHovered {
            isHovered = nearOrb
            updateHoverVisuals(isHovered: nearOrb)
        }

        // ── 3. Smooth Damped Spring Interpolation ───────────────────────
        if optionHeld || distToMouse < 14 {
            // Anchor firmly when hovering directly over or holding Option so click is effortless
        } else {
            // Liquid exponential damping (smoothing factor: 0.22)
            let factor: CGFloat = nearOrb ? 0.08 : 0.22
            let dx = targetX - currentPos.x
            let dy = targetY - currentPos.y
            // Deadband cutoff: eliminates subpixel vibration/jitter when cursor rests
            if abs(dx) < 0.25 && abs(dy) < 0.25 {
                currentPos.x = targetX
                currentPos.y = targetY
            } else {
                currentPos.x += dx * factor
                currentPos.y += dy * factor
            }
        }

        // ── 4. Apply WindowFrame with Zero Animation Lag ────────────────
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        panel.setFrameOrigin(currentPos)
        CATransaction.commit()

        placeCaption(near: currentPos, baseSize: collapsedSize)
    }

    private func updateHoverVisuals(isHovered: Bool) {
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.18
            ctx.timingFunction = CAMediaTimingFunction(name: .easeOut)
            if isHovered {
                outerAura.layer?.transform = CATransform3DMakeScale(1.10, 1.10, 1.0)
                outerAura.layer?.opacity = 0.85
                innerCore.layer?.transform = CATransform3DMakeScale(1.06, 1.06, 1.0)
            } else {
                outerAura.layer?.transform = CATransform3DIdentity
                outerAura.layer?.opacity = 0.50
                innerCore.layer?.transform = CATransform3DIdentity
            }
        }
    }

    private func placeCaption(near baseOrigin: NSPoint, baseSize: NSSize) {
        guard captionPanel != nil, captionPanel.alphaValue > 0 else { return }
        let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let capSize = captionPanel.frame.size
        var cx = baseOrigin.x + baseSize.width + 10
        var cy = baseOrigin.y + (baseSize.height - capSize.height) / 2

        if cx + capSize.width > screen.maxX - 10 {
            cx = baseOrigin.x - capSize.width - 10
        }
        cx = min(max(cx, screen.minX + 8), screen.maxX - capSize.width - 8)
        cy = min(max(cy, screen.minY + 8), screen.maxY - capSize.height - 8)

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        captionPanel.setFrameOrigin(NSPoint(x: cx, y: cy))
        CATransaction.commit()
    }

    // MARK: - Expand / Collapse

    private func setExpanded(_ wantExpanded: Bool) {
        guard expanded != wantExpanded else { return }
        expanded = wantExpanded

        let targetSize = expanded ? expandedSize : collapsedSize
        let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        var origin = panel.frame.origin

        if expanded {
            // Anchor around current position, clamped inside screen
            origin.y -= (expandedSize.height - collapsedSize.height)
            origin.x = min(max(origin.x, screen.minX + 8), screen.maxX - expandedSize.width - 8)
            origin.y = min(max(origin.y, screen.minY + 8), screen.maxY - expandedSize.height - 8)
        }

        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.22
            ctx.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            panel.setFrame(NSRect(origin: origin, size: targetSize), display: true)
            rootView.frame = NSRect(origin: .zero, size: targetSize)
        }

        dotContainer.isHidden = expanded
        hudCard.isHidden = !expanded
        panel.hasShadow = expanded

        if expanded {
            NSApp.activate(ignoringOtherApps: true)
            panel.makeKeyAndOrderFront(nil)
            panel.makeFirstResponder(field)
        }
    }

    @objc private func collapseAction() {
        setExpanded(false)
    }

    // MARK: - Daemon Polling & Auto-Shutdown Watchdog

    private func poll() {
        let url = base.appendingPathComponent("api/status")
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.2
        URLSession.shared.dataTask(with: req) { [weak self] data, response, error in
            guard let self = self else { return }
            let httpOk = (response as? HTTPURLResponse)?.statusCode == 200
            guard error == nil, httpOk, let data = data,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                DispatchQueue.main.async {
                    self.missedPolls += 1
                    // Auto-terminate cleanly when FixO daemon exits
                    if (self.hasConnected && self.missedPolls >= 3) || (!self.hasConnected && self.missedPolls >= 24) {
                        NSApp.terminate(nil)
                    }
                }
                return
            }
            DispatchQueue.main.async {
                self.hasConnected = true
                self.missedPolls = 0
                self.apply(json)
            }
        }.resume()
    }

    private func apply(_ json: [String: Any]) {
        let state = (json["state"] as? String) ?? "idle"
        let reply = (json["last_reply"] as? String) ?? ""

        if state != currentState {
            currentState = state
            updateStateColors(for: state)
        }

        if let beacon = json["beacon"] as? [String: Any],
           let bx = beacon["x"] as? Int,
           let by = beacon["y"] as? Int,
           let ts = beacon["ts"] as? Double,
           ts > lastBeaconTs {
            lastBeaconTs = ts
            showBeacon(cgX: CGFloat(bx), cgY: CGFloat(by))
        }

        guard !reply.isEmpty, reply != shownReply else { return }
        shownReply = reply
        showCaption(reply)
    }

    private func updateStateColors(for state: String) {
        let coreColor: NSColor
        let haloColor: NSColor
        let statusText: String

        switch state {
        case "listening":
            coreColor = NSColor(calibratedRed: 1.0, green: 0.60, blue: 0.08, alpha: 0.98) // Solar Amber
            haloColor = NSColor(calibratedRed: 1.0, green: 0.60, blue: 0.08, alpha: 0.30)
            statusText = "FixO • Listening…"
        case "thinking":
            coreColor = NSColor(calibratedRed: 0.58, green: 0.38, blue: 1.0, alpha: 0.98) // Royal Violet
            haloColor = NSColor(calibratedRed: 0.58, green: 0.38, blue: 1.0, alpha: 0.30)
            statusText = "FixO • Thinking…"
        case "speaking":
            coreColor = NSColor(calibratedRed: 0.18, green: 0.84, blue: 0.45, alpha: 0.98) // Emerald Green
            haloColor = NSColor(calibratedRed: 0.18, green: 0.84, blue: 0.45, alpha: 0.30)
            statusText = "FixO • Guiding"
        default:
            // Electric Cyan-Blue
            coreColor = NSColor(calibratedRed: 0.05, green: 0.50, blue: 1.0, alpha: 0.98)
            haloColor = NSColor(calibratedRed: 0.05, green: 0.50, blue: 1.0, alpha: 0.22)
            statusText = "FixO • Ready"
        }

        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.25
            innerCore.layer?.backgroundColor = coreColor.cgColor
            innerCore.layer?.shadowColor = coreColor.cgColor
            outerAura.layer?.backgroundColor = haloColor.cgColor
            statusDot.layer?.backgroundColor = coreColor.cgColor
            hudCard.layer?.borderColor = coreColor.withAlphaComponent(0.55).cgColor
        }
        statusLabel.stringValue = statusText
    }

    private func showCaption(_ text: String) {
        let trimmed = text.count > 120 ? String(text.prefix(119)) + "…" : text
        captionLabel.stringValue = trimmed
        captionPanel.alphaValue = 1.0
        placeCaption(near: currentPos, baseSize: collapsedSize)
        fadeTimer?.invalidate()
        fadeTimer = Timer.scheduledTimer(withTimeInterval: 5.5, repeats: false) { [weak self] _ in
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.4
                self?.captionPanel.alphaValue = 0.0
            }
        }
    }

    private func showBeacon(cgX: CGFloat, cgY: CGFloat) {
        let screenHeight = NSScreen.main?.frame.height ?? 900
        let appKitY = screenHeight - cgY
        let origin = NSPoint(x: cgX - 22, y: appKitY - 22)
        beaconPanel.setFrameOrigin(origin)
        beaconPanel.alphaValue = 1.0
        beaconHideTimer?.invalidate()
        beaconHideTimer = Timer.scheduledTimer(withTimeInterval: 4.0, repeats: false) { [weak self] _ in
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.4
                self?.beaconPanel.alphaValue = 0.0
            }
        }
    }

    // MARK: - Action Triggers

    @objc private func guideScreenAction() {
        setExpanded(false)
        showCaption("Reading screen to guide your cursor…")
        post(path: "api/chat", body: ["text": "Where should I click next on this screen?"])
    }

    @objc private func explainScreenAction() {
        setExpanded(false)
        showCaption("Inspecting screen…")
        post(path: "api/chat", body: ["text": "Describe what is on my screen right now"])
    }

    @objc private func checkErrorsAction() {
        setExpanded(false)
        showCaption("Checking build errors…")
        post(path: "api/chat", body: ["text": "Show me the build errors"])
    }

    @objc private func listenAction() {
        setExpanded(false)
        post(path: "api/listen", body: [:])
    }

    @objc private func submitField() {
        let text = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        field.stringValue = ""
        guard !text.isEmpty else { return }
        setExpanded(false)
        showCaption("Working on: \(text)")
        post(path: "api/chat", body: ["text": text])
    }

    private func post(path: String, body: [String: String]) {
        var request = URLRequest(url: base.appendingPathComponent(path))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        URLSession.shared.dataTask(with: request).resume()
    }
}

final class KeyablePanel: NSPanel {
    override var canBecomeKey: Bool { true }
}

final class DotClickView: NSView {
    var onClick: (() -> Void)?

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool {
        true
    }

    /// O(1) Circular hit test: only intercepts clicks within a 16px radius from center.
    /// All clicks outside this circle immediately pass through to windows below!
    override func hitTest(_ point: NSPoint) -> NSView? {
        let center = NSPoint(x: bounds.midX, y: bounds.midY)
        let dist = hypot(point.x - center.x, point.y - center.y)
        if dist <= 16 {
            return self
        }
        return nil
    }

    override func mouseDown(with event: NSEvent) {
        // Subtle click pulse within bounds (no clipping)
        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.10
            self.layer?.transform = CATransform3DMakeScale(1.10, 1.10, 1.0)
        }) {
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.10
                self.layer?.transform = CATransform3DIdentity
            }
            self.onClick?()
        }
    }
}

let app = NSApplication.shared
let companion = Companion()
app.delegate = companion
app.setActivationPolicy(.accessory)
app.run()
