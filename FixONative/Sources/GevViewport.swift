// FixONative/Sources/GevViewport.swift
//
// Hosts God's Eye View in a real window instead of a browser iframe, and speaks
// FixO's wire protocol on the daemon's behalf.
//
// GEV's own bridge (patches/gev-tactical-bridge.patch) talks postMessage to
// `window.parent`. In a WKWebView there is no parent frame — `window.parent`
// *is* `window` — so `window.postMessage` is wrapped once at document start:
// anything the globe sends outward goes to Swift, and anything Swift injects
// falls through to the real postMessage so GEV's own listener still fires.
// GEV needs no second patch for either host.

import AppKit
import AVFoundation
import WebKit

private let bridgeScript = """
(() => {
  if (window.__fixoBridgeInstalled) return;
  window.__fixoBridgeInstalled = true;
  const onward = window.postMessage.bind(window);
  window.postMessage = function (msg, origin) {
    try {
      if (msg && msg.source === 'gods_eye_view'
          && window.webkit && window.webkit.messageHandlers.fixoBridge) {
        window.webkit.messageHandlers.fixoBridge.postMessage(msg);
        return;
      }
    } catch (e) {}
    return onward(msg, origin);
  };
})();
"""

/// The browser tab has an AudioContext; a native window has to play its own
/// speech or FixO answers commands in silence. The daemon sends whole WAV files,
/// which AVAudioPlayer takes directly.
final class SpeechPlayer {
    private var player: AVAudioPlayer?

    func play(base64Wav: String) {
        guard let data = Data(base64Encoded: base64Wav),
              let made = try? AVAudioPlayer(data: data) else { return }
        player = made
        made.play()
    }
}

final class GevViewport: NSObject, WKScriptMessageHandler, WKNavigationDelegate, NSWindowDelegate {
    static let shared = GevViewport()

    private let pageURL: URL
    private let socketURL: URL
    private var web: WKWebView!
    private var window: NSWindow?
    private var socket: URLSessionWebSocketTask?
    private var showing = false
    private var pageReady = false
    private var announced = false
    private var chips: [[String: Any]] = []
    private var chipBar: NSView?
    private var chipStack: NSStackView?
    private let speech = SpeechPlayer()

    private override init() {
        let env = ProcessInfo.processInfo.environment
        pageURL = URL(string: env["GEV_URL"] ?? "http://localhost:4173/")!
        socketURL = URL(string: env["FIXO_WS"] ?? "ws://127.0.0.1:8340/ws/voice")!
        super.init()
        buildWebView()
        connect()
    }

    // MARK: - WebView

    private func buildWebView() {
        let cfg = WKWebViewConfiguration()
        cfg.userContentController.addUserScript(
            WKUserScript(source: bridgeScript, injectionTime: .atDocumentStart, forMainFrameOnly: true)
        )
        cfg.userContentController.add(self, name: "fixoBridge")
        cfg.preferences.setValue(true, forKey: "developerExtrasEnabled")

        web = WKWebView(frame: NSRect(x: 0, y: 0, width: 1280, height: 800), configuration: cfg)
        web.navigationDelegate = self
        web.allowsBackForwardNavigationGestures = false
        web.load(URLRequest(url: pageURL))
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == "fixoBridge",
              let body = message.body as? [String: Any] else { return }
        switch body["type"] as? String {
        case "gev_ready":
            notePageReady()
        case "gev_response":
            // The globe answers with gev_response; the daemon awaits gev_result.
            var frame: [String: Any] = [
                "type": "gev_result",
                "id": body["id"] as? String ?? "",
                "ok": body["ok"] as? Bool ?? false,
            ]
            if let result = body["result"] { frame["result"] = result }
            if let error = body["error"] { frame["error"] = error }
            send(frame)
        default:
            send(body)
        }
    }

    // The globe only ever becomes a host once its own engine says it is armed.
    func webView(_ view: WKWebView, didFinish navigation: WKNavigation!) {
        NSLog("[GEV] viewport loaded \(pageURL.absoluteString)")
    }

    func webView(_ view: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        NSLog("[GEV] viewport failed to load: \(error.localizedDescription)")
    }

    private func inject(_ payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let json = String(data: data, encoding: .utf8) else { return }
        web.evaluateJavaScript("window.postMessage(\(json), '*');", completionHandler: nil)
    }

    // MARK: - Window

    private func ensureWindow() -> NSWindow {
        if let existing = window { return existing }
        let made = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1280, height: 800),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        made.title = "God's Eye View — FixO"
        made.isReleasedWhenClosed = false
        made.center()
        made.delegate = self
        let container = NSView(frame: NSRect(x: 0, y: 0, width: 1280, height: 800))
        web.frame = container.bounds
        web.autoresizingMask = [.width, .height]
        container.addSubview(web)
        made.contentView = container
        buildChipBar(in: container)
        window = made
        return made
    }

    /// Recommended commands, floating over the bottom of the globe. The daemon
    /// only offers commands the engine can actually execute, so a chip is never
    /// a lie — and it is the fastest way to teach someone what the globe does.
    private func buildChipBar(in parent: NSView) {
        let bar = NSVisualEffectView()
        bar.material = .hudWindow
        bar.state = .active
        bar.blendingMode = .withinWindow
        bar.wantsLayer = true
        bar.layer?.cornerRadius = 16
        bar.layer?.masksToBounds = true
        bar.translatesAutoresizingMaskIntoConstraints = false
        bar.isHidden = true

        let stack = NSStackView()
        stack.orientation = .horizontal
        stack.spacing = 8
        stack.alignment = .centerY
        stack.translatesAutoresizingMaskIntoConstraints = false
        let caption = NSTextField(labelWithString: "TRY SAYING")
        caption.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .semibold)
        caption.textColor = .secondaryLabelColor
        bar.addSubview(caption)
        bar.addSubview(stack)

        parent.addSubview(bar)
        NSLayoutConstraint.activate([
            bar.centerXAnchor.constraint(equalTo: parent.centerXAnchor),
            bar.bottomAnchor.constraint(equalTo: parent.bottomAnchor, constant: -20),
            caption.leadingAnchor.constraint(equalTo: bar.leadingAnchor, constant: 14),
            caption.centerYAnchor.constraint(equalTo: stack.centerYAnchor),
            stack.leadingAnchor.constraint(equalTo: caption.trailingAnchor, constant: 10),
            stack.trailingAnchor.constraint(equalTo: bar.trailingAnchor, constant: -14),
            stack.topAnchor.constraint(equalTo: bar.topAnchor, constant: 9),
            bar.bottomAnchor.constraint(equalTo: stack.bottomAnchor, constant: -9),
        ])
        chipBar = bar
        chipStack = stack
        renderChips()  // the daemon may have offered some before this window existed
    }

    private func renderChips() {
        chipStack?.arrangedSubviews.forEach { $0.removeFromSuperview() }
        for (index, chip) in chips.enumerated() {
            let title = chip["label"] as? String ?? chip["action"] as? String ?? "Command"
            let button = NSButton(title: title, target: self, action: #selector(chipTapped(_:)))
            button.bezelStyle = .inline
            button.tag = index
            button.toolTip = "\(chip["action"] as? String ?? "")"
            chipStack?.addArrangedSubview(button)
        }
        chipBar?.isHidden = chips.isEmpty
        if !chips.isEmpty {
            let names = chips.compactMap { $0["label"] as? String }
            // attached=false would mean the bar was built but never joined a
            // live window — i.e. chips nobody can see.
            NSLog("[GEV] chips: \(names.joined(separator: " | ")) attached=\(chipBar?.window != nil)")
        }
    }

    @objc private func chipTapped(_ sender: NSButton) {
        guard chips.indices.contains(sender.tag) else { return }
        let chip = chips[sender.tag]
        send([
            "type": "gev_invoke",
            "action": chip["action"] as? String ?? "",
            "args": chip["args"] as? [String: Any] ?? [:],
        ])
        sender.isEnabled = false
        sender.alphaValue = 0.35
    }

    var isVisible: Bool { showing }

    func present() {
        let w = ensureWindow()
        showing = true
        NSApp.setActivationPolicy(.regular)
        w.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        NSLog("[GEV] viewport window presented")
        guard pageReady else { return }
        inject(["source": "fixo_jarvis", "type": "gev_resume"])
        // Claiming is what a visible window is for: retire() gave the globe up.
        send(["type": "gev_ready"])
    }

    func retire() {
        showing = false
        chipBar?.isHidden = true
        if pageReady { inject(["source": "fixo_jarvis", "type": "gev_pause"]) }
        window?.orderOut(nil)
        NSApp.setActivationPolicy(.accessory)
        // Hand the globe back so the next command is not spent on a window
        // nobody is looking at. The listener registration stands: we can still
        // be asked to open it.
        if pageReady { send(["type": "gev_host_release"]) }
        NSLog("[GEV] viewport window retired")
    }

    func windowWillClose(_ notification: Notification) {
        guard showing else { return }
        retire()  // also hands the globe back
    }

    // MARK: - Daemon link

    private func connect() {
        let session = URLSession(configuration: .default)
        let task = session.webSocketTask(with: socketURL)
        socket = task
        task.resume()
        receive()
        NSLog("[GEV] linked to \(socketURL.absoluteString)")
    }

    private func receive() {
        socket?.receive { [weak self] result in
            guard let self = self else { return }
            // URLSession delivers on a background queue. WebKit treats a call
            // from anywhere but the main thread as fatal, so everything below
            // crosses over first.
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    NSLog("[GEV] link dropped: \(error.localizedDescription) — retrying in 4s")
                    self.socket?.cancel()
                    self.socket = nil
                    self.pageReady = false
                    self.announced = false
                    DispatchQueue.main.asyncAfter(deadline: .now() + 4) { self.connect() }
                case .success(let message):
                    if case .string(let text) = message { self.handle(text) }
                    self.receive()
                }
            }
        }
    }

    private func handle(_ text: String) {
        guard let data = text.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = obj["type"] as? String else { return }

        // The daemon greets every new connection, which is the only reliable
        // "the link is up" signal URLSessionWebSocketTask gives us. Announce
        // ourselves once per connection: willing to host, not yet hosting.
        if !announced, type == "status" || type == "stt_mode" {
            announced = true
            send(["type": "gev_host_listen"])
            if pageReady { notePageReady() }  // the daemon restarted, not us
        }

        switch type {
        case "gev_command", "gev_pause", "gev_resume":
            var payload = obj
            payload["source"] = "fixo_jarvis"
            inject(payload)
        case "gev_viewport":
            guard ((obj["host"] as? String) ?? "self") == "self" else { return }
            if (obj["mode"] as? String) == "core" { retire() } else { present() }
        case "gev_suggestions":
            chips = (obj["suggestions"] as? [[String: Any]]) ?? []
            renderChips()
            var payload = obj
            payload["source"] = "fixo_jarvis"
            inject(payload)
        case "audio":
            if let wav = obj["data"] as? String { speech.play(base64Wav: wav) }
        default:
            break
        }
    }

    private func send(_ payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let json = String(data: data, encoding: .utf8) else { return }
        socket?.send(.string(json)) { error in
            if let error = error { NSLog("[GEV] send failed: \(error.localizedDescription)") }
        }
    }

    /// Called by the page bridge when GEV reports the engine armed.
    func notePageReady() {
        pageReady = true
        if showing {
            send(["type": "gev_ready"])
        } else {
            // Idle cost: a globe nobody can look at should not be rendering.
            inject(["source": "fixo_jarvis", "type": "gev_pause"])
        }
    }
}
