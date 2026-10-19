// FixONative/Sources/main.swift
import AppKit
import Foundation

class AppDelegate: NSObject, NSApplicationDelegate {
    /// The globe needs to start FixO listening, and it is not the app's delegate.
    static weak var shared: AppDelegate?

    private var statusItem: NSStatusItem!
    private let glowManager = ScreenGlowManager.shared
    private let audioEngine = NativeAudioEngine()
    private var isGlowActive = false
    private var isAudioActive = false
    private var socketSource: DispatchSourceRead?
    private var listenDeadline: DispatchWorkItem?
    private var micMenuItem: NSMenuItem?

    var manualGlowActive: Bool { isGlowActive }

    func applicationDidFinishLaunching(_ notification: Notification) {
        AppDelegate.shared = self
        // Run as accessory app: no Dock icon, never steals window focus
        NSApp.setActivationPolicy(.accessory)

        setupStatusBar()
        setupUnixSocketServer()

        // The microphone feeds the same daemon socket as the globe: one
        // connection, one ear, one transcript stream.
        audioEngine.onBufferReceived = { pcm in FixoLink.shared.sendAudio(pcm) }

        // Re-announce listening state whenever the daemon WebSocket reconnects
        FixoLink.shared.onLinkUp = { [weak self] in
            guard let self = self, self.isAudioActive else { return }
            FixoLink.shared.send(["type": "fixo_listen", "mode": "push_to_talk"])
        }

        // Link to the daemon at launch and stay hidden until asked to open, so a
        // spoken "god's eye view" lands in a native window instead of mounting a
        // second globe inside the browser tab.
        _ = GevViewport.shared

        NSLog("[FixO Native] Microphone permission: \(NativeAudioEngine.permissionState()).")
        NSLog("[FixO Native] Daemon & Menu Bar controller initialized.")

        // Automatically start listening at launch so FixO hears commands immediately
        startAlwaysOnListening()
    }

    func startAlwaysOnListening() {
        guard !isAudioActive else { return }
        let begin = {
            do {
                try self.audioEngine.startCapture()
                self.isAudioActive = true
                self.micMenuItem?.title = "Mute Microphone"
                FixoLink.shared.send(["type": "fixo_listen", "mode": "push_to_talk"])
                NSLog("[FixO Native] Continuous microphone listening active.")
            } catch {
                NSLog("[FixO Native] Cannot open the microphone: \(error)")
            }
        }
        if NativeAudioEngine.permissionState() == "authorized" {
            begin()
        } else {
            NSApp.activate(ignoringOtherApps: true)
            NativeAudioEngine.requestPermission { granted in
                if granted { begin() } else { NSLog("[FixO Native] Microphone denied.") }
            }
        }
    }

    /// Push-to-talk / explicit command trigger: ensure mic is capturing and highlight glow.
    func startListening(seconds: TimeInterval = 10) {
        listenDeadline?.cancel()
        listenDeadline = nil
        if !isAudioActive {
            startAlwaysOnListening()
        } else {
            FixoLink.shared.send([
                "type": "fixo_listen",
                "mode": "push_to_talk",
                "seconds": seconds,
            ])
        }
        glowManager.activate()
        let stop = DispatchWorkItem { [weak self] in
            guard let self = self else { return }
            if !self.isGlowActive { self.glowManager.deactivate() }
        }
        listenDeadline = stop
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds, execute: stop)
    }

    func stopListening() {
        listenDeadline?.cancel()
        listenDeadline = nil
        guard isAudioActive else { return }
        isAudioActive = false
        audioEngine.stopCapture()
        micMenuItem?.title = "Unmute Microphone"
        FixoLink.shared.send(["type": "fixo_listen", "off": true])
        if !isGlowActive { glowManager.deactivate() }
        NSLog("[FixO Native] Microphone muted.")
    }

    private func setupStatusBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = statusItem.button {
            button.title = "⚡ FixO"
            button.toolTip = "FixO Native Assistant"
        }

        let menu = NSMenu()
        menu.addItem(NSMenuItem(title: "FixO Native: Active", action: nil, keyEquivalent: ""))
        menu.addItem(NSMenuItem.separator())

        let glowItem = NSMenuItem(title: "Toggle Screen Perimeter Glow", action: #selector(toggleGlow), keyEquivalent: "g")
        glowItem.target = self
        menu.addItem(glowItem)

        let audioItem = NSMenuItem(title: "Mute Microphone", action: #selector(listenOnce), keyEquivalent: "l")
        audioItem.target = self
        menu.addItem(audioItem)
        self.micMenuItem = audioItem

        let gevItem = NSMenuItem(title: "Open God's Eye View", action: #selector(toggleGev), keyEquivalent: "e")
        gevItem.target = self
        menu.addItem(gevItem)

        menu.addItem(NSMenuItem.separator())
        let quitItem = NSMenuItem(title: "Quit FixO Native", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu
    }

    @objc private func toggleGlow() {
        isGlowActive.toggle()
        if isGlowActive {
            glowManager.activate()
            NSLog("[FixO Native] Screen Perimeter Glow activated.")
        } else {
            glowManager.deactivate()
            NSLog("[FixO Native] Screen Perimeter Glow deactivated.")
        }
    }

    @objc private func listenOnce() {
        if isAudioActive { stopListening() } else { startAlwaysOnListening() }
    }

    @objc private func toggleGev() {
        let viewport = GevViewport.shared
        if viewport.isVisible {
            viewport.retire()
        } else {
            viewport.present()
        }
    }

    @objc private func quitApp() {
        stopListening()
        glowManager.deactivate()
        NSApp.terminate(nil)
    }

    private func setupUnixSocketServer() {
        let socketPath = "/tmp/fixo_glow.sock"
        unlink(socketPath)

        let serverFd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard serverFd >= 0 else { return }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let maxLen = MemoryLayout.size(ofValue: addr.sun_path)
        withUnsafeMutablePointer(to: &addr.sun_path.0) { ptr in
            _ = socketPath.withCString { strncpy(ptr, $0, maxLen - 1) }
        }

        let addrLen = socklen_t(MemoryLayout<sockaddr_un>.size)
        let bindRes = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                Darwin.bind(serverFd, saPtr, addrLen)
            }
        }

        guard bindRes == 0 else {
            close(serverFd)
            return
        }

        Darwin.listen(serverFd, 5)

        let queue = DispatchQueue(label: "com.fixo.glow_socket", qos: .userInteractive)
        let source = DispatchSource.makeReadSource(fileDescriptor: serverFd, queue: queue)
        self.socketSource = source

        source.setEventHandler { [weak self] in
            guard let self = self else { return }
            var clientAddr = sockaddr_un()
            var clientLen = socklen_t(MemoryLayout<sockaddr_un>.size)
            let clientFd = withUnsafeMutablePointer(to: &clientAddr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                    Darwin.accept(serverFd, saPtr, &clientLen)
                }
            }

            if clientFd >= 0 {
                var buffer = [UInt8](repeating: 0, count: 256)
                let bytesRead = read(clientFd, &buffer, buffer.count - 1)
                if bytesRead > 0 {
                    let cmd = String(decoding: buffer[0..<bytesRead], as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                    DispatchQueue.main.async {
                        if cmd.contains("listen") {
                            // Push-to-talk from the daemon or a script: opens the
                            // ear for a fixed window rather than leaving it hot.
                            self.startListening(seconds: 8)
                        } else if cmd.contains("stop_listen") || cmd.contains("quiet") {
                            self.stopListening()
                        } else if cmd.contains("activate") || cmd.contains("on") || cmd.contains("wake") {
                            self.glowManager.activate()
                            self.isGlowActive = true
                        } else if cmd.contains("deactivate") || cmd.contains("off") || cmd.contains("sleep") {
                            self.glowManager.deactivate()
                            self.isGlowActive = false
                        }
                    }
                }
                close(clientFd)
            }
        }

        source.resume()
    }
}

@main
public struct FixONativeMain {
    public static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.run()
    }
}
