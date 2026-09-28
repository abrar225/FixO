// FixONative/Sources/main.swift
import AppKit
import Foundation

class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem!
    private let glowManager = ScreenGlowManager.shared
    private let audioEngine = NativeAudioEngine()
    private var isGlowActive = false
    private var isAudioActive = false
    private var socketSource: DispatchSourceRead?

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Run as accessory app: no Dock icon, never steals window focus
        NSApp.setActivationPolicy(.accessory)

        setupStatusBar()
        setupUnixSocketServer()

        // Link to the daemon at launch and stay hidden until asked to open, so a
        // spoken "god's eye view" lands in a native window instead of mounting a
        // second globe inside the browser tab.
        _ = GevViewport.shared

        NSLog("[FixO Native] Microphone permission: \(NativeAudioEngine.permissionState()).")
        NSLog("[FixO Native] Daemon & Menu Bar controller initialized.")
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

        let audioItem = NSMenuItem(title: "Toggle CoreAudio Capture", action: #selector(toggleAudio), keyEquivalent: "a")
        audioItem.target = self
        menu.addItem(audioItem)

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

    @objc private func toggleAudio() {
        isAudioActive.toggle()
        guard isAudioActive else {
            audioEngine.stopCapture()
            NSLog("[FixO Native] Audio capture stopped.")
            return
        }
        let state = NativeAudioEngine.permissionState()
        guard state != "authorized" else { startCapture(); return }
        NativeAudioEngine.requestPermission { granted in
            NSLog("[FixO Native] Microphone was \(state); granted=\(granted)")
            if granted { self.startCapture() } else { self.isAudioActive = false }
        }
    }

    private func startCapture() {
        do {
            try audioEngine.startCapture()
            NSLog("[FixO Native] Native 16kHz audio capture started.")
        } catch {
            NSLog("[FixO Native] Audio capture error: \(error)")
            isAudioActive = false
        }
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
        glowManager.deactivate()
        audioEngine.stopCapture()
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
                        if cmd.contains("activate") || cmd.contains("on") || cmd.contains("wake") {
                            self?.glowManager.activate()
                            self?.isGlowActive = true
                        } else if cmd.contains("deactivate") || cmd.contains("off") || cmd.contains("sleep") {
                            self?.glowManager.deactivate()
                            self?.isGlowActive = false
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
