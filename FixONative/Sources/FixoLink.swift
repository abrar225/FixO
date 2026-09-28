// FixONative/Sources/FixoLink.swift
//
// The app's single connection to the FixO daemon.
//
// One socket, on purpose. /ws/voice is per-connection, and the daemon treats each
// connection as a separate conversation with its own ear and its own viewport
// host. A second socket would mean two microphones transcribing the same room and
// two globes competing for one command.
//
// Every callback is delivered on the main queue. That is not politeness: WebKit
// deliberately kills the process if a WKWebView is touched off the main thread,
// and URLSessionWebSocketTask delivers on its own background queue.

import Foundation

final class FixoLink {
    static let shared = FixoLink()

    var onFrame: (([String: Any]) -> Void)?
    var onLinkUp: (() -> Void)?
    /// The daemon forgot us. Consumers that announced themselves once need to
    /// know, or they will sit on a registration nobody has any record of.
    var onLinkDown: (() -> Void)?

    private let url: URL
    private var task: URLSessionWebSocketTask?
    private var session: URLSession?
    private var reconnectDelay: TimeInterval = 4

    private init() {
        let env = ProcessInfo.processInfo.environment
        url = URL(string: env["FIXO_WS"] ?? "ws://127.0.0.1:8340/ws/voice")!
    }

    var connected: Bool { task != nil }

    func start() {
        connect()
    }

    // MARK: - Sending

    func send(_ payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let json = String(data: data, encoding: .utf8) else { return }
        deliver { socket in
            socket.send(.string(json)) { error in
                if let error = error { NSLog("[Link] send failed: \(error.localizedDescription)") }
            }
        }
    }

    /// One raw s16le 16 kHz mono frame from the microphone.
    func sendAudio(_ pcm: Data) {
        deliver { socket in socket.send(.data(pcm)) { _ in } }
    }

    private func deliver(_ block: @escaping (URLSessionWebSocketTask) -> Void) {
        DispatchQueue.main.async {
            guard let socket = self.task else { return }
            block(socket)
        }
    }

    // MARK: - Receiving

    private func connect() {
        let session = URLSession(configuration: .default)
        self.session = session
        let socket = session.webSocketTask(with: url)
        task = socket
        socket.resume()
        NSLog("[Link] connected to \(url.absoluteString)")
        onLinkUp.map { cb in DispatchQueue.main.async { cb() } }
        receive()
    }

    private func receive() {
        task?.receive { [weak self] result in
            guard let self = self else { return }
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    NSLog("[Link] dropped: \(error.localizedDescription) — retrying in \(Int(self.reconnectDelay))s")
                    self.task?.cancel()
                    self.task = nil
                    self.onLinkDown?()
                    let delay = self.reconnectDelay
                    self.reconnectDelay = min(self.reconnectDelay * 2, 30)
                    DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                        self.connect()
                    }
                case .success(let message):
                    self.reconnectDelay = 4
                    if case .string(let text) = message,
                       let data = text.data(using: .utf8),
                       let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                        self.onFrame?(obj)
                    }
                    self.receive()
                }
            }
        }
    }
}
