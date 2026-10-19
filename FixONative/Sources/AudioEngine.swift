// FixONative/Sources/AudioEngine.swift
import AVFoundation
import Foundation

public final class NativeAudioEngine {
    private let audioEngine = AVAudioEngine()
    public var onBufferReceived: ((Data) -> Void)?
    private var reportedSignal = false
    private var isCapturing = false
    private var configObserver: NSObjectProtocol?
    private var restartWorkItem: DispatchWorkItem?

    public init() {
        configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: audioEngine,
            queue: .main
        ) { [weak self] _ in
            self?.handleConfigurationChange()
        }
    }

    deinit {
        if let obs = configObserver {
            NotificationCenter.default.removeObserver(obs)
        }
    }

    /// TCC's answer as a word. This is why the app is a bundle: an unbundled
    /// binary is never asked, and capture then yields silence that looks like a
    /// working microphone.
    public static func permissionState() -> String {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return "authorized"
        case .denied: return "denied"
        case .restricted: return "restricted"
        case .notDetermined: return "not-determined"
        @unknown default: return "unknown"
        }
    }

    public static func requestPermission(_ done: @escaping (Bool) -> Void) {
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            DispatchQueue.main.async { done(granted) }
        }
    }

    private func handleConfigurationChange() {
        guard isCapturing else { return }
        restartWorkItem?.cancel()
        let item = DispatchWorkItem { [weak self] in
            guard let self = self, self.isCapturing, !self.audioEngine.isRunning else { return }
            NSLog("[Audio] Engine stopped after hardware configuration change; restarting microphone tap...")
            self.audioEngine.inputNode.removeTap(onBus: 0)
            self.reportedSignal = false
            do {
                try self.installAndStartTap()
                NSLog("[Audio] Microphone tap recovered after device change.")
            } catch {
                NSLog("[Audio] Failed to restart microphone tap after device change: \(error)")
            }
        }
        restartWorkItem = item
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5, execute: item)
    }

    public func startCapture() throws {
        isCapturing = true
        try installAndStartTap()
    }

    private func installAndStartTap() throws {
        let inputNode = audioEngine.inputNode
        let nativeFormat = inputNode.outputFormat(forBus: 0)
        guard nativeFormat.sampleRate > 0, nativeFormat.channelCount > 0 else {
            throw NSError(domain: "FixOAudio", code: -1, userInfo: [NSLocalizedDescriptionKey: "Invalid input format"])
        }

        // 16kHz, 16-bit, Single-Channel Mono Format
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: 16000,
            channels: 1,
            interleaved: true
        ) else { return }

        guard let converter = AVAudioConverter(from: nativeFormat, to: targetFormat) else {
            throw NSError(domain: "FixOAudio", code: -2, userInfo: [NSLocalizedDescriptionKey: "Cannot create AVAudioConverter"])
        }

        let ratio = targetFormat.sampleRate / nativeFormat.sampleRate

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: nativeFormat) { [weak self] buffer, _ in
            guard let self = self, buffer.frameLength > 0 else { return }
            let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 32
            guard let convertedBuffer = AVAudioPCMBuffer(
                pcmFormat: targetFormat,
                frameCapacity: capacity
            ) else { return }

            converter.reset()
            var error: NSError?
            var consumed = false
            converter.convert(to: convertedBuffer, error: &error) { _, outStatus in
                if consumed {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                consumed = true
                outStatus.pointee = .haveData
                return buffer
            }

            if let channelData = convertedBuffer.int16ChannelData, convertedBuffer.frameLength > 0 {
                if !self.reportedSignal {
                    self.reportedSignal = true
                    let frames = Int(convertedBuffer.frameLength)
                    let samples = channelData[0]
                    var peak: Int16 = 0
                    for i in 0..<frames { peak = max(peak, abs(samples[i])) }
                    NSLog("[Audio] capture delivering \(frames) frames, peak \(peak)/32767")
                }
                let data = Data(
                    bytes: channelData[0],
                    count: Int(convertedBuffer.frameLength) * MemoryLayout<Int16>.size
                )
                self.onBufferReceived?(data)
            }
        }

        audioEngine.prepare()
        try audioEngine.start()
    }

    public func stopCapture() {
        isCapturing = false
        restartWorkItem?.cancel()
        restartWorkItem = nil
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        reportedSignal = false
    }
}
