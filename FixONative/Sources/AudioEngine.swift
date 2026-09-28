// FixONative/Sources/AudioEngine.swift
import AVFoundation
import Foundation

public final class NativeAudioEngine {
    private let audioEngine = AVAudioEngine()
    public var onBufferReceived: ((Data) -> Void)?
    private var reportedSignal = false

    public init() {}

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

    public func startCapture() throws {
        let inputNode = audioEngine.inputNode
        let nativeFormat = inputNode.outputFormat(forBus: 0)

        // 16kHz, 16-bit, Single-Channel Mono Format
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: 16000,
            channels: 1,
            interleaved: true
        ) else { return }

        guard let converter = AVAudioConverter(from: nativeFormat, to: targetFormat) else {
            fatalError("Cannot create AVAudioConverter to 16kHz PCM")
        }

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: nativeFormat) { [weak self] buffer, _ in
            guard let self = self else { return }
            guard let convertedBuffer = AVAudioPCMBuffer(
                pcmFormat: targetFormat,
                frameCapacity: AVAudioFrameCount(targetFormat.sampleRate * 0.1)
            ) else { return }

            var error: NSError?
            converter.convert(to: convertedBuffer, error: &error) { inNumPackets, outStatus in
                outStatus.pointee = .haveData
                return buffer
            }

            if let channelData = convertedBuffer.int16ChannelData {
                // A tap can be running and still deliver silence — that is what
                // a denied or muted microphone looks like from here, and it is
                // otherwise indistinguishable from a working one.
                if !reportedSignal, convertedBuffer.frameLength > 0 {
                    reportedSignal = true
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
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        reportedSignal = false
    }
}
