// FixONative/Sources/AudioEngine.swift
import AVFoundation
import Foundation

public final class NativeAudioEngine {
    private let audioEngine = AVAudioEngine()
    public var onBufferReceived: ((Data) -> Void)?

    public init() {}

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
    }
}
