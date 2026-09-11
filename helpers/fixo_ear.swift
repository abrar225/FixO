// fixo_ear — FixO streaming speech-recognition ear daemon (Phase 1.1)
//
// Contract:
//   fixo_ear stream [--locale en-GB] [--silence-ms 600]
//       stdin  = raw PCM, signed 16-bit LE, 16 kHz, mono (no header)
//       stdout = JSON lines (one event per line)
//       stderr = human logs
//
//   fixo_ear file <path> [--locale en-GB] [--realtime]
//       transcribe an audio file, same JSON-line output
//
// Events:
//   {"type":"ready","locale":...,"silence_ms":...,"stable_ms":...}
//   {"type":"partial","text":"..."}
//   {"type":"word","text":" Open","conf":0.99,"t":0.30,"dur":0.54}
//   {"type":"utterance_end","text":"...","avg_conf":...,"min_conf":...,"words":[...],"reason":"silence|eof"}
//   {"type":"error","code":"...","message":"..."}
//
// Validated against docs/spike-speech-analyzer.md (macOS 26 SDK, Swift 6.3).

import Foundation
import AVFoundation
import CoreMedia
import Speech

// MARK: - CLI parsing

nonisolated(unsafe) var localeId = "en-GB"
nonisolated(unsafe) var silenceMs = Double(ProcessInfo.processInfo.environment["FIXO_EAR_SILENCE_MS"] ?? "600") ?? 600
// Phase 4.1: early flush when the partial is stable AND ends with terminal
// punctuation (saves ~350 ms on complete short commands; the full silence
// window remains the ceiling for hesitant speech).
nonisolated(unsafe) var stableMs = Double(ProcessInfo.processInfo.environment["FIXO_EAR_STABLE_MS"] ?? "250") ?? 250
nonisolated(unsafe) var realtime = false
nonisolated(unsafe) var mode = ""
nonisolated(unsafe) var filePath = ""

let argv = Array(CommandLine.arguments.dropFirst())
var i = 0
while i < argv.count {
    switch argv[i] {
    case "stream": mode = "stream"
    case "file":
        mode = "file"
        guard i + 1 < argv.count else { elog("missing file path"); exit(2) }
        i += 1; filePath = argv[i]
    case "--locale": i += 1; localeId = argv.count > i ? argv[i] : "en-GB"
    case "--silence-ms": i += 1; silenceMs = argv.count > i ? (Double(argv[i]) ?? 600) : 600
    case "--stable-ms": i += 1; stableMs = argv.count > i ? (Double(argv[i]) ?? 250) : 250
    case "--realtime": realtime = true
    default: break
    }
    i += 1
}
    guard mode == "stream" || mode == "file" else {
    elog("usage: fixo_ear stream [--locale ID] [--silence-ms N] [--stable-ms N] | file <path> [--locale ID] [--realtime]")
    exit(2)
}

signal(SIGPIPE, SIG_IGN)

// MARK: - Output helpers

let outLock = NSLock()

func elog(_ s: String) {
    FileHandle.standardError.write(Data("[ear] \(s)\n".utf8))
}

func jnum(_ d: Double?) -> Any {
    guard let d, d.isFinite else { return NSNull() }
    return d as NSNumber
}

func emit(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj) else { return }
    outLock.lock()
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data("\n".utf8))
    outLock.unlock()
}

// MARK: - Engine

struct WordEvent {
    let text: String
    let conf: Double?
    let t: Double
    let dur: Double
    let alts: [String]
}

final class DoneFlag: @unchecked Sendable {
    private var v = false
    private let lock = NSLock()
    func set() { lock.lock(); v = true; lock.unlock() }
    func isSet() -> Bool { lock.lock(); defer { lock.unlock() }; return v }
}

@MainActor
final class Ear {
    let transcriber: SpeechTranscriber
    let analyzer: SpeechAnalyzer
    let silenceNs: UInt64
    let stableNs: UInt64
    var words: [WordEvent] = []
    var flushTask: Task<Void, Never>?
    var resultsTask: Task<Void, Never>?

    private init(transcriber: SpeechTranscriber, analyzer: SpeechAnalyzer) {
        self.transcriber = transcriber
        self.analyzer = analyzer
        self.silenceNs = UInt64(silenceMs * 1_000_000)
        self.stableNs = UInt64(stableMs * 1_000_000)
    }

    static func make() async -> Ear? {
        let wanted = Locale(identifier: localeId)
        guard let resolved = await SpeechTranscriber.supportedLocale(equivalentTo: wanted) else {
            emit(["type": "error", "code": "locale", "message": "no supported locale equivalent to \(localeId)"])
            return nil
        }
        let transcriber = SpeechTranscriber(
            locale: resolved,
            transcriptionOptions: [],
            reportingOptions: [.volatileResults, .alternativeTranscriptions, .fastResults],
            attributeOptions: [.audioTimeRange, .transcriptionConfidence])
        guard await AssetInventory.status(forModules: [transcriber]) != .unsupported else {
            emit(["type": "error", "code": "assets", "message": "speech assets unsupported for \(resolved.identifier)"])
            return nil
        }
        let analyzer = SpeechAnalyzer(
            modules: [transcriber],
            options: .init(priority: .userInitiated, modelRetention: .lingering))
        elog("locale resolved \(localeId) -> \(resolved.identifier)")
        return Ear(transcriber: transcriber, analyzer: analyzer)
    }

    func consumeResults() -> Task<Void, Never> {
        let task = Task {
            do {
                for try await r in transcriber.results {
                    if (try? r.isFinal) == true {
                        let plain = String(r.text.characters)
                        var confs: [Double] = []
                        for run in r.text.runs {
                            if let c = run.attributes[AttributeScopes.SpeechAttributes.ConfidenceAttribute.self] {
                                confs.append(c)
                            }
                        }
                        let conf = confs.isEmpty ? nil : confs.reduce(0, +) / Double(confs.count)
                        let t = CMTimeGetSeconds(r.range.start)
                        let d = CMTimeGetSeconds(r.range.duration)
                        let alts = r.alternatives.map { String($0.characters) }.filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
                        emit(["type": "word", "text": plain, "conf": jnum(conf), "t": jnum(t), "dur": jnum(d),
                              "alts": alts])
                        words.append(WordEvent(text: plain, conf: conf, t: t, dur: d, alts: alts))
                        scheduleFlush()
                    } else {
                        emit(["type": "partial", "text": String(r.text.characters)])
                    }
                }
            } catch {
                if !Task.isCancelled {
                    emit(["type": "error", "code": "results", "message": "\(error)"])
                }
            }
        }
        resultsTask = task
        return task
    }

    func scheduleFlush() {
        // Phase 4.1 adaptive endpointing: the flush delay adapts to whether
        // the accumulated text looks like a complete sentence (terminal
        // punctuation on the last finalized word). Mid-sentence pauses keep
        // the full silence window; completed sentences flush early.
        flushTask?.cancel()
        let complete = words.last.map {
            let t = $0.text.trimmingCharacters(in: .whitespaces)
            return t.hasSuffix(".") || t.hasSuffix("?") || t.hasSuffix("!")
        } ?? false
        let fast = stableMs > 0 && stableMs < silenceMs && complete
        let ns = fast ? stableNs : silenceNs
        let reason = fast ? "stable" : "silence"
        flushTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: ns)
            guard !Task.isCancelled else { return }
            self?.flushUtterance(reason: reason)
        }
    }

    func flushUtterance(reason: String) {
        flushTask?.cancel()
        flushTask = nil
        guard !words.isEmpty else { return }
        let text = words.map(\.text).joined()
            .replacingOccurrences(of: "  ", with: " ")
            .trimmingCharacters(in: .whitespaces)
        let confs = words.compactMap(\.conf)
        let avg = confs.isEmpty ? nil : confs.reduce(0, +) / Double(confs.count)
        let arr: [[String: Any]] = words.map {
            ["text": $0.text, "conf": jnum($0.conf), "t": jnum($0.t), "dur": jnum($0.dur), "alts": $0.alts]
        }
        emit([
            "type": "utterance_end", "text": text,
            "avg_conf": jnum(avg),
            "min_conf": jnum(confs.min()),
            "words": arr, "reason": reason,
        ])
        words.removeAll()
    }

    func finishAndFlush() async {
        // finalize+drain can hang forever when zero audio was ever fed (the
        // analyzer never starts). Run it detached (cooperative pool, not the
        // main actor) and poll a completion flag with a 5 s deadline so the
        // daemon always exits.
        let analyzer = self.analyzer
        let resultsTask = self.resultsTask
        let done = DoneFlag()
        Task.detached(priority: .userInitiated) {
            try? await analyzer.finalizeAndFinishThroughEndOfInput()
            await resultsTask?.value
            done.set()
        }
        let deadline = Date().addingTimeInterval(5)
        while !done.isSet() && Date() < deadline {
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        flushUtterance(reason: "eof")
    }
}

// MARK: - PCM helpers

func targetFormat(for transcriber: SpeechTranscriber) async -> AVAudioFormat? {
    await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
}

func makeInt16Buffer(_ data: Data, fmt: AVAudioFormat) -> AVAudioPCMBuffer? {
    let frames = data.count / 2
    guard frames > 0,
          let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(frames)),
          let ch = buf.int16ChannelData else { return nil }
    data.withUnsafeBytes { raw in
        if let base = raw.baseAddress { memcpy(ch[0], base, data.count) }
    }
    buf.frameLength = AVAudioFrameCount(frames)
    return buf
}

// MARK: - stream mode (stdin PCM -> analyzer)

@MainActor
func runStream() async {
    guard let ear = await Ear.make() else { exit(3) }
    guard let fmt = await targetFormat(for: ear.transcriber),
          fmt.sampleRate == 16000, fmt.channelCount == 1,
          fmt.commonFormat == .pcmFormatInt16 else {
        emit(["type": "error", "code": "format", "message": "analyzer target is not 16k mono s16le"])
        exit(3)
    }
    let (stream, cont) = AsyncStream<AnalyzerInput>.makeStream(of: AnalyzerInput.self)
    _ = ear.consumeResults()
    do {
        try await ear.analyzer.start(inputSequence: stream)
    } catch {
        emit(["type": "error", "code": "start", "message": "\(error)"])
        exit(4)
    }
    emit(["type": "ready", "locale": ear.transcriber.selectedLocales.first?.identifier ?? localeId,
          "silence_ms": silenceMs as NSNumber, "stable_ms": stableMs as NSNumber])

    let stdinFD = FileHandle.standardInput
    let chunkBytes = 1280  // 40 ms @ 16 kHz s16le mono
    DispatchQueue.global(qos: .userInteractive).async {
        var pending = Data()
        while true {
            let data = stdinFD.availableData
            if data.isEmpty { break }  // EOF
            pending.append(data)
            while pending.count >= chunkBytes {
                let slice = pending.subdata(in: 0..<chunkBytes)
                pending.removeSubrange(0..<chunkBytes)
                if let b = makeInt16Buffer(slice, fmt: fmt) { cont.yield(AnalyzerInput(buffer: b)) }
            }
        }
        if !pending.isEmpty, let b = makeInt16Buffer(pending, fmt: fmt) {
            cont.yield(AnalyzerInput(buffer: b))
        }
        cont.finish()
        Task { @MainActor in
            await ear.finishAndFlush()
            exit(0)
        }
    }
    try? await Task.sleep(nanoseconds: .max)
}

// MARK: - file mode (WAV/AIFF -> analyzer, same event stream)
// Uses the analyzer's own file pipeline (spike-validated at ~22x realtime);
// manual fast-feed starves the processing loop and is intentionally avoided.

@MainActor
func runFile() async {
    guard let ear = await Ear.make() else { exit(3) }
    let url = URL(fileURLWithPath: filePath)
    guard let file = try? AVAudioFile(forReading: url) else {
        emit(["type": "error", "code": "input", "message": "cannot open \(filePath)"])
        exit(2)
    }
    _ = ear.consumeResults()
    emit(["type": "ready", "locale": ear.transcriber.selectedLocales.first?.identifier ?? localeId,
          "silence_ms": silenceMs as NSNumber, "stable_ms": stableMs as NSNumber])
    let t0 = Date()
    do {
        try await ear.analyzer.start(inputAudioFile: file, finishAfterFile: true)
    } catch {
        emit(["type": "error", "code": "start", "message": "\(error)"])
        exit(4)
    }
    await ear.finishAndFlush()
    elog("file done: wall=\(String(format: "%.2f", t0.distance(to: Date())))s")
    exit(0)
}

if mode == "stream" {
    await runStream()
} else {
    await runFile()
}
