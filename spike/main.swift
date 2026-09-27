// FixO Phase 1.0 SPIKE — throwaway validation of the macOS 26 Speech framework
// (SpeechAnalyzer / SpeechTranscriber / SpeechDetector / AssetInventory).
// NOT production code. Output feeds docs/spike-speech-analyzer.md.
//
// Usage:
//   ear_spike assets
//   ear_spike file  <audio.wav>
//   ear_spike live  <audio.wav> [hotword ...]

import Foundation
import AVFoundation
import CoreMedia
import Speech

func emit(_ s: String) { print(s); fflush(stdout) }

// MARK: - Transcriber factory

func makeTranscriber() -> SpeechTranscriber {
    SpeechTranscriber(
        locale: Locale(identifier: "en-US"),
        transcriptionOptions: [],
        reportingOptions: [.volatileResults, .alternativeTranscriptions, .fastResults],
        attributeOptions: [.audioTimeRange, .transcriptionConfidence]
    )
}

func dumpTranscription(_ r: SpeechTranscriber.Result, tag: String) {
    let plain = String(r.text.characters)
    var confs: [Double] = []
    for run in r.text.runs {
        if let c = run.attributes[AttributeScopes.SpeechAttributes.ConfidenceAttribute.self] { confs.append(c) }
    }
    let start = CMTimeGetSeconds(r.range.start)
    let dur = CMTimeGetSeconds(r.range.duration)
    let confStr = confs.map { String(format: "%.2f", $0) }.joined(separator: ",")
    let alts = r.alternatives.map { "\"\(String($0.characters))\"" }.joined(separator: " | ")
    emit("\(tag) final=\(r.isFinal) t=[\(String(format: "%.2f", start))+\(String(format: "%.2f", dur))s] conf=[\(confStr)] text=\"\(plain)\"\(alts.isEmpty ? "" : " alts=[\(alts)]")")
}

// MARK: - assets

func runAssets() async throws {
    emit("SpeechTranscriber.isAvailable = \(SpeechTranscriber.isAvailable)")
    let supported = await SpeechTranscriber.supportedLocales.map(\.identifier)
    emit("supportedLocales (\(supported.count)): \(supported.prefix(30).joined(separator: ","))")
    let installed = await SpeechTranscriber.installedLocales.map(\.identifier)
    emit("installedLocales: \(installed.joined(separator: ","))")

    let t = makeTranscriber()
    let status = await AssetInventory.status(forModules: [t])
    emit("asset status for en-US transcriber: \(status)")
    if status == .supported {
        emit("asset downloadable — creating install request (not downloading in spike)")
        let req = try await AssetInventory.assetInstallationRequest(supporting: [t])
        emit("request object: \(req == nil ? "nil" : "ok")")
    }
}

// MARK: - file-based analysis

func runFile(url: URL) async throws {
    let t = makeTranscriber()
    let analyzer = SpeechAnalyzer(modules: [t])
    let audioFile = try AVAudioFile(forReading: url)
    emit("input: \(url.lastPathComponent) format=\(audioFile.processingFormat.description) frames=\(audioFile.length)")

    let t0 = Date()
    var partials = 0, finals = 0
    let collect = Task {
        for try await r in t.results {
            if r.isFinal { finals += 1 } else { partials += 1 }
            dumpTranscription(r, tag: "FILE")
        }
        return (partials, finals)
    }
    try await analyzer.start(inputAudioFile: audioFile, finishAfterFile: true)
    let counts = try await collect.value
    emit("FILE-DONE partials=\(counts.0) finals=\(counts.1) wall=\(String(format: "%.2f", t0.distance(to: Date())))s")
}

// MARK: - live streaming analysis (the fixo_ear pattern)

func runLive(url: URL, hotwords: [String]) async throws {
    let t = makeTranscriber()
    let detector = SpeechDetector(detectionOptions: .init(sensitivityLevel: .medium), reportResults: true)
    let modules: [any SpeechModule] = [t, detector]

    let context = AnalysisContext()
    if !hotwords.isEmpty { context.contextualStrings[.general] = hotwords }

    let analyzer = SpeechAnalyzer(modules: modules, options: .init(priority: .userInitiated, modelRetention: .whileInUse))
    try await analyzer.setContext(context)

    let targetFmt = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: modules)
    emit("target format: \(targetFmt?.description ?? "nil")")
    guard let targetFmt else { emit("LIVE-FAIL no compatible format"); return }

    let (stream, cont) = AsyncStream<AnalyzerInput>.makeStream(of: AnalyzerInput.self)

    let t0 = Date()
    var partials = 0, finals = 0
    let collectT = Task {
        for try await r in t.results {
            if r.isFinal { finals += 1 } else { partials += 1 }
            dumpTranscription(r, tag: "LIVE")
        }
        return (partials, finals)
    }
    let collectD = Task {
        emit("DETECT-LOOP started")
        for try await d in detector.results {
            emit("DETECT t=\(String(format: "%.2f", CMTimeGetSeconds(d.range.start))) dur=\(String(format: "%.2f", CMTimeGetSeconds(d.range.duration))) speech=\(d.speechDetected)")
        }
        emit("DETECT-LOOP ended")
    }

    try await analyzer.start(inputSequence: stream)

    // Read file, convert, and feed in ~40 ms chunks with real-time pacing.
    let file = try AVAudioFile(forReading: url)
    guard let conv = AVAudioConverter(from: file.processingFormat, to: targetFmt) else {
        emit("LIVE-FAIL converter init"); return
    }
    let srcChunk = AVAudioFrameCount(4096)
    guard let srcBuf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: srcChunk) else { return }
    let dstBuf = AVAudioPCMBuffer(pcmFormat: targetFmt, frameCapacity: AVAudioFrameCount(targetFmt.sampleRate * 0.5))!

    var pts = CMTime.zero
    while file.framePosition < file.length {
        try file.read(into: srcBuf, frameCount: srcChunk)
        var consumed = false
        let st = conv.convert(to: dstBuf, error: nil) { _, outStatus in
            if consumed { outStatus.pointee = .noDataNow; return nil }
            consumed = true
            outStatus.pointee = .haveData
            return srcBuf
        }
        guard st != .error, dstBuf.frameLength > 0 else { break }
        let dur = CMTime(seconds: Double(dstBuf.frameLength) / targetFmt.sampleRate, preferredTimescale: 1_000_000)
        cont.yield(AnalyzerInput(buffer: dstBuf))
        pts = CMTimeAdd(pts, dur)
        let wallTarget = t0.addingTimeInterval(pts.seconds)
        let sleep = wallTarget.timeIntervalSinceNow
        if sleep > 0 { try? await Task.sleep(nanoseconds: UInt64(sleep * 1e9)) }
    }
    emit("LIVE fed \(String(format: "%.2f", pts.seconds))s of audio in \(String(format: "%.2f", t0.distance(to: Date())))s wall")
    cont.finish()
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    let counts = try await collectT.value
    try? await Task.sleep(nanoseconds: 1_500_000_000)
    collectD.cancel()
    emit("LIVE-DONE partials=\(counts.0) finals=\(counts.1)")
}

// MARK: - detector standalone

func runDetect(url: URL) async throws {
    let detector = SpeechDetector(detectionOptions: .init(sensitivityLevel: .medium), reportResults: true)
    let analyzer = SpeechAnalyzer(modules: [detector])
    let audioFile = try AVAudioFile(forReading: url)
    let collect = Task {
        var n = 0
        for try await d in detector.results {
            n += 1
            emit("DETECT final=\(try? d.isFinal) t=\(String(format: "%.2f", CMTimeGetSeconds(d.range.start))) dur=\(String(format: "%.2f", CMTimeGetSeconds(d.range.duration))) speech=\(d.speechDetected)")
        }
        return n
    }
    try await analyzer.start(inputAudioFile: audioFile, finishAfterFile: true)
    let n = try await collect.value
    emit("DETECT-DONE events=\(n)")
}

// MARK: - main

let args = CommandLine.arguments
do {
    switch args.count > 1 ? args[1] : "" {
    case "assets": try await runAssets()
    case "file" where args.count > 2: try await runFile(url: URL(fileURLWithPath: args[2]))
    case "detect" where args.count > 2: try await runDetect(url: URL(fileURLWithPath: args[2]))
    case "live" where args.count > 2: try await runLive(url: URL(fileURLWithPath: args[2]), hotwords: Array(args.dropFirst(3)))
    default:
        emit("usage: ear_spike assets | file <wav> | detect <wav> | live <wav> [hotword...]")
        exit(2)
    }
} catch {
    emit("SPIKE-ERROR: \(error)")
    exit(1)
}
