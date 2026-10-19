import AppKit
import CoreGraphics
import Foundation
import Vision

struct ScreenElement: Codable {
    let text: String
    let x: Int
    let y: Int
    let w: Int
    let h: Int
}

func mainScreenSize() -> CGSize {
    if let screen = NSScreen.main {
        return screen.frame.size
    }
    let bounds = CGDisplayBounds(CGMainDisplayID())
    return bounds.size
}

func currentCursorTopLeft() -> CGPoint {
    if let ev = CGEvent(source: nil) {
        return ev.location
    }
    let screen = mainScreenSize()
    let loc = NSEvent.mouseLocation
    return CGPoint(x: loc.x, y: screen.height - loc.y)
}

func smoothMove(to target: CGPoint, steps: Int = 12, durationUs: useconds_t = 120_000) {
    let start = currentCursorTopLeft()
    let stepDelay = durationUs / useconds_t(max(steps, 1))
    for i in 1...max(steps, 1) {
        let t = CGFloat(i) / CGFloat(max(steps, 1))
        // Ease-out cubic interpolation for natural cursor motion
        let eased = 1.0 - pow(1.0 - t, 3.0)
        let nx = start.x + (target.x - start.x) * eased
        let ny = start.y + (target.y - start.y) * eased
        let pt = CGPoint(x: nx, y: ny)
        CGWarpMouseCursorPosition(pt)
        if let moveEvent = CGEvent(
            mouseEventSource: nil,
            mouseType: .mouseMoved,
            mouseCursorPosition: pt,
            mouseButton: .left
        ) {
            moveEvent.post(tap: .cghidEventTap)
        }
        usleep(stepDelay)
    }
    CGAssociateMouseAndMouseCursorPosition(1)
}

func clickAt(point: CGPoint) {
    smoothMove(to: point)
    usleep(30_000)
    if let down = CGEvent(
        mouseEventSource: nil,
        mouseType: .leftMouseDown,
        mouseCursorPosition: point,
        mouseButton: .left
    ), let up = CGEvent(
        mouseEventSource: nil,
        mouseType: .leftMouseUp,
        mouseCursorPosition: point,
        mouseButton: .left
    ) {
        down.post(tap: .cghidEventTap)
        usleep(35_000)
        up.post(tap: .cghidEventTap)
    }
}

func runOCR(imagePath: String?) -> [ScreenElement] {
    let screenSize = mainScreenSize()
    let tmpPath = imagePath ?? "/tmp/fixo_screen_ocr_\(ProcessInfo.processInfo.processIdentifier).png"
    let shouldCleanup = (imagePath == nil)
    defer {
        if shouldCleanup {
            try? FileManager.default.removeItem(atPath: tmpPath)
        }
    }

    if imagePath == nil {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        proc.arguments = ["-x", "-m", tmpPath]
        try? proc.run()
        proc.waitUntilExit()
    }

    guard let nsImage = NSImage(contentsOfFile: tmpPath),
          let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        return []
    }

    var results: [ScreenElement] = []
    let request = VNRecognizeTextRequest { req, _ in
        guard let observations = req.results as? [VNRecognizedTextObservation] else { return }
        for obs in observations {
            guard let candidate = obs.topCandidates(1).first else { continue }
            let rawText = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
            if rawText.isEmpty { continue }
            let box = obs.boundingBox
            // Vision boundingBox has origin at bottom-left (0..1, 0..1).
            // CoreGraphics cursor coordinates have origin at top-left.
            let w = box.width * screenSize.width
            let h = box.height * screenSize.height
            let centerX = (box.origin.x + box.width / 2.0) * screenSize.width
            let centerY = (1.0 - (box.origin.y + box.height / 2.0)) * screenSize.height
            results.append(
                ScreenElement(
                    text: rawText,
                    x: Int(centerX.rounded()),
                    y: Int(centerY.rounded()),
                    w: Int(w.rounded()),
                    h: Int(h.rounded())
                )
            )
        }
    }
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    try? handler.perform([request])
    return results
}

let args = CommandLine.arguments
let cmd = args.count > 1 ? args[1].lowercased() : "ocr"

switch cmd {
case "ocr":
    let pathArg = args.count > 2 ? args[2] : nil
    let elements = runOCR(imagePath: pathArg)
    if let data = try? JSONEncoder().encode(elements),
       let json = String(data: data, encoding: .utf8) {
        print(json)
    } else {
        print("[]")
    }

case "move":
    guard args.count >= 4,
          let x = Double(args[2]),
          let y = Double(args[3]) else {
        fputs("Usage: fixo_screen_helper move <x> <y>\n", stderr)
        exit(1)
    }
    smoothMove(to: CGPoint(x: x, y: y))
    print("{\"ok\":true,\"x\":\(Int(x)),\"y\":\(Int(y))}")

case "click":
    guard args.count >= 4,
          let x = Double(args[2]),
          let y = Double(args[3]) else {
        fputs("Usage: fixo_screen_helper click <x> <y>\n", stderr)
        exit(1)
    }
    clickAt(point: CGPoint(x: x, y: y))
    print("{\"ok\":true,\"clicked\":true,\"x\":\(Int(x)),\"y\":\(Int(y))}")

case "pos":
    let pt = currentCursorTopLeft()
    print("{\"x\":\(Int(pt.x.rounded())),\"y\":\(Int(pt.y.rounded()))}")

default:
    fputs("Unknown command: \(cmd)\n", stderr)
    exit(1)
}
