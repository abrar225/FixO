// FixONative/Sources/ScreenBorderOverlay.swift
import AppKit
import QuartzCore

public final class ScreenBorderGlowWindow: NSPanel {
    public init(targetScreen: NSScreen) {
        super.init(
            contentRect: targetScreen.frame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        self.isOpaque = false
        self.backgroundColor = .clear
        self.level = .screenSaver           // Renders on top of all application windows
        self.ignoresMouseEvents = true     // 100% click-through
        self.collectionBehavior = [
            .canJoinAllSpaces,             // Remains visible across virtual desktop spaces
            .fullScreenAuxiliary,          // Displays over native full-screen applications
            .stationary
        ]
        self.hasShadow = false
        self.contentView = AnimatedPerimeterGlowView(frame: targetScreen.frame)
    }
}

public final class AnimatedPerimeterGlowView: NSView {
    private let gradientLayer = CAGradientLayer()
    private let shapeMask = CAShapeLayer()
    private let innerLaserLayer = CAShapeLayer()

    // Siri / Apple Intelligence inspired electric spectrum
    private let neonCGColors = [
        NSColor(red: 0.15, green: 0.55, blue: 1.00, alpha: 1.0).cgColor, // Electric Azure
        NSColor(red: 0.65, green: 0.15, blue: 1.00, alpha: 1.0).cgColor, // Royal Violet
        NSColor(red: 1.00, green: 0.20, blue: 0.50, alpha: 1.0).cgColor, // Hot Magenta
        NSColor(red: 0.15, green: 0.85, blue: 0.80, alpha: 1.0).cgColor, // Neon Turquoise
        NSColor(red: 0.15, green: 0.55, blue: 1.00, alpha: 1.0).cgColor  // Loop back
    ]

    public override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        self.wantsLayer = true
        setupGlow()
    }

    public required init?(coder: NSCoder) {
        super.init(coder: coder)
        self.wantsLayer = true
        setupGlow()
    }

    private func setupGlow() {
        guard let rootLayer = self.layer else { return }

        // Conic/Angular Gradient for 360-degree perimeter sweep
        gradientLayer.type = .conic
        gradientLayer.colors = neonCGColors
        gradientLayer.startPoint = CGPoint(x: 0.5, y: 0.5)
        gradientLayer.endPoint = CGPoint(x: 0.5, y: 0.0)
        gradientLayer.frame = bounds

        // Create rounded rectangle perimeter path
        let borderPath = CGPath(
            roundedRect: bounds.insetBy(dx: 4, dy: 4),
            cornerWidth: 16,
            cornerHeight: 16,
            transform: nil
        )

        // Diffuse outer bloom mask (lineWidth 7, shadow/blur 14)
        shapeMask.path = borderPath
        shapeMask.fillColor = NSColor.clear.cgColor
        shapeMask.strokeColor = NSColor.white.cgColor
        shapeMask.lineWidth = 7.0
        shapeMask.lineJoin = .round
        gradientLayer.mask = shapeMask

        // Outer bloom filter
        rootLayer.shadowColor = NSColor(red: 0.15, green: 0.55, blue: 1.00, alpha: 1.0).cgColor
        rootLayer.shadowRadius = 14.0
        rootLayer.shadowOpacity = 0.85
        rootLayer.shadowOffset = .zero

        // High-intensity inner laser core
        innerLaserLayer.path = borderPath
        innerLaserLayer.fillColor = NSColor.clear.cgColor
        innerLaserLayer.strokeColor = NSColor(red: 0.15, green: 0.85, blue: 0.80, alpha: 0.95).cgColor
        innerLaserLayer.lineWidth = 2.5
        innerLaserLayer.shadowRadius = 2.0
        innerLaserLayer.shadowOpacity = 1.0
        innerLaserLayer.shadowOffset = .zero

        rootLayer.addSublayer(gradientLayer)
        rootLayer.addSublayer(innerLaserLayer)

        startAnimations()
    }

    public override func layout() {
        super.layout()
        gradientLayer.frame = bounds
        let borderPath = CGPath(
            roundedRect: bounds.insetBy(dx: 4, dy: 4),
            cornerWidth: 16,
            cornerHeight: 16,
            transform: nil
        )
        shapeMask.path = borderPath
        innerLaserLayer.path = borderPath
    }

    private func startAnimations() {
        // Continuous 360-degree angular gradient rotation
        let rotationAnimation = CABasicAnimation(keyPath: "transform.rotation.z")
        rotationAnimation.fromValue = 0.0
        rotationAnimation.toValue = Double.pi * 2.0
        rotationAnimation.duration = 3.0
        rotationAnimation.repeatCount = .infinity
        rotationAnimation.isRemovedOnCompletion = false
        gradientLayer.add(rotationAnimation, forKey: "neonRotation")

        // Smooth breathing/pulse intensity
        let pulseAnimation = CABasicAnimation(keyPath: "opacity")
        pulseAnimation.fromValue = 0.85
        pulseAnimation.toValue = 1.0
        pulseAnimation.duration = 1.2
        pulseAnimation.autoreverses = true
        pulseAnimation.repeatCount = .infinity
        pulseAnimation.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        pulseAnimation.isRemovedOnCompletion = false
        gradientLayer.add(pulseAnimation, forKey: "neonPulse")
    }
}

public final class ScreenGlowManager {
    public static let shared = ScreenGlowManager()
    private var activeWindows: [ScreenBorderGlowWindow] = []

    public init() {}

    public func activate() {
        DispatchQueue.main.async {
            self.deactivate()
            for screen in NSScreen.screens {
                let window = ScreenBorderGlowWindow(targetScreen: screen)
                window.orderFrontRegardless()
                self.activeWindows.append(window)
            }
        }
    }

    public func deactivate() {
        DispatchQueue.main.async {
            self.activeWindows.forEach { $0.close() }
            self.activeWindows.removeAll()
        }
    }
}

#if !MULTI_FILE
@main
public struct ScreenBorderOverlayMain {
    public static func main() {
        // Standalone verification entrypoint
        let manager = ScreenGlowManager.shared
        _ = manager
        print("ScreenBorderOverlay initialized successfully.")
    }
}
#endif
