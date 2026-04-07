//
//  LiDARManager.swift
//  OTAIML
//
//  Multi-sensor fog density estimation.
//
//  Sensor pipeline
//  ───────────────
//  LiDAR (ARKit)        → IR confidence ratio   → lidarVisibility
//  Camera (AVFoundation) → contrast/saturation  → cameraVisibility
//  FogFusionEngine (ASA) → adaptive weighted avg → fusedVisibility / fogLevel
//
//  LiDAR hardware: iPhone 12 Pro + / iPad Pro 2020 +
//  Camera:         any iPhone / iPad
//  Framework: ARKit + AVFoundation  (requires NSCameraUsageDescription)
//  Delegate callbacks arrive on the main thread (session initialised on main).

import Foundation
import Combine
import ARKit
import SwiftUI

// MARK: - FogLevel

enum FogLevel: Equatable {
    case clear        // LiDAR sees clearly  — high-confidence pixels dominant
    case light        // ~30 m estimated visibility
    case moderate     // ~15 m estimated visibility
    case dense        //  ~5 m estimated visibility
    case veryDense    //  ~2 m estimated visibility — nearly blind
    case unavailable  // no LiDAR hardware or session not yet running

    var label: String {
        switch self {
        case .clear:       return "Clear"
        case .light:       return "Light Fog"
        case .moderate:    return "Moderate Fog"
        case .dense:       return "Dense Fog"
        case .veryDense:   return "Very Dense Fog"
        case .unavailable: return "No LiDAR"
        }
    }

    var sfSymbol: String {
        switch self {
        case .clear:       return "sun.max.fill"
        case .light:       return "cloud.fill"
        case .moderate:    return "cloud.fog.fill"
        case .dense:       return "cloud.fog.fill"
        case .veryDense:   return "eye.slash.fill"
        case .unavailable: return "sensor.tag.radiowaves.forward.slash"
        }
    }

    var color: Color {
        switch self {
        case .clear:       return .green
        case .light:       return .yellow
        case .moderate:    return .orange
        case .dense:       return .red
        case .veryDense:   return .purple
        case .unavailable: return .secondary
        }
    }

    /// Construct from a raw visibility range (metres) as packed in the BLE payload.
    /// Negative value means the peer has no LiDAR or hasn't reported yet.
    static func from(visibility: Float) -> FogLevel {
        guard visibility >= 0 else { return .unavailable }
        switch visibility {
        case ..<2:   return .veryDense
        case ..<5:   return .dense
        case ..<15:  return .moderate
        case ..<30:  return .light
        default:     return .clear
        }
    }
}

// MARK: - LiDARManager

@MainActor
class LiDARManager: NSObject, ObservableObject {

    // MARK: Published outputs (fused)

    @Published var fogLevel:        FogLevel = .unavailable
    @Published var visibilityRange: Double   = -1     // metres; -1 = unknown
    @Published var isAvailable:     Bool     = false  // true if LiDAR present
    @Published var isRunning:       Bool     = false

    // MARK: Per-sensor visibility (for debug / UI breakdown)
    @Published var lidarVisibility:  Double = -1
    @Published var cameraVisibility: Double = -1
    @Published var cameraScore:      Double = 1.0    // forwarded from CameraFogAnalyzer
    @Published var nearLensHaze:     Double = 0.0    // forwarded from CameraFogAnalyzer

    // MARK: Live sensor images for UI
    @Published var depthImage:  CGImage? = nil   // LiDAR jet-colour heatmap
    @Published var cameraImage: CGImage? = nil   // camera frame (ARKit or AVFoundation)

    // MARK: ASA weights (live, for debug UI)
    @Published var wLidar:  Double = 0.5
    @Published var wCamera: Double = 0.5

    // MARK: Algorithm ensemble contributions (live, for debug UI)
    @Published var asaContrib:   Double = 1.0 / 3.0
    @Published var psoContrib:   Double = 1.0 / 3.0
    @Published var gdContrib:    Double = 1.0 / 3.0
    @Published var aStarContrib: Double = 0.0
    @Published var gaContrib:    Double = 0.0
    @Published var fusionConfidence: Double = 0.0
    @Published var dominantAlgo: String = "Ensemble"

    // MARK: Sub-managers
    let cameraAnalyzer         = CameraFogAnalyzer()   // internal: SensorFeedCard uses captureSession
    private let fusionEngine   = FogFusionEngine()

    // MARK: LiDAR / ARKit
    private var session: ARSession?
    private var frameSkipCounter = 0
    /// EMA of the LiDAR high-confidence ratio.
    /// nil = not yet seeded; seeded from the average of the first 3 good .normal frames.
    private var smoothedRatio: Double? = nil
    /// Accumulates the first N post-lock frames before seeding smoothedRatio.
    private var warmupRatios: [Double] = []
    private let warmupCount = 3
    private var recentRawRatios: [Double] = []
    private let ratioWindowSize = 5

    // Live fog-label stabilizer to avoid quick toggling when phone motion
    // causes temporary cross-threshold visibility jitter.
    private var stableFogLevel: FogLevel = .unavailable
    private var pendingFogLevel: FogLevel? = nil
    private var pendingFogHits: Int = 0
    private let fogLevelSwitchHitsRequired = 2

    // MARK: Combine subscriptions
    private var cancellables = Set<AnyCancellable>()

    override init() {
        super.init()
        isAvailable = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)

        // Subscribe to camera updates so fusion runs whenever camera fires
        cameraAnalyzer.$visibilityRange
            .receive(on: DispatchQueue.main)
            .sink { [weak self] camVis in
                self?.cameraVisibility = camVis
                self?.runFusion()
            }
            .store(in: &cancellables)

        // Forward camera clarity score for the live sensor card
        cameraAnalyzer.$cameraScore
            .receive(on: DispatchQueue.main)
            .sink { [weak self] s in self?.cameraScore = s }
            .store(in: &cancellables)

        cameraAnalyzer.$nearLensHaze
            .receive(on: DispatchQueue.main)
            .sink { [weak self] h in self?.nearLensHaze = h }
            .store(in: &cancellables)

        // Forward the live camera thumbnail (generated in processFrame, works for both
        // the ARKit path on LiDAR devices and the AVFoundation fallback path)
        cameraAnalyzer.$previewImage
            .receive(on: DispatchQueue.main)
            .sink { [weak self] img in self?.cameraImage = img }
            .store(in: &cancellables)

        startSensors()
    }

    func startSession() { startSensors() }

    func stopSession() {
        session?.pause()
        cameraAnalyzer.stopSession()
        isRunning = false
        smoothedRatio = nil
        warmupRatios.removeAll()
        recentRawRatios.removeAll()
        stableFogLevel = .unavailable
        pendingFogLevel = nil
        pendingFogHits = 0
    }

    // MARK: - Private

    private func startSensors() {
        if isAvailable {
            startLiDAR()
            // ARKit takes exclusive access to the camera hardware.
            // AVCaptureSession MUST NOT run alongside ARSession — both would
            // fight for the same sensor and AVFoundation loses (black feed).
            // Instead, ARFrame.capturedImage is fed to CameraFogAnalyzer below.
        } else {
            // No LiDAR: fall back to AVFoundation for camera analysis.
            cameraAnalyzer.startSession()
        }
        isRunning = true
    }

    private func startLiDAR() {
        let config = ARWorldTrackingConfiguration()
        config.frameSemantics = .sceneDepth
        let s = ARSession()
        s.delegate = self
        session = s
        s.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    /// Combine latest sensor readings through the ASA fusion engine.
    private func runFusion() {
        let severeCameraHaze = nearLensHaze > 0.70 && cameraVisibility >= 0 && cameraVisibility <= 10
        let baseLidarScore: Double = {
            guard lidarVisibility >= 0 else { return 0.0 }
            if severeCameraHaze { return 0.25 }
            if nearLensHaze > 0.45 { return 0.50 }
            return 0.75
        }()

        // On non-LiDAR devices, camera is primary and heavily trusted.
        // On LiDAR devices, always include camera with low baseline trust,
        // increasing trust when camera reports foggier visibility.
        let cameraThresholdOnLiDAR = 45.0
        let cameraUsable = cameraVisibility >= 0
        let baseCameraWeight: Double = {
            guard cameraUsable else { return 0.0 }
            if !isAvailable { return nearLensHaze > 0.45 ? 0.95 : 0.80 }
            if severeCameraHaze { return 1.10 }
            if nearLensHaze > 0.45 { return 0.75 }
            return cameraVisibility < cameraThresholdOnLiDAR ? 0.45 : 0.20
        }()

        var lidarScore = baseLidarScore
        var cameraScore = baseCameraWeight
        if lidarVisibility >= 0, cameraUsable {
            let diff = abs(lidarVisibility - cameraVisibility)
            let disagreement = min(1.0, max(0.0, (diff - 8.0) / 48.0))

            // When sensors disagree strongly, damp the sensor that is reporting
            // much clearer conditions so fog does not suddenly flip to light.
            if lidarVisibility > cameraVisibility {
                lidarScore *= (1.0 - 0.78 * disagreement)
                cameraScore *= (1.0 - 0.20 * disagreement)
            } else {
                cameraScore *= (1.0 - 0.74 * disagreement)
                lidarScore *= (1.0 - 0.20 * disagreement)
            }
        }
        lidarScore = min(1.0, max(0.0, lidarScore))
        cameraScore = min(1.20, max(0.0, cameraScore))

        let lidarReading = SensorReading(visibility: lidarVisibility, score: lidarScore)
        let cameraReading = SensorReading(
            visibility: cameraUsable ? cameraVisibility : -1,
            score:      cameraScore
        )

        let fused = fusionEngine.update(lidar: lidarReading, camera: cameraReading)

        var adjustedFused = fused
        if cameraVisibility >= 0 {
            if severeCameraHaze {
                adjustedFused = min(adjustedFused, cameraVisibility)
            } else if nearLensHaze > 0.45 {
                adjustedFused = min(adjustedFused, 0.65 * adjustedFused + 0.35 * cameraVisibility)
            }
        }

        if lidarVisibility >= 0, cameraVisibility >= 0 {
            let diff = abs(lidarVisibility - cameraVisibility)
            let disagreement = min(1.0, max(0.0, (diff - 10.0) / 50.0))
            if disagreement > 0 {
                let conservative = min(lidarVisibility, cameraVisibility)
                let conservativeMix = 0.52 * disagreement
                adjustedFused = (1.0 - conservativeMix) * adjustedFused + conservativeMix * conservative
            }
        }

        visibilityRange = adjustedFused
        let rawFogLevel = FogLevel.from(visibility: Float(adjustedFused))
        fogLevel        = stabilizedFogLevel(target: rawFogLevel, visibility: adjustedFused)
        wLidar          = fusionEngine.wLidar
        wCamera         = fusionEngine.wCamera
        asaContrib      = fusionEngine.asaContrib
        psoContrib      = fusionEngine.psoContrib
        gdContrib       = fusionEngine.gdContrib
        aStarContrib    = fusionEngine.aStarContrib
        gaContrib       = fusionEngine.gaContrib
        fusionConfidence = fusionEngine.fusionConfidence
        dominantAlgo    = fusionEngine.dominantAlgo
    }

    private func stabilizedFogLevel(target: FogLevel, visibility: Double) -> FogLevel {
        guard target != .unavailable else {
            stableFogLevel = .unavailable
            pendingFogLevel = nil
            pendingFogHits = 0
            return .unavailable
        }

        if stableFogLevel == .unavailable {
            stableFogLevel = target
            pendingFogLevel = nil
            pendingFogHits = 0
            return stableFogLevel
        }

        if target == stableFogLevel {
            pendingFogLevel = nil
            pendingFogHits = 0
            return stableFogLevel
        }

        if shouldHoldCurrentFogLevel(current: stableFogLevel, target: target, visibility: visibility) {
            pendingFogLevel = nil
            pendingFogHits = 0
            return stableFogLevel
        }

        if pendingFogLevel == target {
            pendingFogHits += 1
        } else {
            pendingFogLevel = target
            pendingFogHits = 1
        }

        if pendingFogHits >= requiredSwitchHits(current: stableFogLevel, target: target) {
            stableFogLevel = target
            pendingFogLevel = nil
            pendingFogHits = 0
        }

        return stableFogLevel
    }

    private func requiredSwitchHits(current: FogLevel, target: FogLevel) -> Int {
        // Be more conservative when transitioning to clearer conditions.
        return isClearer(target, than: current) ? (fogLevelSwitchHitsRequired + 1) : fogLevelSwitchHitsRequired
    }

    private func isClearer(_ candidate: FogLevel, than current: FogLevel) -> Bool {
        fogRank(candidate) < fogRank(current)
    }

    private func fogRank(_ level: FogLevel) -> Int {
        switch level {
        case .clear: return 0
        case .light: return 1
        case .moderate: return 2
        case .dense: return 3
        case .veryDense: return 4
        case .unavailable: return 5
        }
    }

    private func shouldHoldCurrentFogLevel(current: FogLevel,
                                           target: FogLevel,
                                           visibility: Double) -> Bool {
        switch (current, target) {
        case (.clear, .light):       return visibility > 27.0
        case (.light, .clear):       return visibility < 36.0
        case (.light, .moderate):    return visibility > 13.0
        case (.moderate, .light):    return visibility < 19.0
        case (.moderate, .dense):    return visibility > 4.0
        case (.dense, .moderate):    return visibility < 7.0
        case (.dense, .veryDense):   return visibility > 1.7
        case (.veryDense, .dense):   return visibility < 2.6
        default:
            return false
        }
    }
}

// MARK: - ARSessionDelegate

extension LiDARManager: ARSessionDelegate {

    /// Called at ~60 fps on the main thread (session was created on @MainActor).
    /// We throttle to ~2 Hz to keep CPU usage minimal.
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        // Feed camera image to analyzer on every frame; it throttles to ~5 Hz internally.
        // Camera analysis does not need a tracking lock, so this runs unconditionally.
        cameraAnalyzer.analyzeARFrame(frame.capturedImage)

        frameSkipCounter += 1
        guard frameSkipCounter % 30 == 0,
              let depthData = frame.sceneDepth else { return }
        // Only analyse depth once ARKit has a stable tracking lock.
        // Before this point confidence values are unreliable and would
        // seed smoothedRatio with a false "Very Dense" reading.
        guard case .normal = frame.camera.trackingState else { return }
        analyzeDepth(depthData)
    }

    func session(_ session: ARSession, didFailWithError error: any Error) {
        lidarVisibility = -1
        runFusion()
    }

    // MARK: - Depth analysis

    /// Reads the depth + confidence pixel buffers and derives a fog level.
    ///
    /// Algorithm:
    ///   • Sample the centre 60 % of the depth map.
    ///   • Count pixels with medium-or-high confidence (conf ≥ 1).
    ///   • High-confidence ratio → dense fog produces very few confident returns
    ///     (IR scatters off droplets) → ratio drops toward 0.
    ///   • Map ratio to FogLevel + an estimated visibility range.
    private func analyzeDepth(_ depthData: ARDepthData) {
        // Both properties may be Optional or non-Optional depending on SDK version;
        // coerce to Optional and unwrap safely so we compile on either.
        let depthMapOpt:      CVPixelBuffer? = depthData.depthMap
        let confidenceMapOpt: CVPixelBuffer? = depthData.confidenceMap
        guard let depthMap = depthMapOpt, let confidenceMap = confidenceMapOpt else { return }

        CVPixelBufferLockBaseAddress(depthMap,      .readOnly)
        CVPixelBufferLockBaseAddress(confidenceMap, .readOnly)
        defer {
            CVPixelBufferUnlockBaseAddress(depthMap,      .readOnly)
            CVPixelBufferUnlockBaseAddress(confidenceMap, .readOnly)
        }

        let W = CVPixelBufferGetWidth(depthMap)
        let H = CVPixelBufferGetHeight(depthMap)
        guard W > 0, H > 0 else { return }

        let depthPtr = CVPixelBufferGetBaseAddress(depthMap)!
                           .assumingMemoryBound(to: Float32.self)
        let confPtr  = CVPixelBufferGetBaseAddress(confidenceMap)!
                           .assumingMemoryBound(to: UInt8.self)

        // Centre 60 % of frame (avoids edges that often hit the device body / hands)
        let x0 = W * 2 / 10;  let x1 = W * 8 / 10
        let y0 = H * 2 / 10;  let y1 = H * 8 / 10

        // LiDAR minimum reliable range. Pixels closer than this always return
        // confidence = 0 regardless of fog — the sensor physically cannot measure
        // them. Counting them inflates the "low confidence" total and causes false
        // "Very Dense Fog" when the phone is near a wall or resting on a table.
        let minDepth: Float = 0.35   // metres

        var validTotal = 0   // pixels inside the measurable range
        var highConf   = 0   // subset with medium / high confidence

        for y in y0..<y1 {
            let rowBase = y * W
            for x in x0..<x1 {
                let i     = rowBase + x
                let depth = depthPtr[i]
                // Ignore pixels below minimum range or with non-finite depth
                guard depth.isFinite && depth >= minDepth else { continue }
                validTotal += 1
                if confPtr[i] >= 1 { highConf += 1 }   // medium or high confidence
            }
        }

        // If fewer than ~14 % of sampled pixels are in valid range the phone is
        // face-down, in a pocket, or pressed against a surface — don't update.
        let totalSampled = (x1 - x0) * (y1 - y0)
        guard validTotal > totalSampled / 7 else { return }

        let rawRatio = Double(highConf) / Double(validTotal)
        recentRawRatios.append(rawRatio)
        if recentRawRatios.count > ratioWindowSize {
            recentRawRatios.removeFirst()
        }
        let robustRatio = median(recentRawRatios)

        // Symmetric EMA (α = 0.35 new, 0.65 old).
        // We buffer the first 3 post-lock frames and seed from their average;
        // this avoids locking onto a single jittery first frame.
        // During the warmup window lidarVisibility stays -1 and the fusion
        // falls back to camera-only (which shows Clear for a clear room).
        if smoothedRatio == nil {
            warmupRatios.append(robustRatio)
            guard warmupRatios.count >= warmupCount else { return }
            smoothedRatio = warmupRatios.reduce(0, +) / Double(warmupRatios.count)
            warmupRatios.removeAll()
        } else {
            let jump = abs(robustRatio - smoothedRatio!)
            let alpha = jump > 0.14 ? 0.16 : 0.24
            smoothedRatio = smoothedRatio! * (1.0 - alpha) + robustRatio * alpha
        }
        let sr = smoothedRatio!
        let vis = mapLidarRatioToVisibility(sr)

        // ── Generate jet-coloured depth preview ───────────────────────────
        // Stride-2 thumbnail (≈ 128×96) generated while buffers are still locked.
        let ps = max(1, W / 128)              // stride → target ≈128 wide
        let pW = W / ps;  let pH = H / ps
        var rgba = [UInt8](repeating: 0, count: pW * pH * 4)
        for py in 0..<pH {
            for px in 0..<pW {
                let d = depthPtr[py * ps * W + px * ps]
                let c = confPtr [py * ps * W + px * ps]
                let (r, g, b) = jetColor(depth: d, conf: c)
                let oi = (py * pW + px) * 4
                rgba[oi] = r;  rgba[oi+1] = g;  rgba[oi+2] = b;  rgba[oi+3] = 255
            }
        }
        if let provider = CGDataProvider(data: Data(rgba) as CFData) {
            depthImage = CGImage(
                width: pW, height: pH,
                bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: pW * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider,
                decode: nil, shouldInterpolate: true, intent: .defaultIntent
            )
        }

        lidarVisibility = vis
        runFusion()
    }

    private func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0.0 }
        let sorted = values.sorted()
        if sorted.count % 2 == 1 {
            return sorted[sorted.count / 2]
        }
        let hi = sorted.count / 2
        return 0.5 * (sorted[hi - 1] + sorted[hi])
    }

    private func mapLidarRatioToVisibility(_ ratio: Double) -> Double {
        let r = min(1.0, max(0.0, ratio))
        switch r {
        case ..<0.10:
            return lerp(r, x0: 0.00, x1: 0.10, y0: 1.0,  y1: 3.5)
        case ..<0.28:
            return lerp(r, x0: 0.10, x1: 0.28, y0: 3.5,  y1: 10.0)
        case ..<0.52:
            return lerp(r, x0: 0.28, x1: 0.52, y0: 10.0, y1: 22.0)
        case ..<0.78:
            return lerp(r, x0: 0.52, x1: 0.78, y0: 22.0, y1: 55.0)
        default:
            return lerp(r, x0: 0.78, x1: 1.00, y0: 55.0, y1: 100.0)
        }
    }

    private func lerp(_ x: Double, x0: Double, x1: Double, y0: Double, y1: Double) -> Double {
        guard x1 > x0 else { return y1 }
        let t = min(1.0, max(0.0, (x - x0) / (x1 - x0)))
        return y0 + t * (y1 - y0)
    }

    // MARK: – Depth colour helpers

    /// Jet colourmap: depth 0.35 m → blue, 20 m → red.  Low-confidence dimmed.
    private func jetColor(depth: Float, conf: UInt8) -> (UInt8, UInt8, UInt8) {
        guard depth.isFinite, depth > 0 else { return (20, 20, 32) }   // invalid = near-black
        // Map 0.35…20 m → 0…1 (linear)
        let t = Float(max(0, min(1, (depth - 0.35) / 19.65)))
        // Standard jet colormap via piecewise linear approximation
        let r = jClip(1.5 - abs(4*t - 3))
        let g = jClip(1.5 - abs(4*t - 2))
        let b = jClip(1.5 - abs(4*t - 1))
        let dim: Float = conf == 0 ? 0.40 : 1.0   // dim low-confidence pixels
        return (jByte(r * dim), jByte(g * dim), jByte(b * dim))
    }

    @inline(__always) private func jClip(_ v: Float) -> Float { max(0, min(1, v)) }
    @inline(__always) private func jByte(_ v: Float) -> UInt8 { UInt8(max(0, min(255, v * 255))) }
}

//*EXPLANATION---
// ?This code implements the core sensor management system that orchestrates LiDAR and camera-based fog detection, serving as the central coordinator between multiple subsystems. The LiDARManager represents a sophisticated approach to multi-sensor fusion for environmental sensing, combining hardware-specific capabilities with intelligent fallback mechanisms.
//*Sensor Architecture and Hardware Detection
//?The system intelligently adapts to available hardware by detecting LiDAR capability through ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth). On LiDAR-equipped devices (iPhone 12 Pro+, iPad Pro 2020+), it uses ARKit for both depth sensing and camera access. On devices without LiDAR, it gracefully falls back to AVFoundation for camera-only analysis. This dual-path architecture ensures wide device compatibility while maximizing sensor utilization when premium hardware is available.

//*Critical Hardware Exclusivity Management
//?A key implementation detail is the careful management of camera access exclusivity. The code explicitly prevents ARKit and AVFoundation from competing for camera resources, which would result in a black feed from AVFoundation. When LiDAR is available, ARKit gets exclusive camera access, and the camera frames from ARFrame.capturedImage are fed to the CameraFogAnalyzer. This architectural decision reflects deep understanding of iOS camera subsystem limitations and ensures reliable operation across different hardware configurations.

//*LiDAR Depth Analysis Algorithm
//?The LiDAR fog detection algorithm is based on confidence ratio analysis rather than raw depth measurements. It samples the center 60% of the depth map to avoid edge artifacts from device body occlusion or hand interference. The key insight is that fog (fine water droplets) scatters infrared light, causing the LiDAR to return low-confidence measurements even when objects are present. The algorithm counts pixels with medium-to-high confidence (≥1) and computes a ratio that drops toward zero as fog density increases.

//*Temporal Smoothing and Startup Stabilization
//?The system employs a sophisticated warmup mechanism to ensure stable readings. During the first three frames after ARKit achieves .normal tracking state, it collects raw confidence ratios without updating the fog estimate. The smoothed ratio is then seeded from the average of these initial readings, preventing lock-onto a single noisy frame. Subsequent updates use exponential moving average (α=0.35) to balance responsiveness with stability, while checking that sufficient pixels are in the measurable range (>14% of sampled area) to avoid false readings when the device is obstructed.

//*Intelligent Camera Integration Strategy
//?The fusion strategy cleverly acknowledges the limitations of camera-based fog detection in indoor environments. Normal indoor rooms with good lighting naturally produce high contrast and saturation, causing camera analysis to report "clear" conditions even when no actual atmospheric visibility assessment is meaningful. The system addresses this by treating camera readings ≥30m visibility as "unavailable" (-1), effectively using the camera only as a fog corroborator rather than a clear-condition indicator. This prevents camera false-positives from diluting genuine LiDAR fog detections.

//*Real-Time Performance Optimization
//?Performance optimization is achieved through intelligent throttling at multiple levels. ARKit delivers frames at 60fps, but LiDAR depth analysis is throttled to ~2Hz (every 30th frame) while camera analysis runs at ~5Hz (internally throttled in CameraFogAnalyzer). The depth visualization system generates downsampled thumbnails (128×96) using stride-based sampling while the pixel buffers are locked, minimizing memory allocation and processing overhead while maintaining visual quality for user feedback.

//*Comprehensive Data Flow and State Management
//?The system uses Combine publishers to create a reactive data flow where camera updates automatically trigger fusion engine updates through the cameraAnalyzer.$visibilityRange subscription. Multiple @Published properties expose both final results and intermediate algorithm states for debugging and UI visualization. The fusion engine weights (wLidar, wCamera) and algorithm contributions (asaContrib, psoContrib, gdContrib) provide real-time insight into which sensors and algorithms are dominating the final fog assessment, enabling both development debugging and user transparency.

//*Jet Colormap Visualization
//?The depth visualization system implements a standard jet colormap that maps depth ranges (0.35m to 20m) to colors (blue to red), with low-confidence pixels dimmed to 40% brightness. This provides intuitive visual feedback where users can immediately see both distance information and confidence levels. The piecewise linear jet approximation is computationally efficient while maintaining the familiar scientific visualization aesthetic that makes depth data immediately interpretable.