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

    // MARK: ASA weights (live, for debug UI)
    @Published var wLidar:  Double = 0.5
    @Published var wCamera: Double = 0.5

    // MARK: Sub-managers
    private let cameraAnalyzer = CameraFogAnalyzer()
    private let fusionEngine   = FogFusionEngine()

    // MARK: LiDAR / ARKit
    private var session: ARSession?
    private var frameSkipCounter = 0
    /// EMA of the LiDAR high-confidence ratio.
    /// nil = not yet initialised; first real frame sets it directly (no startup bias).
    private var smoothedRatio: Double? = nil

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

        startSensors()
    }

    func startSession() { startSensors() }

    func stopSession() {
        session?.pause()
        cameraAnalyzer.stopSession()
        isRunning = false
    }

    // MARK: - Private

    private func startSensors() {
        // LiDAR (optional)
        if isAvailable { startLiDAR() }
        // Camera (always)
        cameraAnalyzer.startSession()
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
        let lidarReading = SensorReading(visibility: lidarVisibility,
                                         score: lidarVisibility >= 0 ? 0.75 : 0.0)

        // Camera is useful as a fog *corroborator*, not as a "clear" indicator.
        // Normal indoor rooms always score clear on camera (high contrast, good saturation).
        // Only let camera contribute when it is actually detecting fog-like conditions
        // (visibility < 30 m).  This prevents it from locking out real LiDAR fog readings.
        let camFogScore: Double = (cameraVisibility >= 0 && cameraVisibility < 30) ? 0.40 : 0.0
        let cameraReading = SensorReading(visibility: cameraVisibility, score: camFogScore)

        let fused = fusionEngine.update(lidar: lidarReading, camera: cameraReading)

        visibilityRange = fused
        fogLevel        = fusionEngine.fusedFogLevel
        wLidar          = fusionEngine.wLidar
        wCamera         = fusionEngine.wCamera
    }
}

// MARK: - ARSessionDelegate

extension LiDARManager: ARSessionDelegate {

    /// Called at ~60 fps on the main thread (session was created on @MainActor).
    /// We throttle to ~2 Hz to keep CPU usage minimal.
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        frameSkipCounter += 1
        guard frameSkipCounter % 30 == 0,
              let depthData = frame.sceneDepth else { return }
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

        // Asymmetric EMA:
        //  • Fast (α=0.5) when ratio drops  → fog detected quickly (safety-first)
        //  • Slow (α=0.2) when ratio rises  → clearing confirmed gradually
        // First frame: seed directly from measurement, no warm-up bias.
        if smoothedRatio == nil {
            smoothedRatio = rawRatio
        } else {
            let α = rawRatio < smoothedRatio! ? 0.5 : 0.2
            smoothedRatio = smoothedRatio! * (1 - α) + rawRatio * α
        }
        let sr = smoothedRatio!

        let vis: Double = {
            switch sr {
            case 0.65...:      return 100.0
            case 0.40..<0.65:  return  22.0
            case 0.20..<0.40:  return  10.0
            case 0.05..<0.20:  return   3.5
            default:           return   1.0
            }
        }()

        lidarVisibility = vis
        runFusion()
    }
}
