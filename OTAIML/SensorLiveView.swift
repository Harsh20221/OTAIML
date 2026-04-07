//
//  SensorLiveView.swift
//  OTAIML
//
//  Live camera feed (AVCaptureVideoPreviewLayer) and LiDAR depth
//  heatmap (jet-coloured CGImage), displayed side-by-side.
//  Also hosts the three-algorithm contribution bar (ASA / PSO / GD).
//

import SwiftUI
import AVFoundation

// MARK: - Camera live preview

/// Embeds a live `AVCaptureVideoPreviewLayer` in SwiftUI.
/// The layer auto-updates at the capture session's frame rate.
struct CameraPreviewView: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> _PreviewUIView {
        let v = _PreviewUIView()
        v.previewLayer.session      = session
        v.previewLayer.videoGravity = .resizeAspectFill
        v.backgroundColor           = .black
        return v
    }

    func updateUIView(_ uiView: _PreviewUIView, context: Context) {}

    // UIView whose backing layer IS the preview layer — zero extra allocation.
    final class _PreviewUIView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }
}

// MARK: - LiDAR depth heatmap

/// Renders the jet-coloured depth image published by LiDARManager.
/// Blue = near (≈0.35 m), green = mid, red = far (≈20 m).
/// Dim pixels = low ARKit confidence.
struct DepthHeatmapView: View {
    let image:     CGImage?
    let fogLevel:  FogLevel
    let isReady:   Bool      // false while LiDAR / ARKit is warming up

    var body: some View {
        ZStack {
            Color.black

            if let cg = image {
                Image(decorative: cg, scale: 1, orientation: .right)
                    .resizable()
                    .interpolation(.low)    // keep pixelated look — it's a depth map
                    .scaledToFill()
                    .clipped()
            } else {
                VStack(spacing: 8) {
                    if isReady {
                        ProgressView()
                        Text("Acquiring depth…").font(.caption2).foregroundStyle(.secondary)
                    } else {
                        Image(systemName: "sensor.tag.radiowaves.forward.slash")
                            .font(.title2).foregroundStyle(.secondary)
                        Text("LiDAR not\navailable").font(.caption2).foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                    }
                }
            }

            // Fog-level badge bottom-right
            VStack {
                Spacer()
                HStack {
                    Spacer()
                    Label(fogLevel.label, systemImage: fogLevel.sfSymbol)
                        .font(.caption2.bold())
                        .padding(.horizontal, 7).padding(.vertical, 3)
                        .background(.ultraThinMaterial)
                        .foregroundStyle(fogLevel.color)
                        .clipShape(Capsule())
                        .padding(6)
                }
            }
        }
    }
}

// MARK: - Algorithm contribution bar

/// Four-segment bar visualising how much each fusion algorithm
/// contributed to the current fused estimate (ASA / PSO / GD / A*).
/// Segment widths are proportional to inverse-energy weights.
struct AlgoContribBar: View {
    let asa:      Double    // ∈ [0, 1]; three values should sum to ≈1
    let pso:      Double
    let gd:       Double
    let aStar:    Double
    let dominant: String    // "ASA" | "PSO" | "GD"

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text("Fusion Engine").font(.caption2.bold()).foregroundStyle(.secondary)
                Spacer()
                Text(dominant)
                    .font(.caption2.bold())
                    .padding(.horizontal, 7).padding(.vertical, 2)
                    .background(Color.indigo.opacity(0.18))
                    .foregroundStyle(.indigo)
                    .clipShape(Capsule())
            }
            GeometryReader { geo in
                HStack(spacing: 2) {
                    algoSegment("ASA", color: .blue,   frac: asa, total: geo.size.width)
                    algoSegment("PSO", color: .green,  frac: pso, total: geo.size.width)
                    algoSegment("GD",  color: .orange, frac: gd,  total: geo.size.width)
                    algoSegment("A*",  color: .indigo, frac: aStar, total: geo.size.width)
                }
            }
            .frame(height: 20)

            // Percentage labels
            HStack {
                Text(String(format: "ASA %.0f%%", asa * 100)).font(.system(size: 9)).foregroundStyle(.blue)
                Spacer()
                Text(String(format: "PSO %.0f%%", pso * 100)).font(.system(size: 9)).foregroundStyle(.green)
                Spacer()
                Text(String(format: "GD  %.0f%%",  gd  * 100)).font(.system(size: 9)).foregroundStyle(.orange)
                Spacer()
                Text(String(format: "A* %.0f%%", aStar * 100)).font(.system(size: 9)).foregroundStyle(.indigo)
            }
        }
    }

    private func algoSegment(_ label: String, color: Color,
                              frac: Double, total: CGFloat) -> some View {
        let w = max(4, CGFloat(frac) * (total - 4))   // leave 4 pt for spacing
        return ZStack {
            RoundedRectangle(cornerRadius: 5).fill(color.opacity(0.75))
            if frac > 0.15 {
                Text(label).font(.system(size: 9, weight: .bold)).foregroundStyle(.white)
            }
        }
        .frame(width: w, height: 20)
        .animation(.easeInOut(duration: 0.4), value: frac)
    }
}

// MARK: - Combined sensor feed card

/// Card shown in ContentView, displaying live camera + LiDAR feeds
/// and the algorithm contribution bar below.
struct SensorFeedCard: View {
    @ObservedObject var lidar: LiDARManager

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {

            Label("Live Sensors", systemImage: "eye.fill").font(.headline)

            HStack(spacing: 10) {

                // ── Camera feed ─────────────────────────────────────────────
                VStack(spacing: 4) {
                    Group {
                        if let img = lidar.cameraImage {
                            // ARKit or AVFoundation thumbnail — 128×96, portrait-corrected
                            Image(decorative: img, scale: 1, orientation: .right)
                                .resizable()
                                .scaledToFill()
                        } else {
                            ZStack {
                                Color.black
                                VStack(spacing: 6) {
                                    ProgressView()
                                    Text("Camera warming up…")
                                        .font(.caption2).foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                    .frame(height: 240)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                    .overlay(sensorTag("CAMERA", .blue),   alignment: .topLeading)
                    .overlay(scoreTag(String(format: "%.2f", lidar.cameraScore)), alignment: .bottomTrailing)

                    Text(lidar.cameraVisibility >= 0
                         ? String(format: "Cam: %.0f m", lidar.cameraVisibility)
                         : "Cam: –")
                        .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity)

                // ── LiDAR depth heatmap ──────────────────────────────────────
                VStack(spacing: 4) {
                    DepthHeatmapView(image:    lidar.depthImage,
                                     fogLevel: lidar.fogLevel,
                                     isReady:  lidar.isAvailable)
                        .frame(height: 240)
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                        .overlay(sensorTag("LiDAR", .purple), alignment: .topLeading)

                    Text(lidar.lidarVisibility >= 0
                         ? String(format: "LiDAR: %.0f m", lidar.lidarVisibility)
                         : "LiDAR: Warming up…")
                        .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity)
            }

            // ── Algorithm contribution ────────────────────────────────────────
            AlgoContribBar(asa:      lidar.asaContrib,
                           pso:      lidar.psoContrib,
                           gd:       lidar.gdContrib,
                           aStar:    lidar.aStarContrib,
                           dominant: lidar.dominantAlgo)
        }
        .padding()
        .background(.regularMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    private func sensorTag(_ text: String, _ color: Color) -> some View {
        Text(text)
            .font(.caption2.bold())
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(color)
            .foregroundStyle(.white)
            .clipShape(Capsule())
            .padding(6)
    }

    private func scoreTag(_ text: String) -> some View {
        Text(text)
            .font(.caption2.monospacedDigit())
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(.ultraThinMaterial)
            .foregroundStyle(.secondary)
            .clipShape(Capsule())
            .padding(6)
    }
}
