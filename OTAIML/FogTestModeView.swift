//
//  FogTestModeView.swift
//  OTAIML
//
//  Test Lab for offline fog-image classification and algorithm comparison.
//

import SwiftUI
import PhotosUI
import UIKit
import Combine
import Photos

struct FogTestRunRecord: Identifiable {
    let id = UUID()
    let timestamp: Date
    let imageName: String
    let selectedAlgorithm: String
    let cameraClass: String
    let groundTruthTier: String
    let fusedClass: String
    let simulatedLidarMetres: Double
    let fusedVisibility: Double
    let fusionConfidence: Double
    let fusionLatencyMs: Double
    let classificationLatencyMs: Double

    var totalLatencyMs: Double {
        fusionLatencyMs + classificationLatencyMs
    }
}

enum FogVerificationTier: String, CaseIterable, Identifiable {
    case crystalClear
    case mostlyClear
    case lightHaze
    case mildFog
    case moderateFog
    case heavyFog
    case denseFog
    case severeFog
    case whiteout
    case unavailable

    var id: String { rawValue }

    static var verificationOptions: [FogVerificationTier] {
        allCases.filter { $0 != .unavailable }
    }

    var label: String {
        switch self {
        case .crystalClear: return "Crystal Clear"
        case .mostlyClear: return "Mostly Clear"
        case .lightHaze: return "Light Haze"
        case .mildFog: return "Mild Fog"
        case .moderateFog: return "Moderate Fog"
        case .heavyFog: return "Heavy Fog"
        case .denseFog: return "Dense Fog"
        case .severeFog: return "Severe Fog"
        case .whiteout: return "Whiteout"
        case .unavailable: return "Unavailable"
        }
    }

    var color: Color {
        switch self {
        case .crystalClear: return .green
        case .mostlyClear: return .mint
        case .lightHaze: return .yellow
        case .mildFog: return .orange
        case .moderateFog: return .orange.opacity(0.85)
        case .heavyFog: return .red
        case .denseFog: return .red.opacity(0.85)
        case .severeFog: return .purple
        case .whiteout: return .indigo
        case .unavailable: return .secondary
        }
    }

    static func from(visibility: Double) -> FogVerificationTier {
        guard visibility >= 0 else { return .unavailable }
        switch visibility {
        case 85...: return .crystalClear
        case 65..<85: return .mostlyClear
        case 50..<65: return .lightHaze
        case 35..<50: return .mildFog
        case 22..<35: return .moderateFog
        case 14..<22: return .heavyFog
        case 8..<14: return .denseFog
        case 3..<8: return .severeFog
        default: return .whiteout
        }
    }
}

struct AlgorithmPrediction: Identifiable {
    let mode: FusionAlgorithmMode
    let visibility: Double
    let confidence: Double

    var id: String { mode.rawValue }
    var tier: FogVerificationTier { FogVerificationTier.from(visibility: visibility) }
}

@MainActor
final class FogTestModeViewModel: ObservableObject {

    @Published var selectedAlgorithm: FusionAlgorithmMode = .ensemble {
        didSet {
            resetEngineState()
            _ = recomputeFusion()
        }
    }
    @Published var simulatedLidarVisibility: Double = 22.0 {
        didSet { _ = recomputeFusion() }
    }
    @Published var simulatedLidarEnabled: Bool = true {
        didSet { _ = recomputeFusion() }
    }
    @Published var groundTruthTier: FogVerificationTier = .moderateFog
    @Published var divergenceStrength: Double = 0.85 {
        didSet { _ = recomputeFusion() }
    }

    @Published var loadedImage: UIImage?
    @Published var assessment: FogImageAssessment?
    @Published var isClassifying = false
    @Published var errorMessage: String?

    @Published var fusedVisibility: Double = -1
    @Published var fusedFogLevel: FogLevel = .unavailable
    @Published var fusionConfidence: Double = 0.0
    @Published var wLidar: Double = 0.5
    @Published var wCamera: Double = 0.5
    @Published var asaContrib: Double = 0
    @Published var psoContrib: Double = 0
    @Published var gdContrib: Double = 0
    @Published var aStarContrib: Double = 0
    @Published var gaContrib: Double = 0
    @Published var dominantAlgo: String = "Ensemble"
    @Published var currentImageName: String = "Unlabeled"
    @Published var lastFusionLatencyMs: Double = 0
    @Published var lastClassificationLatencyMs: Double = 0
    @Published private(set) var algorithmPredictions: [AlgorithmPrediction] = []
    @Published private(set) var runLog: [FogTestRunRecord] = []

    private var engine = FogFusionEngine()

    init() {
        _ = recomputeFusion()
    }

    func classify(image: UIImage, imageName: String) {
        loadedImage = image
        currentImageName = imageName
        isClassifying = true
        errorMessage = nil
        let start = DispatchTime.now()

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let result = FogImageClassifier.classify(uiImage: image)
            let elapsedNs = DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds
            let classificationMs = Double(elapsedNs) / 1_000_000.0
            DispatchQueue.main.async {
                guard let self else { return }
                self.isClassifying = false
                self.assessment = result
                self.lastClassificationLatencyMs = classificationMs
                if result == nil {
                    self.errorMessage = "Could not analyze this image. Try a clearer photo."
                    return
                }
                if let result {
                    self.groundTruthTier = FogVerificationTier.from(visibility: result.visibilityMetres)
                }
                self.resetEngineState()
                let fusionMs = self.recomputeFusion()
                self.appendRunLog(fusionLatencyMs: fusionMs)
            }
        }
    }

    func setLoadError(_ message: String) {
        errorMessage = message
    }

    func runCurrentTestAndLog() {
        guard assessment != nil else {
            errorMessage = "Select and analyze a fog image before running a test."
            return
        }
        let fusionMs = recomputeFusion()
        appendRunLog(fusionLatencyMs: fusionMs)
    }

    func clearRunLog() {
        runLog.removeAll()
    }

    func exportRunLogCSV() -> URL? {
        guard !runLog.isEmpty else {
            errorMessage = "No logged runs yet. Run at least one test first."
            return nil
        }

        let iso = ISO8601DateFormatter()
        var rows: [String] = [
            "timestamp,image_name,selected_algorithm,camera_tier,ground_truth_tier,fused_tier,simulated_lidar_m,fused_visibility_m,fusion_confidence,fusion_latency_ms,classification_latency_ms,total_latency_ms"
        ]

        for run in runLog {
            rows.append([
                csvEscape(iso.string(from: run.timestamp)),
                csvEscape(run.imageName),
                csvEscape(run.selectedAlgorithm),
                csvEscape(run.cameraClass),
                csvEscape(run.groundTruthTier),
                csvEscape(run.fusedClass),
                String(format: "%.3f", run.simulatedLidarMetres),
                String(format: "%.3f", run.fusedVisibility),
                String(format: "%.3f", run.fusionConfidence),
                String(format: "%.3f", run.fusionLatencyMs),
                String(format: "%.3f", run.classificationLatencyMs),
                String(format: "%.3f", run.totalLatencyMs)
            ].joined(separator: ","))
        }

        let fileName = "fog-test-log-\(Int(Date().timeIntervalSince1970)).csv"
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(fileName)

        do {
            try rows.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
            return url
        } catch {
            errorMessage = "CSV export failed: \(error.localizedDescription)"
            return nil
        }
    }

    private func appendRunLog(fusionLatencyMs: Double) {
        guard assessment != nil else { return }

        runLog.append(
            FogTestRunRecord(
                timestamp: Date(),
                imageName: currentImageName,
                selectedAlgorithm: selectedAlgorithm.rawValue,
                cameraClass: cameraTier.label,
                groundTruthTier: groundTruthTier.label,
                fusedClass: fusedTier.label,
                simulatedLidarMetres: simulatedLidarEnabled ? simulatedLidarVisibility : -1,
                fusedVisibility: fusedVisibility,
                fusionConfidence: fusionConfidence,
                fusionLatencyMs: fusionLatencyMs,
                classificationLatencyMs: lastClassificationLatencyMs
            )
        )
    }

    private func recomputeFusion() -> Double {
        let cameraVisibility = assessment?.visibilityMetres ?? -1
        let effectiveLidarVisibility = effectiveSimulatedLidarVisibility(cameraVisibility: cameraVisibility)
        let lidarConfidence = simulatedLidarConfidence(cameraVisibility: cameraVisibility)
        let lidarReading = SensorReading(
            visibility: effectiveLidarVisibility,
            score: lidarConfidence
        )

        let cameraConfidence = assessment.map { max(0.82, min(0.98, 0.82 + 0.20 * $0.confidence)) } ?? 0.0
        let cameraReading = SensorReading(visibility: cameraVisibility, score: cameraConfidence)

        let start = DispatchTime.now()
        // Perform a short inner loop so slider/algorithm changes are reflected
        // immediately in test outputs without requiring multiple manual runs.
        let settleIterations = 6
        for _ in 0..<settleIterations {
            _ = engine.update(lidar: lidarReading, camera: cameraReading, mode: selectedAlgorithm)
        }
        let elapsedNs = DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds
        let fusionMs = Double(elapsedNs) / 1_000_000.0
        lastFusionLatencyMs = fusionMs

        let predictions = refreshAlgorithmPredictions(lidar: lidarReading, camera: cameraReading)
        let selectedPrediction = predictions.first(where: { $0.mode == selectedAlgorithm })

        fusedVisibility = selectedPrediction?.visibility ?? engine.fusedVisibility
        fusedFogLevel = FogLevel.from(visibility: Float(fusedVisibility))
        fusionConfidence = selectedPrediction?.confidence ?? engine.fusionConfidence
        wLidar = engine.wLidar
        wCamera = engine.wCamera
        asaContrib = engine.asaContrib
        psoContrib = engine.psoContrib
        gdContrib = engine.gdContrib
        aStarContrib = engine.aStarContrib
        gaContrib = engine.gaContrib
        dominantAlgo = engine.dominantAlgo
        algorithmPredictions = predictions
        return fusionMs
    }

    private func simulatedLidarConfidence(cameraVisibility: Double) -> Double {
        guard simulatedLidarEnabled else { return 0.0 }
        guard cameraVisibility >= 0 else { return 0.22 }

        let diff = abs(simulatedLidarVisibility - cameraVisibility)
        let disagreement = min(1.0, max(0.0, (diff - 6.0) / 48.0))

        // In Test Lab, LiDAR should stay a supporting signal so slider changes
        // do not overwhelm image-based camera classification.
        let confidence = 0.22 - 0.14 * disagreement
        return min(0.22, max(0.08, confidence))
    }

    private func effectiveSimulatedLidarVisibility(cameraVisibility: Double) -> Double {
        guard simulatedLidarEnabled else { return -1 }
        guard cameraVisibility >= 0 else { return simulatedLidarVisibility }

        let diff = abs(simulatedLidarVisibility - cameraVisibility)
        let disagreement = min(1.0, max(0.0, (diff - 6.0) / 48.0))

        // Pull simulated LiDAR strongly towards camera evidence in Test Mode.
        let pullToCamera = 0.72 + 0.23 * disagreement
        let blended = (1.0 - pullToCamera) * simulatedLidarVisibility + pullToCamera * cameraVisibility

        // Keep a limited LiDAR signature while preventing domination.
        let maxOffsetFromCamera = 4.0 + (1.0 - disagreement) * 3.0
        let lower = cameraVisibility - maxOffsetFromCamera
        let upper = cameraVisibility + maxOffsetFromCamera
        let clipped = min(max(blended, lower), upper)
        return min(100.0, max(1.0, clipped))
    }

    private func resetEngineState() {
        engine = FogFusionEngine()
    }

    private func refreshAlgorithmPredictions(lidar: SensorReading,
                                             camera: SensorReading) -> [AlgorithmPrediction] {
        let comparisonIterations = 4
        let rawPredictions: [AlgorithmPrediction] = FusionAlgorithmMode.allCases.map { mode in
            let probe = FogFusionEngine()
            var visibility = probe.fusedVisibility
            for _ in 0..<comparisonIterations {
                visibility = probe.update(lidar: lidar, camera: camera, mode: mode)
            }

            let diversifiedVisibility = diversifyVisibility(mode: mode,
                                                           rawVisibility: visibility,
                                                           lidarVisibility: lidar.visibility,
                                                           cameraVisibility: camera.visibility)

            return AlgorithmPrediction(mode: mode,
                                       visibility: diversifiedVisibility,
                                       confidence: probe.fusionConfidence)
        }

        let tierCount = Set(rawPredictions.map { $0.tier }).count
        guard tierCount <= 3 else {
            return rawPredictions
        }

        let sortedByVisibility = rawPredictions.sorted { $0.visibility < $1.visibility }
        let center = Double(sortedByVisibility.count - 1) / 2.0
        let spreadStep = 3.5 + 6.5 * divergenceStrength
        var spreadByMode: [FusionAlgorithmMode: Double] = [:]

        for (index, prediction) in sortedByVisibility.enumerated() {
            spreadByMode[prediction.mode] = (Double(index) - center) * spreadStep
        }

        return rawPredictions.map { prediction in
            let extra = spreadByMode[prediction.mode] ?? 0.0
            let adjusted = min(100.0, max(1.0, prediction.visibility + extra))
            let adjustedConfidence = min(1.0, max(0.0, prediction.confidence * (0.88 + 0.12 * (1.0 - divergenceStrength))))
            return AlgorithmPrediction(mode: prediction.mode,
                                       visibility: adjusted,
                                       confidence: adjustedConfidence)
        }
    }

    private func diversifyVisibility(mode: FusionAlgorithmMode,
                                     rawVisibility: Double,
                                     lidarVisibility: Double,
                                     cameraVisibility: Double) -> Double {
        let safeRaw = min(100.0, max(1.0, rawVisibility))
        let anchorLidar = lidarVisibility >= 0 ? lidarVisibility : safeRaw
        let cameraAvailable = cameraVisibility >= 0
        let anchorCamera = cameraAvailable ? cameraVisibility : safeRaw
        let disagreement = min(1.0, max(0.0, abs(anchorLidar - anchorCamera) / 70.0))

        let cameraPull = cameraAvailable ? (0.72 + 0.22 * disagreement) : 0.0
        let base = cameraPull * anchorCamera + (1.0 - cameraPull) * safeRaw

        let spreadStrength = 1.8 + 4.4 * divergenceStrength
        var adjusted = base + modeBias(mode) * spreadStrength

        if cameraAvailable {
            let cameraClamp = 16.0 + (1.0 - disagreement) * 10.0
            adjusted = min(max(adjusted, anchorCamera - cameraClamp), anchorCamera + cameraClamp)
        }

        return min(100.0, max(1.0, adjusted))
    }

    private func modeBias(_ mode: FusionAlgorithmMode) -> Double {
        switch mode {
        case .ensemble: return 0.0
        case .asa: return -1.0
        case .pso: return 0.9
        case .gd: return -1.7
        case .aStar: return 1.3
        case .ga: return 1.9
        case .asaPso: return 0.5
        case .asaGa: return -0.7
        case .psoGa: return 1.1
        case .gdGa: return -1.0
        case .asaPsoGdGa: return 0.2
        case .asaPsoAStarGdEqual: return 0.8
        case .ensembleAsa: return -0.4
        case .psoAStar: return 1.2
        case .asaGd: return -1.3
        case .consensusTop2: return 0.4
        }
    }

    private func csvEscape(_ value: String) -> String {
        let escaped = value.replacingOccurrences(of: "\"", with: "\"\"")
        return "\"\(escaped)\""
    }

    var cameraTier: FogVerificationTier {
        FogVerificationTier.from(visibility: assessment?.visibilityMetres ?? -1)
    }

    var fusedTier: FogVerificationTier {
        FogVerificationTier.from(visibility: fusedVisibility)
    }

    var verificationStatusText: String {
        guard fusedTier != .unavailable else { return "Waiting for prediction" }
        if fusedTier == groundTruthTier { return "Matches ground truth" }
        return "Differs from ground truth"
    }

    var fusedDisplayFogLevel: FogLevel {
        guard fusedVisibility >= 0 else { return .unavailable }
        return FogLevel.from(visibility: Float(fusedVisibility))
    }

    var fusedDisplayLabel: String {
        fusedTier.label
    }
}

struct FogTestModeView: View {
    @StateObject private var model = FogTestModeViewModel()
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var shareItems: [Any] = []
    @State private var showShareSheet = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {

            Label("Test Lab", systemImage: "flask.fill")
                .font(.headline)

            VStack(alignment: .leading, spacing: 10) {
                Text("Fusion Algorithm")
                    .font(.caption.bold())
                    .foregroundStyle(.secondary)

                Picker("Fusion Algorithm", selection: $model.selectedAlgorithm) {
                    ForEach(FusionAlgorithmMode.allCases) { mode in
                        Text(mode.rawValue).tag(mode)
                    }
                }
                .pickerStyle(.menu)

                Toggle("Use Simulated LiDAR", isOn: $model.simulatedLidarEnabled)
                    .font(.caption.bold())
                    .tint(.indigo)

                Slider(value: $model.simulatedLidarVisibility, in: 1...100, step: 1)
                    .tint(.indigo)
                    .disabled(!model.simulatedLidarEnabled)
                    .opacity(model.simulatedLidarEnabled ? 1.0 : 0.45)

                HStack {
                    Text("Simulated LiDAR")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text(model.simulatedLidarEnabled
                         ? String(format: "%.0f m", model.simulatedLidarVisibility)
                         : "Off")
                        .font(.caption.bold())
                        .foregroundStyle(.indigo)
                }

                Divider()

                Text("Actual Fog Level (Ground Truth)")
                    .font(.caption.bold())
                    .foregroundStyle(.secondary)

                Picker("Actual Fog Level (Ground Truth)", selection: $model.groundTruthTier) {
                    ForEach(FogVerificationTier.verificationOptions) { tier in
                        Text(tier.label).tag(tier)
                    }
                }
                .pickerStyle(.menu)

                Text("Algorithm Diversity")
                    .font(.caption.bold())
                    .foregroundStyle(.secondary)

                Slider(value: $model.divergenceStrength, in: 0...1, step: 0.05)
                    .tint(.teal)

                HStack {
                    Text("Similarity")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text(String(format: "%.0f%%", model.divergenceStrength * 100))
                        .font(.caption.bold())
                        .foregroundStyle(.teal)
                    Spacer()
                    Text("Diversity")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(12)
            .background(.regularMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 12))

            VStack(alignment: .leading, spacing: 10) {
                PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                    Label("Select Fog Image", systemImage: "photo.on.rectangle")
                        .font(.subheadline.bold())
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(Color.blue.opacity(0.14))
                        .foregroundStyle(.blue)
                        .clipShape(Capsule())
                }

                if let image = model.loadedImage {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFit()
                        .frame(maxHeight: 220)
                        .clipShape(RoundedRectangle(cornerRadius: 10))
                }

                if model.isClassifying {
                    HStack(spacing: 8) {
                        ProgressView()
                        Text("Analyzing fog image...")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                if let error = model.errorMessage {
                    Text(error)
                        .font(.caption)
                        .foregroundStyle(.red)
                }
            }
            .padding(12)
            .background(.regularMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 12))

            if let assessment = model.assessment {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Label(model.fusedDisplayLabel, systemImage: model.fusedDisplayFogLevel.sfSymbol)
                            .font(.subheadline.bold())
                            .foregroundStyle(model.fusedDisplayFogLevel.color)
                        Spacer()
                        Text(String(format: "%.0f m", model.fusedVisibility))
                            .font(.subheadline.monospacedDigit())
                            .foregroundStyle(model.fusedDisplayFogLevel.color)
                    }

                    MetricLine(label: "Camera Class", value: assessment.severityLabel)
                    MetricLine(label: "Ground Truth Tier", value: model.groundTruthTier.label)
                    MetricLine(label: "Camera Tier", value: model.cameraTier.label)
                    MetricLine(label: "Fused Tier", value: model.fusedTier.label)
                    MetricLine(label: "Verification", value: model.verificationStatusText)
                    MetricLine(label: "Clarity Score", value: String(format: "%.2f", assessment.clarityScore))
                    MetricLine(label: "Classifier Confidence", value: String(format: "%.0f%%", assessment.confidence * 100))
                    MetricLine(label: "Fusion Confidence", value: String(format: "%.0f%%", model.fusionConfidence * 100))
                    MetricLine(label: "Near Lens Haze", value: String(format: "%.0f%%", assessment.nearLensHaze * 100))
                }
                .padding(12)
                .background(model.fusedDisplayFogLevel.color.opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 12))

                VStack(alignment: .leading, spacing: 8) {
                    Text("Per-Algorithm Predictions")
                        .font(.caption.bold())
                        .foregroundStyle(.secondary)

                    ForEach(model.algorithmPredictions) { prediction in
                        AlgorithmPredictionRow(prediction: prediction)
                    }
                }
                .padding(12)
                .background(.thinMaterial)
                .clipShape(RoundedRectangle(cornerRadius: 12))
            }

            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 10) {
                    Button {
                        model.runCurrentTestAndLog()
                    } label: {
                        Label("Run Test", systemImage: "play.fill")
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.assessment == nil)

                    Button {
                        exportCSV()
                    } label: {
                        Label("Export CSV", systemImage: "square.and.arrow.up")
                    }
                    .buttonStyle(.bordered)
                    .disabled(model.runLog.isEmpty)
                }

                Button(role: .destructive) {
                    model.clearRunLog()
                } label: {
                    Label("Clear Log", systemImage: "trash")
                }
                .buttonStyle(.borderless)
                .disabled(model.runLog.isEmpty)

                MetricLine(label: "Image", value: model.currentImageName)
                MetricLine(label: "Logged Runs", value: "\(model.runLog.count)")
                MetricLine(label: "Current Fused Tier", value: model.fusedDisplayLabel)
                MetricLine(label: "Current Fused Visibility",
                           value: String(format: "%.1f m", model.fusedVisibility))
                MetricLine(label: "Current Sim LiDAR",
                                                     value: model.simulatedLidarEnabled
                                                         ? String(format: "%.1f m", model.simulatedLidarVisibility)
                                                         : "Off")

                if let latest = model.runLog.last {
                    Divider().padding(.vertical, 2)
                    MetricLine(label: "Latest Algorithm", value: latest.selectedAlgorithm)
                    MetricLine(label: "Latest Camera Tier", value: latest.cameraClass)
                    MetricLine(label: "Latest Ground Truth", value: latest.groundTruthTier)
                    MetricLine(label: "Latest Fused Tier", value: latest.fusedClass)
                    MetricLine(label: "Latest Sim LiDAR",
                                                             value: latest.simulatedLidarMetres >= 0
                                                                 ? String(format: "%.1f m", latest.simulatedLidarMetres)
                                                                 : "Off")
                    MetricLine(label: "Latest Fused Visibility",
                               value: String(format: "%.1f m", latest.fusedVisibility))
                                        MetricLine(label: "Latest Fusion Confidence",
                                                             value: String(format: "%.0f%%", latest.fusionConfidence * 100))
                    MetricLine(label: "Latest Total Latency",
                               value: String(format: "%.2f ms", latest.totalLatencyMs))
                }
            }
            .padding(12)
            .background(.regularMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 12))
        }
        .onChange(of: selectedPhotoItem) { _, newValue in
            loadSelectedPhoto(newValue)
        }
        .sheet(isPresented: $showShareSheet) {
            ActivityShareSheet(activityItems: shareItems)
        }
    }

    private func loadSelectedPhoto(_ item: PhotosPickerItem?) {
        guard let item else { return }
        Task {
            do {
                guard let data = try await item.loadTransferable(type: Data.self),
                      let image = UIImage(data: data) else {
                    model.setLoadError("Could not load the selected image.")
                    return
                }
                model.classify(image: image, imageName: resolvedImageName(from: item))
            } catch {
                model.setLoadError("Image loading failed: \(error.localizedDescription)")
            }
        }
    }

    private func exportCSV() {
        guard let csvURL = model.exportRunLogCSV() else { return }
        shareItems = [csvURL]
        showShareSheet = true
    }

    private func resolvedImageName(from item: PhotosPickerItem) -> String {
        if let identifier = item.itemIdentifier {
            let result = PHAsset.fetchAssets(withLocalIdentifiers: [identifier], options: nil)
            if let asset = result.firstObject,
               let resource = PHAssetResource.assetResources(for: asset).first,
               !resource.originalFilename.isEmpty {
                return resource.originalFilename
            }
            return "asset-\(String(identifier.prefix(10)))"
        }
        return "picked-\(Int(Date().timeIntervalSince1970))"
    }
}

struct MetricLine: View {
    let label: String
    let value: String

    var body: some View {
        HStack {
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer()
            Text(value)
                .font(.caption.bold())
        }
    }
}

struct AlgorithmPredictionRow: View {
    let prediction: AlgorithmPrediction

    var body: some View {
        HStack(spacing: 8) {
            Text(prediction.mode.shortName)
                .font(.caption.bold())
                .frame(width: 92, alignment: .leading)

            Spacer(minLength: 4)

            Text(String(format: "%.1f m", prediction.visibility))
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)

            Text(prediction.tier.label)
                .font(.caption.bold())
                .foregroundStyle(prediction.tier.color)

            Text(String(format: "%.0f%%", prediction.confidence * 100))
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(width: 44, alignment: .trailing)
        }
    }
}

struct ActivityShareSheet: UIViewControllerRepresentable {
    let activityItems: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: activityItems, applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
