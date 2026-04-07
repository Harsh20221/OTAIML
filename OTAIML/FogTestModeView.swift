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
    let predictedClass: String
    let fusedVisibility: Double
    let fusionLatencyMs: Double
    let classificationLatencyMs: Double

    var totalLatencyMs: Double {
        fusionLatencyMs + classificationLatencyMs
    }
}

@MainActor
final class FogTestModeViewModel: ObservableObject {

    @Published var selectedAlgorithm: FusionAlgorithmMode = .ensemble {
        didSet { recomputeFusion() }
    }
    @Published var simulatedLidarVisibility: Double = 22.0 {
        didSet { recomputeFusion() }
    }

    @Published var loadedImage: UIImage?
    @Published var assessment: FogImageAssessment?
    @Published var isClassifying = false
    @Published var errorMessage: String?

    @Published var fusedVisibility: Double = -1
    @Published var fusedFogLevel: FogLevel = .unavailable
    @Published var wLidar: Double = 0.5
    @Published var wCamera: Double = 0.5
    @Published var asaContrib: Double = 0
    @Published var psoContrib: Double = 0
    @Published var gdContrib: Double = 0
    @Published var aStarContrib: Double = 0
    @Published var dominantAlgo: String = "Ensemble"
    @Published var currentImageName: String = "Unlabeled"
    @Published var lastFusionLatencyMs: Double = 0
    @Published var lastClassificationLatencyMs: Double = 0
    @Published private(set) var runLog: [FogTestRunRecord] = []

    private let engine = FogFusionEngine()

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
            "timestamp,image_name,selected_algorithm,predicted_class,fused_visibility_m,fusion_latency_ms,classification_latency_ms,total_latency_ms"
        ]

        for run in runLog {
            rows.append([
                csvEscape(iso.string(from: run.timestamp)),
                csvEscape(run.imageName),
                csvEscape(run.selectedAlgorithm),
                csvEscape(run.predictedClass),
                String(format: "%.3f", run.fusedVisibility),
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
        guard let assessment else { return }

        runLog.append(
            FogTestRunRecord(
                timestamp: Date(),
                imageName: currentImageName,
                selectedAlgorithm: selectedAlgorithm.rawValue,
                predictedClass: assessment.severityLabel,
                fusedVisibility: fusedVisibility,
                fusionLatencyMs: fusionLatencyMs,
                classificationLatencyMs: lastClassificationLatencyMs
            )
        )
    }

    private func recomputeFusion() -> Double {
        let lidarReading = SensorReading(visibility: simulatedLidarVisibility, score: 0.80)

        let cameraVisibility = assessment?.visibilityMetres ?? -1
        let cameraConfidence = assessment.map { max(0.35, $0.confidence) } ?? 0.0
        let cameraReading = SensorReading(visibility: cameraVisibility, score: cameraConfidence)

        let start = DispatchTime.now()
        _ = engine.update(lidar: lidarReading, camera: cameraReading, mode: selectedAlgorithm)
        let elapsedNs = DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds
        let fusionMs = Double(elapsedNs) / 1_000_000.0
        lastFusionLatencyMs = fusionMs


        fusedVisibility = engine.fusedVisibility
        fusedFogLevel = engine.fusedFogLevel
        wLidar = engine.wLidar
        wCamera = engine.wCamera
        asaContrib = engine.asaContrib
        psoContrib = engine.psoContrib
        gdContrib = engine.gdContrib
        aStarContrib = engine.aStarContrib
        dominantAlgo = engine.dominantAlgo
        return fusionMs
    }

    private func csvEscape(_ value: String) -> String {
        let escaped = value.replacingOccurrences(of: "\"", with: "\"\"")
        return "\"\(escaped)\""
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

                Slider(value: $model.simulatedLidarVisibility, in: 1...100, step: 1)
                    .tint(.indigo)

                HStack {
                    Text("Simulated LiDAR")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text(String(format: "%.0f m", model.simulatedLidarVisibility))
                        .font(.caption.bold())
                        .foregroundStyle(.indigo)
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
                        Label(assessment.severityLabel, systemImage: assessment.fogLevel.sfSymbol)
                            .font(.subheadline.bold())
                            .foregroundStyle(assessment.fogLevel.color)
                        Spacer()
                        Text(String(format: "%.0f m", assessment.visibilityMetres))
                            .font(.subheadline.monospacedDigit())
                            .foregroundStyle(assessment.fogLevel.color)
                    }

                    MetricLine(label: "Clarity Score", value: String(format: "%.2f", assessment.clarityScore))
                    MetricLine(label: "Classifier Confidence", value: String(format: "%.0f%%", assessment.confidence * 100))
                    MetricLine(label: "Near Lens Haze", value: String(format: "%.0f%%", assessment.nearLensHaze * 100))
                }
                .padding(12)
                .background(assessment.fogLevel.color.opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 12))
            }

            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Label("Fusion Output", systemImage: "waveform.path.ecg")
                        .font(.subheadline.bold())
                    Spacer()
                    Text(model.dominantAlgo)
                        .font(.caption.bold())
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color.indigo.opacity(0.15))
                        .foregroundStyle(.indigo)
                        .clipShape(Capsule())
                }

                MetricLine(label: "Fused Fog", value: model.fusedFogLevel.label)
                MetricLine(label: "Fused Visibility", value: String(format: "%.1f m", model.fusedVisibility))
                MetricLine(label: "Fusion Latency", value: String(format: "%.2f ms", model.lastFusionLatencyMs))
                MetricLine(label: "Classify Latency", value: String(format: "%.2f ms", model.lastClassificationLatencyMs))
                MetricLine(label: "Weight LiDAR / Camera",
                           value: String(format: "%.0f%% / %.0f%%", model.wLidar * 100, model.wCamera * 100))

                Divider().padding(.vertical, 2)

                MetricLine(label: "ASA", value: String(format: "%.0f%%", model.asaContrib * 100))
                MetricLine(label: "PSO", value: String(format: "%.0f%%", model.psoContrib * 100))
                MetricLine(label: "GD", value: String(format: "%.0f%%", model.gdContrib * 100))
                MetricLine(label: "A*", value: String(format: "%.0f%%", model.aStarContrib * 100))
            }
            .padding(12)
            .background(.regularMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 12))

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

                if let latest = model.runLog.last {
                    Divider().padding(.vertical, 2)
                    MetricLine(label: "Latest Algorithm", value: latest.selectedAlgorithm)
                    MetricLine(label: "Latest Class", value: latest.predictedClass)
                    MetricLine(label: "Latest Fused Visibility",
                               value: String(format: "%.1f m", latest.fusedVisibility))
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

struct ActivityShareSheet: UIViewControllerRepresentable {
    let activityItems: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: activityItems, applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
