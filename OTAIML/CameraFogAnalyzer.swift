//
//  CameraFogAnalyzer.swift
//  OTAIML
//
//  Camera-based fog density estimation using AVFoundation + CoreImage.
//
//  Physics basis
//  ─────────────
//  Fog is an aerosol of fine water droplets that scatter visible light.
//  Three photometric signatures reliably identify fog in a camera frame:
//
//  1. Contrast collapse   — scene RMS contrast drops sharply because
//                           backscattered light "fills in" dark regions.
//  2. Luminance inflation — mean brightness rises (scattered skylight).
//  3. Saturation drain    — chromatic information washes out; the image
//                           tends toward grey/white.
//
//  Each metric is normalised to [0, 1] where 1 = clear.
//  They are combined into a single `cameraScore` (also [0, 1]).
//  The score is fed into `FogFusionEngine` alongside the LiDAR ratio.
//
//  Hardware: works on ANY iOS device with a rear camera.
//  Resolution: thumbnail (128 × 96) analysis, ~5 Hz, negligible CPU.
//
//  Threading: AVCaptureVideoDataOutput delivers frames on a background
//  serial queue; all `@Published` updates are dispatched to Main.

import Foundation
import AVFoundation
import CoreImage
import CoreImage.CIFilterBuiltins
import SwiftUI
import Combine

// MARK: - CameraFogAnalyzer

@MainActor
final class CameraFogAnalyzer: NSObject, ObservableObject {

    // MARK: Published outputs

    /// Normalised fog clarity from camera [0 = very dense fog, 1 = clear].
    @Published var cameraScore:    Double = 1.0
    /// Estimated visibility in metres derived from camera score alone.
    @Published var visibilityRange: Double = 100.0
    /// True once the capture session is running.
    @Published var isRunning: Bool = false

    // MARK: Private

    private let captureSession  = AVCaptureSession()
    private let videoOutput     = AVCaptureVideoDataOutput()
    private let analysisQueue   = DispatchQueue(label: "fog.camera.analysis", qos: .utility)
    private let ciContext        = CIContext(options: [.useSoftwareRenderer: false])

    private var frameCounter = 0

    // Exponential moving averages for each metric
    private var emaContrast:    Double = 1.0
    private var emaSaturation:  Double = 1.0
    private var emaBrightness:  Double = 0.5   // 0.5 is neutral mid-grey

    override init() {
        super.init()
    }

    // MARK: - Session control

    func startSession() {
        guard !captureSession.isRunning else { return }
        analysisQueue.async { [weak self] in
            self?.configureAndStart()
        }
    }

    func stopSession() {
        analysisQueue.async { [weak self] in
            self?.captureSession.stopRunning()
            DispatchQueue.main.async { self?.isRunning = false }
        }
    }

    private func configureAndStart() {
        // ── 1. Configure (must NOT call startRunning inside this block) ───
        captureSession.beginConfiguration()

        captureSession.sessionPreset = .low   // smallest buffer → fastest analysis

        // Input: back camera
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera,
                                                    for: .video, position: .back),
              let input  = try? AVCaptureDeviceInput(device: device),
              captureSession.canAddInput(input)
        else {
            captureSession.commitConfiguration()   // always commit even on early exit
            return
        }
        captureSession.addInput(input)

        // Output
        videoOutput.setSampleBufferDelegate(self, queue: analysisQueue)
        videoOutput.alwaysDiscardsLateVideoFrames = true
        guard captureSession.canAddOutput(videoOutput) else {
            captureSession.commitConfiguration()
            return
        }
        captureSession.addOutput(videoOutput)

        // Portrait orientation
        if let connection = videoOutput.connection(with: .video) {
            if connection.isVideoRotationAngleSupported(90) {
                connection.videoRotationAngle = 90
            }
        }

        // ── 2. Commit BEFORE starting ──────────────────────────────────
        captureSession.commitConfiguration()

        // ── 3. Start only after configuration is fully committed ───────
        captureSession.startRunning()
        DispatchQueue.main.async { self.isRunning = true }
    }
}

// MARK: - AVCaptureVideoDataOutputSampleBufferDelegate

extension CameraFogAnalyzer: AVCaptureVideoDataOutputSampleBufferDelegate {

    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        // Throttle: analyse every 12th frame (~5 Hz at 60 fps, ~4 Hz at 30 fps)
        frameCounter += 1
        guard frameCounter % 12 == 0 else { return }

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)

        // ── 1. Downscale to 128×96 for speed ──────────────────────────────
        let thumb = ciImage.transformed(
            by: CGAffineTransform(scaleX: 128.0 / ciImage.extent.width,
                                  y:  96.0 / ciImage.extent.height))

        // ── 2. Area-average stats (fast, no per-pixel loop) ───────────────
        guard let avgFilter = CIFilter(name: "CIAreaAverage",
                                       parameters: [kCIInputImageKey: thumb,
                                                    kCIInputExtentKey: CIVector(cgRect: thumb.extent)]),
              let avgOutput = avgFilter.outputImage
        else { return }

        var avgPixel = [UInt8](repeating: 0, count: 4)
        ciContext.render(avgOutput,
                         toBitmap: &avgPixel,
                         rowBytes: 4,
                         bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
                         format: .RGBA8,
                         colorSpace: CGColorSpaceCreateDeviceRGB())
        let meanR = Double(avgPixel[0]) / 255.0
        let meanG = Double(avgPixel[1]) / 255.0
        let meanB = Double(avgPixel[2]) / 255.0
        let meanLum = 0.299 * meanR + 0.587 * meanG + 0.114 * meanB

        // ── 3. Saturation via HSV conversion of the mean colour ───────────
        let maxC = max(meanR, meanG, meanB)
        let minC = min(meanR, meanG, meanB)
        let saturation = maxC > 0 ? (maxC - minC) / maxC : 0.0

        // ── 4. RMS Contrast via variance (requires per-pixel render) ──────
        //  Render thumb to a small RGBA bitmap and compute luminance variance.
        let w = 128, h = 96
        var bitmap = [UInt8](repeating: 0, count: w * h * 4)
        ciContext.render(thumb,
                         toBitmap: &bitmap,
                         rowBytes: w * 4,
                         bounds: CGRect(x: 0, y: 0, width: w, height: h),
                         format: .RGBA8,
                         colorSpace: CGColorSpaceCreateDeviceRGB())

        var sumLum  = 0.0
        var sumSq   = 0.0
        let nPixels = w * h
        for i in stride(from: 0, to: nPixels * 4, by: 4) {
            let l = 0.299 * Double(bitmap[i])     / 255.0
                  + 0.587 * Double(bitmap[i + 1]) / 255.0
                  + 0.114 * Double(bitmap[i + 2]) / 255.0
            sumLum += l
            sumSq  += l * l
        }
        let mean     = sumLum / Double(nPixels)
        let variance = sumSq  / Double(nPixels) - mean * mean
        let contrast = sqrt(max(0, variance))   // RMS contrast ∈ [0, ~0.5]

        // ── 5. Normalise & score ──────────────────────────────────────────
        // Fog suppresses contrast and saturation while inflating brightness.
        // Each sub-score ∈ [0, 1] where 1 = clear condition.

        // Contrast: typical clear outdoor ≥ 0.12, foggy < 0.04
        let contrastScore  = min(1.0, contrast / 0.12)

        // Saturation: clear ≥ 0.15, foggy ≈ 0
        let satScore       = min(1.0, saturation / 0.15)

        // Brightness: clear sky ≈ 0.3–0.6; fog inflates toward 0.8+
        // Score = 1 when luminance is in the "normal" band, degrades above 0.7
        let brightScore    = meanLum < 0.7 ? 1.0 : max(0.0, 1.0 - (meanLum - 0.7) / 0.3)

        // ── 6. EMA smoothing (α = 0.35 new, 0.65 old) ────────────────────
        let α = 0.35
        emaContrast   = emaContrast   * (1 - α) + contrastScore * α
        emaSaturation = emaSaturation * (1 - α) + satScore       * α
        emaBrightness = emaBrightness * (1 - α) + brightScore    * α

        // Weighted combination: contrast most reliable, saturation secondary
        let score = 0.50 * emaContrast + 0.30 * emaSaturation + 0.20 * emaBrightness

        // ── 7. Map score → estimated visibility ──────────────────────────
        // score ∈ [0, 1] → visibility in metres (log-scale mapping)
        //   1.0  → 100 m (clear)  | 0.65 → 22 m  | 0.40 → 10 m
        //   0.20 → 3.5 m          | 0.00 → 1.0 m
        let vis: Double
        switch score {
        case 0.65...:      vis = 100.0
        case 0.40..<0.65:  vis =  22.0
        case 0.20..<0.40:  vis =  10.0
        case 0.05..<0.20:  vis =   3.5
        default:           vis =   1.0
        }

        // ── 8. Publish on Main ────────────────────────────────────────────
        let finalScore = score
        let finalVis   = vis
        DispatchQueue.main.async { [weak self] in
            self?.cameraScore     = finalScore
            self?.visibilityRange = finalVis
        }
    }
}
