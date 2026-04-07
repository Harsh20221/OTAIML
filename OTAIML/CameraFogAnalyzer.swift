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
    /// Near-lens haze intensity [0,1], higher means plume/fog likely near camera.
    @Published var nearLensHaze: Double = 0.0
    /// True once the capture session is running.
    @Published var isRunning: Bool = false

    // MARK: Private

    let captureSession          = AVCaptureSession()
    private let videoOutput     = AVCaptureVideoDataOutput()
    private let analysisQueue   = DispatchQueue(label: "fog.camera.analysis", qos: .utility)
    private let ciContext        = CIContext(options: [.useSoftwareRenderer: false])

    private var frameCounter   = 0
    private var arFrameCounter = 0

    /// Live 128×96 thumbnail published for the sensor feed UI card.
    /// Updated by both the AVFoundation path (no LiDAR) and the ARKit path (LiDAR device).
    @Published var previewImage: CGImage? = nil

    // Exponential moving averages for each metric
    private var emaContrast:    Double = 1.0
    private var emaSaturation:  Double = 1.0
    private var emaBrightness:  Double = 0.5   // 0.5 is neutral mid-grey
    private var emaVisibility:  Double = 100.0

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

    // MARK: – ARKit feed

    /// Called by LiDARManager for every ARFrame (throttled to ~5 Hz internally).
    /// ARKit and AVFoundation CANNOT both access the camera at the same time.
    /// On LiDAR devices the AVCaptureSession is never started; we reuse the
    /// camera image ARKit already captures for world tracking.
    func analyzeARFrame(_ pixelBuffer: CVPixelBuffer) {
        arFrameCounter += 1
        guard arFrameCounter % 12 == 0 else { return }
        let ci = CIImage(cvPixelBuffer: pixelBuffer)
        analysisQueue.async { [weak self] in self?.processFrame(ci) }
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
        processFrame(CIImage(cvPixelBuffer: pixelBuffer))
    }

    // MARK: – Shared analysis (used by both AVFoundation and ARKit paths)

    func processFrame(_ ciImage: CIImage) {
        // ── 1. Downscale to 128×96 ────────────────────────────────────────
        let thumb = ciImage.transformed(
            by: CGAffineTransform(scaleX: 128.0 / ciImage.extent.width,
                                  y:  96.0 / ciImage.extent.height))

        // ── 2. Area-average stats ─────────────────────────────────────────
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
        let meanR   = Double(avgPixel[0]) / 255.0
        let meanG   = Double(avgPixel[1]) / 255.0
        let meanB   = Double(avgPixel[2]) / 255.0
        let meanLum = 0.299 * meanR + 0.587 * meanG + 0.114 * meanB

        // ── 3. Saturation ─────────────────────────────────────────────────
        let maxC = max(meanR, meanG, meanB)
        let minC = min(meanR, meanG, meanB)
        let saturation = maxC > 0 ? (maxC - minC) / maxC : 0.0

        // ── 4. RMS Contrast ───────────────────────────────────────────────
        let w = 128, h = 96
        var bitmap = [UInt8](repeating: 0, count: w * h * 4)
        ciContext.render(thumb,
                         toBitmap: &bitmap,
                         rowBytes: w * 4,
                         bounds: CGRect(x: 0, y: 0, width: w, height: h),
                         format: .RGBA8,
                         colorSpace: CGColorSpaceCreateDeviceRGB())

        var sumLum = 0.0;  var sumSq = 0.0
        var centerSumLum = 0.0; var centerSumSq = 0.0
        var centerSatSum = 0.0
        var centerCount  = 0
        let cx0 = w * 3 / 10, cx1 = w * 7 / 10
        let cy0 = h * 3 / 10, cy1 = h * 7 / 10
        let nPixels = w * h
        for y in 0..<h {
            for x in 0..<w {
                let i = (y * w + x) * 4
                let r = Double(bitmap[i])     / 255.0
                let g = Double(bitmap[i + 1]) / 255.0
                let b = Double(bitmap[i + 2]) / 255.0

                let l = 0.299 * r + 0.587 * g + 0.114 * b
                sumLum += l
                sumSq += l * l

                if x >= cx0 && x < cx1 && y >= cy0 && y < cy1 {
                    centerSumLum += l
                    centerSumSq += l * l
                    let pxMax = max(r, g, b)
                    let pxMin = min(r, g, b)
                    let pxSat = pxMax > 0 ? (pxMax - pxMin) / pxMax : 0.0
                    centerSatSum += pxSat
                    centerCount += 1
                }
            }
        }
        let mean     = sumLum / Double(nPixels)
        let variance = sumSq  / Double(nPixels) - mean * mean
        let contrast = sqrt(max(0, variance))

        let centerMean = centerCount > 0 ? centerSumLum / Double(centerCount) : mean
        let centerVar  = centerCount > 0 ? centerSumSq / Double(centerCount) - centerMean * centerMean : variance
        let centerContrast = sqrt(max(0, centerVar))
        let centerSat = centerCount > 0 ? centerSatSum / Double(centerCount) : saturation

        // ── 5. Normalise & score ──────────────────────────────────────────
        // Tuned for higher fog sensitivity: require stronger contrast/saturation
        // to classify a frame as truly clear.
        let contrastScore = min(1.0, contrast   / 0.18)
        let satScore      = min(1.0, saturation / 0.24)
        let brightScore   = meanLum < 0.7 ? 1.0 : max(0.0, 1.0 - (meanLum - 0.7) / 0.3)
        let centerContrastScore = min(1.0, centerContrast / 0.13)
        let centerSatScore      = min(1.0, centerSat      / 0.20)
        let centerBrightScore   = centerMean < 0.72 ? 1.0 : max(0.0, 1.0 - (centerMean - 0.72) / 0.28)

        // Local haze detector for vaporiser-like plumes near the lens.
        let localHaze = min(1.0, max(0.0,
            0.60 * (1.0 - centerContrastScore)
          + 0.25 * (1.0 - centerSatScore)
          + 0.15 * (1.0 - centerBrightScore)
        ))

                let moderateNearLensHaze = centerContrast < 0.060 && centerSat < 0.24 && centerMean > 0.38
                let severeNearLensHaze   = centerContrast < 0.045 && centerSat < 0.20 && centerMean > 0.42

        // ── 6. EMA smoothing ──────────────────────────────────────────────
        let α = 0.50
        emaContrast   = emaContrast   * (1 - α) + contrastScore * α
        emaSaturation = emaSaturation * (1 - α) + satScore       * α
        emaBrightness = emaBrightness * (1 - α) + brightScore    * α
        let baseScore = 0.55 * emaContrast + 0.25 * emaSaturation + 0.20 * emaBrightness
        var score = max(0.0, baseScore * (1.0 - 0.45 * localHaze))
        if severeNearLensHaze {
            score = min(score, 0.14)
        } else if moderateNearLensHaze {
            score = min(score, 0.28)
        }

        let hazeSignal: Double = {
            if severeNearLensHaze { return max(localHaze, 0.95) }
            if moderateNearLensHaze { return max(localHaze, 0.70) }
            return localHaze
        }()

        // ── 7. Map score → visibility (continuous + temporal smoothing) ──
        let visRaw = mapScoreToVisibility(score)
        let visAlpha: Double = severeNearLensHaze ? 0.46 : (moderateNearLensHaze ? 0.34 : 0.24)
        emaVisibility = emaVisibility * (1.0 - visAlpha) + visRaw * visAlpha
        let vis = min(100.0, max(0.5, emaVisibility))

        // ── 8. Publish: score + visibility + live preview thumbnail ───────
        // createCGImage is safe to call on the analysis queue.
        let previewCG = ciContext.createCGImage(thumb, from: thumb.extent)
        let s = score;  let v = vis; let haze = hazeSignal
        DispatchQueue.main.async { [weak self] in
            self?.cameraScore     = s
            self?.visibilityRange = v
            self?.nearLensHaze    = haze
            if let img = previewCG { self?.previewImage = img }
        }
    }

    private func mapScoreToVisibility(_ score: Double) -> Double {
        let s = min(1.0, max(0.0, score))
        switch s {
        case ..<0.24:
            return lerp(s, x0: 0.00, x1: 0.24, y0: 1.0,  y1: 3.5)
        case ..<0.42:
            return lerp(s, x0: 0.24, x1: 0.42, y0: 3.5,  y1: 10.0)
        case ..<0.62:
            return lerp(s, x0: 0.42, x1: 0.62, y0: 10.0, y1: 22.0)
        case ..<0.84:
            return lerp(s, x0: 0.62, x1: 0.84, y0: 22.0, y1: 55.0)
        default:
            return lerp(s, x0: 0.84, x1: 1.00, y0: 55.0, y1: 100.0)
        }
    }

    private func lerp(_ x: Double, x0: Double, x1: Double, y0: Double, y1: Double) -> Double {
        guard x1 > x0 else { return y1 }
        let t = min(1.0, max(0.0, (x - x0) / (x1 - x0)))
        return y0 + t * (y1 - y0)
    }
}
//*explanation---
//?This code implements a sophisticated fog detection system that analyzes camera feeds to estimate visibility conditions in real-time. The system is built on solid physics principles and demonstrates excellent software architecture for real-time image processing on iOS devices.Core Physics and Detection Strategy The analyzer leverages three key photometric signatures that fog produces in camera images. When fog (fine water droplets) is present, it scatters light in predictable ways: contrast collapses because scattered light fills in dark areas, overall brightness increases due to scattered skylight, and color saturation drains as the image shifts toward grayscale. These three metrics are combined into a single normalized score where 1.0 represents clear conditions and 0.0 indicates dense fog. Dual Camera Architecture . The system cleverly handles both standard iOS devices and LiDAR-equipped devices through two distinct pathways. For standard devices, it uses AVCaptureSession to directly access the rear camera. For LiDAR devices, it integrates with ARKit to reuse the camera frames ARKit already captures for world tracking, avoiding the conflict that would occur if both systems tried to access the camera simultaneously. This design pattern ensures compatibility across the entire iOS device ecosystem.Performance-Optimized Processing PipelineThe image analysis pipeline is designed for efficiency and real-time performance. Incoming frames are throttled to approximately 5 Hz by processing only every 12th frame, which is sufficient for fog detection while minimizing CPU usage. Each frame is downscaled to a tiny 128×96 thumbnail before analysis, dramatically reducing computational overhead while preserving the statistical properties needed for fog detection.

//*Mathematical Analysis and Scoring
//?The core analysis involves three sophisticated calculations. For contrast measurement, the system computes RMS contrast by calculating the standard deviation of luminance values across all pixels - fog reduces this dramatically. Saturation is measured using the standard formula (max - min) / max for RGB channels, which drops toward zero in foggy conditions. Brightness analysis uses the standard luminance formula (0.299×R + 0.587×G + 0.114×B) to detect the characteristic brightening fog produces.
//*Temporal Smoothing and Score Fusion
//?Rather than using raw frame-by-frame measurements, the system employs exponential moving averages (EMA) with a smoothing factor of 0.35 to reduce noise and provide stable readings. The three smoothed metrics are then weighted and combined (50% contrast, 30% saturation, 20% brightness) into a final score. This weighting reflects the relative reliability of each metric for fog detection, with contrast being the most reliable indicator.

//*Visibility Mapping and Threading
//?The final camera score is mapped to discrete visibility ranges using a switch statement that reflects real-world visibility categories used in aviation and meteorology (100m, 22m, 10m, 3.5m, 1m). The entire analysis runs on a background queue with .utility quality of service, while all UI updates are dispatched to the main queue to ensure smooth user interface performance.

//*Key Implementation Details
//?One notable aspect is the careful session management in configureAndStart(), which follows the critical pattern of completing all configuration before starting the capture session. The code also demonstrates good memory management with [weak self] captures and proper error handling that always commits the capture session configuration even when encountering errors. The dual-counter system (frameCounter and arFrameCounter) ensures consistent throttling regardless of which camera pathway is active