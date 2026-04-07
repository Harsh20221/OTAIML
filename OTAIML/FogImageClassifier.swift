//
//  FogImageClassifier.swift
//  OTAIML
//
//  Offline fog classification for Test Mode image uploads.
//

import Foundation
import CoreImage
import UIKit

struct FogImageAssessment {
    let fogLevel: FogLevel
    let severityLabel: String
    let visibilityMetres: Double
    let clarityScore: Double
    let confidence: Double
    let nearLensHaze: Double
}

enum FogImageClassifier {

    private static let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    static func classify(uiImage: UIImage) -> FogImageAssessment? {
        guard let cgImage = uiImage.cgImage else { return nil }
        return classify(cgImage: cgImage)
    }

    static func classify(cgImage: CGImage) -> FogImageAssessment? {
        classify(ciImage: CIImage(cgImage: cgImage))
    }

    static func classify(ciImage: CIImage) -> FogImageAssessment? {
        guard ciImage.extent.width > 1, ciImage.extent.height > 1 else { return nil }

        let thumbWidth = 160.0
        let thumbHeight = 120.0
        let thumb = ciImage.transformed(
            by: CGAffineTransform(scaleX: thumbWidth / ciImage.extent.width,
                                  y: thumbHeight / ciImage.extent.height)
        )

        guard
            let avgFilter = CIFilter(name: "CIAreaAverage", parameters: [
                kCIInputImageKey: thumb,
                kCIInputExtentKey: CIVector(cgRect: thumb.extent)
            ]),
            let avgOutput = avgFilter.outputImage
        else {
            return nil
        }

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

        let maxC = max(meanR, meanG, meanB)
        let minC = min(meanR, meanG, meanB)
        let saturation = maxC > 0 ? (maxC - minC) / maxC : 0.0

        let w = Int(thumbWidth)
        let h = Int(thumbHeight)
        var bitmap = [UInt8](repeating: 0, count: w * h * 4)
        ciContext.render(thumb,
                         toBitmap: &bitmap,
                         rowBytes: w * 4,
                         bounds: CGRect(x: 0, y: 0, width: w, height: h),
                         format: .RGBA8,
                         colorSpace: CGColorSpaceCreateDeviceRGB())

        var sumLum = 0.0
        var sumSq = 0.0
        var centerSumLum = 0.0
        var centerSumSq = 0.0
        var centerSatSum = 0.0
        var centerCount = 0

        let cx0 = w * 3 / 10
        let cx1 = w * 7 / 10
        let cy0 = h * 3 / 10
        let cy1 = h * 7 / 10

        for y in 0..<h {
            for x in 0..<w {
                let i = (y * w + x) * 4
                let r = Double(bitmap[i]) / 255.0
                let g = Double(bitmap[i + 1]) / 255.0
                let b = Double(bitmap[i + 2]) / 255.0

                let lum = 0.299 * r + 0.587 * g + 0.114 * b
                sumLum += lum
                sumSq += lum * lum

                if x >= cx0 && x < cx1 && y >= cy0 && y < cy1 {
                    centerSumLum += lum
                    centerSumSq += lum * lum
                    let localMax = max(r, g, b)
                    let localMin = min(r, g, b)
                    let localSat = localMax > 0 ? (localMax - localMin) / localMax : 0.0
                    centerSatSum += localSat
                    centerCount += 1
                }
            }
        }

        let count = Double(w * h)
        let globalMean = sumLum / count
        let globalVariance = sumSq / count - globalMean * globalMean
        let contrast = sqrt(max(0, globalVariance))

        let cCount = max(1, centerCount)
        let centerMean = centerSumLum / Double(cCount)
        let centerVar = centerSumSq / Double(cCount) - centerMean * centerMean
        let centerContrast = sqrt(max(0, centerVar))
        let centerSat = centerSatSum / Double(cCount)

        let contrastScore = min(1.0, contrast / 0.18)
        let satScore = min(1.0, saturation / 0.24)
        let brightScore = meanLum < 0.7 ? 1.0 : max(0.0, 1.0 - (meanLum - 0.7) / 0.3)

        let centerContrastScore = min(1.0, centerContrast / 0.13)
        let centerSatScore = min(1.0, centerSat / 0.20)
        let centerBrightScore = centerMean < 0.72 ? 1.0 : max(0.0, 1.0 - (centerMean - 0.72) / 0.28)

        let localHaze = min(1.0, max(0.0,
            0.60 * (1.0 - centerContrastScore)
            + 0.25 * (1.0 - centerSatScore)
            + 0.15 * (1.0 - centerBrightScore)
        ))

        let moderateNearLensHaze = centerContrast < 0.060 && centerSat < 0.24 && centerMean > 0.38
        let severeNearLensHaze = centerContrast < 0.045 && centerSat < 0.20 && centerMean > 0.42

        let baseScore = 0.55 * contrastScore + 0.25 * satScore + 0.20 * brightScore
        var clarity = max(0.0, baseScore * (1.0 - 0.45 * localHaze))

        if severeNearLensHaze {
            clarity = min(clarity, 0.14)
        } else if moderateNearLensHaze {
            // Keep moderate haze in a middle band so camera-only mode can
            // surface "Moderately Foggy" instead of collapsing to dense.
            clarity = min(clarity, 0.36)
        }

        let hazeSignal: Double = {
            if severeNearLensHaze { return max(localHaze, 0.95) }
            if moderateNearLensHaze { return max(localHaze, 0.70) }
            return localHaze
        }()

        let visibility = mapScoreToVisibility(clarity)
        let level = FogLevel.from(visibility: Float(visibility))

        return FogImageAssessment(
            fogLevel: level,
            severityLabel: severityLabel(for: level),
            visibilityMetres: visibility,
            clarityScore: clarity,
            confidence: confidence(for: clarity),
            nearLensHaze: hazeSignal
        )
    }

    private static func mapScoreToVisibility(_ score: Double) -> Double {
        // Piecewise-linear mapping avoids hard quantization so nearby images
        // produce nearby visibility values instead of snapping to fixed points.
        let s = min(1.0, max(0.0, score))

        if s >= 0.86 { return 100.0 }
        if s >= 0.70 { return lerp(x: s, x0: 0.70, y0: 22.0, x1: 0.86, y1: 100.0) }
        if s >= 0.52 { return lerp(x: s, x0: 0.52, y0: 14.0, x1: 0.70, y1: 22.0) }
        if s >= 0.22 { return lerp(x: s, x0: 0.22, y0: 8.0,  x1: 0.52, y1: 14.0) }
        if s >= 0.12 { return lerp(x: s, x0: 0.12, y0: 3.5,  x1: 0.22, y1: 8.0) }
        return lerp(x: s, x0: 0.0,  y0: 1.0,  x1: 0.12, y1: 3.5)
    }

    private static func lerp(x: Double,
                             x0: Double,
                             y0: Double,
                             x1: Double,
                             y1: Double) -> Double {
        guard x1 > x0 else { return y0 }
        let t = min(1.0, max(0.0, (x - x0) / (x1 - x0)))
        return y0 + t * (y1 - y0)
    }

    private static func severityLabel(for level: FogLevel) -> String {
        switch level {
        case .clear:
            return "Clear"
        case .light:
            return "Light Fog"
        case .moderate:
            return "Moderate Fog"
        case .dense:
            return "Dense Fog"
        case .veryDense:
            return "Very Dense Fog"
        case .unavailable:
            return "Unavailable"
        }
    }

    private static func confidence(for score: Double) -> Double {
        let boundaries: [Double] = [0.86, 0.70, 0.52, 0.22, 0.12]
        let nearest = boundaries.map { abs(score - $0) }.min() ?? 0.0
        let normalized = min(1.0, max(0.0, nearest / 0.20))
        return 0.45 + 0.55 * normalized
    }
}
