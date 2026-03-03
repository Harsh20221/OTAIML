//
//  FogFusionEngine.swift
//  OTAIML
//
//  Sensor-fusion layer combining LiDAR and camera fog estimates.
//
//  Algorithm: Adaptive Simulated Annealing (ASA)
//  ─────────────────────────────────────────────
//  Simulated Annealing (SA) is a stochastic optimisation algorithm that
//  searches for the global minimum of an energy function by:
//    1. Perturbing the current solution by a random step.
//    2. Always accepting improvements (ΔE < 0).
//    3. Accepting regressions with probability P = exp(–ΔE / T).
//    4. Cooling T over time: T(k) = T₀ × α^k
//
//  "Adaptive" means the perturbation step size σ and cooling rate α
//  themselves adapt based on recent acceptance history:
//    • High acceptance rate (σ too small) → increase σ to explore more.
//    • Low acceptance rate  (σ too large) → shrink σ for finer search.
//
//  What we optimise
//  ────────────────
//  State:   w = (w_lidar, w_camera)  where w_lidar + w_camera = 1, both ≥ 0.
//           Enforced via softmax:  w_i = exp(θ_i) / Σ exp(θ_j)
//           Optimise θ = (θ_lidar, θ_camera) ∈ ℝ² unconstrained.
//
//  Energy:  E(θ) = Σ_i [ (fused_vis - sensor_i_vis)² × sensorReliability_i ]
//           → penalises divergence from reliable sensors.
//           → if LiDAR is unavailable its weight term is excluded.
//
//  Output:  fusedVisibility  (metres)
//           fusedFogLevel    (FogLevel enum)
//           weights          (Float, Float) → shown in debug UI
//
//  Timing:  Called every ~500 ms (tied to LiDAR 2 Hz tick).
//           One ASA micro-iteration per call keeps CPU negligible.

import Foundation
import SwiftUI
import Combine

// MARK: - SensorReading

struct SensorReading {
    let visibility: Double   // metres; < 0 = unavailable
    let score:      Double   // confidence [0,1]: higher = more reliable this frame
}

// MARK: - FogFusionEngine

@MainActor
final class FogFusionEngine: ObservableObject {

    // MARK: Published outputs

    @Published var fusedVisibility: Double  = 100.0
    @Published var fusedFogLevel:   FogLevel = .clear
    @Published var wLidar:  Double = 0.5    // current weight for LiDAR  (display only)
    @Published var wCamera: Double = 0.5    // current weight for camera (display only)

    // MARK: ASA state

    // θ = (θ_lidar, θ_camera) — unbounded; weights derived via softmax
    private var theta: (Double, Double) = (0.0, 0.0)   // equal weights initially

    private var temperature: Double = 1.0      // T₀
    private let coolingRate:  Double = 0.98    // α per iteration
    private let tempFloor:    Double = 0.01    // T_min — keep some exploration
    private let tempReset:    Double = 1.0     // reheat if sensors diverge strongly

    private var stepSize:  Double = 0.3        // σ for gaussian perturbation
    private let stepMin:   Double = 0.02
    private let stepMax:   Double = 1.5

    // Acceptance tracking for adaptive step size (rolling window of 20)
    private var recentAccepts: [Bool] = []
    private let windowSize = 20

    // Current best energy
    private var bestEnergy: Double = .infinity

    // MARK: - Public API

    /// Feed new sensor readings; returns the fused visibility (metres).
    @discardableResult
    func update(lidar: SensorReading, camera: SensorReading) -> Double {

        // ── Softmax weights from current θ ───────────────────────────────
        let (wL, wC) = softmax(theta)

        // ── Fused estimate ────────────────────────────────────────────────
        let fused = fusedEstimate(wL: wL, wC: wC, lidar: lidar, camera: camera)

        // ── Energy ────────────────────────────────────────────────────────
        let eNow = energy(fused: fused, lidar: lidar, camera: camera)

        // ── ASA perturbation ──────────────────────────────────────────────
        let dTheta0 = sampleGaussian() * stepSize
        let dTheta1 = sampleGaussian() * stepSize
        let thetaNew: (Double, Double) = (theta.0 + dTheta0, theta.1 + dTheta1)

        let (wLn, wCn) = softmax(thetaNew)
        let fusedNew   = fusedEstimate(wL: wLn, wC: wCn, lidar: lidar, camera: camera)
        let eNew       = energy(fused: fusedNew, lidar: lidar, camera: camera)

        let deltaE = eNew - eNow
        let accepted: Bool
        if deltaE < 0 {
            accepted = true                                           // always accept improvements
        } else {
            let prob = exp(-deltaE / max(temperature, 1e-9))
            accepted = Double.random(in: 0..<1) < prob
        }

        if accepted {
            theta = thetaNew
        }

        // ── Track acceptance & adapt step size ───────────────────────────
        recentAccepts.append(accepted)
        if recentAccepts.count > windowSize { recentAccepts.removeFirst() }

        if recentAccepts.count == windowSize {
            let acceptRate = Double(recentAccepts.filter { $0 }.count) / Double(windowSize)
            if acceptRate > 0.70 {
                stepSize = min(stepSize * 1.1, stepMax)   // explore more
            } else if acceptRate < 0.30 {
                stepSize = max(stepSize * 0.9, stepMin)   // fine-tune
            }
        }

        // ── Cool temperature ──────────────────────────────────────────────
        temperature = max(temperature * coolingRate, tempFloor)

        // ── Reheat when sensors strongly disagree (new environmental state)
        let sensorDivergence = abs((lidar.visibility >= 0 ? lidar.visibility : fused) - camera.visibility)
        if sensorDivergence > 40 {
            temperature = max(temperature, tempReset * 0.5)
        }

        // ── Recompute best fused with current (possibly updated) θ ────────
        let (wLf, wCf) = softmax(theta)
        let fusedFinal  = fusedEstimate(wL: wLf, wC: wCf, lidar: lidar, camera: camera)
        let level        = FogLevel.from(visibility: Float(fusedFinal))

        // ── Track global best ─────────────────────────────────────────────
        let eFinal = energy(fused: fusedFinal, lidar: lidar, camera: camera)
        if eFinal < bestEnergy { bestEnergy = eFinal }

        // ── Publish ───────────────────────────────────────────────────────
        fusedVisibility = fusedFinal
        fusedFogLevel   = level
        wLidar          = wLf
        wCamera         = wCf

        return fusedFinal
    }

    // MARK: - Helpers

    /// Weighted average; skips unavailable sensors.
    private func fusedEstimate(wL: Double, wC: Double,
                               lidar: SensorReading, camera: SensorReading) -> Double {
        let lidarOK  = lidar.visibility  >= 0
        let cameraOK = camera.visibility >= 0

        switch (lidarOK, cameraOK) {
        case (true, true):
            return wL * lidar.visibility + wC * camera.visibility
        case (true, false):
            return lidar.visibility
        case (false, true):
            return camera.visibility
        case (false, false):
            return fusedVisibility   // hold last known
        }
    }

    /// Energy = weighted mean-squared deviation from each available sensor.
    private func energy(fused: Double,
                        lidar: SensorReading, camera: SensorReading) -> Double {
        var e = 0.0
        var n = 0.0
        if lidar.visibility >= 0 {
            let diff = fused - lidar.visibility
            e += lidar.score  * diff * diff
            n += lidar.score
        }
        if camera.visibility >= 0 {
            let diff = fused - camera.visibility
            e += camera.score * diff * diff
            n += camera.score
        }
        return n > 0 ? e / n : 0
    }

    /// Softmax: (θ₀, θ₁) → (w₀, w₁) with w₀ + w₁ = 1, both > 0.
    private func softmax(_ t: (Double, Double)) -> (Double, Double) {
        let e0 = exp(t.0);  let e1 = exp(t.1)
        let s  = e0 + e1
        return (e0 / s, e1 / s)
    }

    /// Box-Muller standard normal sample.
    private func sampleGaussian() -> Double {
        let u1 = Double.random(in: 1e-10...1.0)
        let u2 = Double.random(in: 0.0..<1.0)
        return sqrt(-2.0 * log(u1)) * cos(2.0 * .pi * u2)
    }
}
