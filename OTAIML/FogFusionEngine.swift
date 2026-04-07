
//  FogFusionEngine.swift
//  OTAIML
//
//  Sensor-fusion layer: three algorithms run in parallel, ensembled by
//  inverse-energy weighting so the most accurate algorithm dominates.
//
//  ─────────────────────────────────────────────────────────────────────
//  Algorithm 1 — Adaptive Simulated Annealing (ASA)
//  ─────────────────────────────────────────────────────────────────────
//  Stochastic global-search.  Accepts regressions with P = exp(–ΔE/T).
//  Adaptive step-size σ: grows when acceptance-rate > 70 % (explore),
//  shrinks when < 30 % (fine-tune).
//
//  ─────────────────────────────────────────────────────────────────────
//  Algorithm 2 — Particle Swarm Optimisation (PSO)
//  ─────────────────────────────────────────────────────────────────────
//  6 particles explore (θ_lidar, θ_camera).  Each particle is pulled
//  toward its own personal best and the global best across the swarm.
//    v(t+1) = w·v(t) + c₁·r₁·(pBest−x) + c₂·r₂·(gBest−x)
//    x(t+1) = x(t) + v(t+1)
//
//  ─────────────────────────────────────────────────────────────────────
//  Algorithm 3 — Gradient Descent + Momentum (GDM)
//  ─────────────────────────────────────────────────────────────────────
//  Numerical gradient via finite differences; momentum for speed:
//    m(t+1) = β·m(t) + η·∇E(θ)
//    θ(t+1) = θ(t) − m(t+1)
//
//  ─────────────────────────────────────────────────────────────────────
//  Ensemble
//  ─────────────────────────────────────────────────────────────────────
//  weight_i = exp(−k·E_i) / Σ exp(−k·E_j)   (lower energy → higher weight)
//  θ_ensemble = Σ weight_i · θ_i
//  fusedVisibility = fusedEstimate( softmax(θ_ensemble) )
//

import Foundation
import SwiftUI
import Combine

// MARK: - SensorReading

struct SensorReading {
    let visibility: Double   // metres; < 0 = unavailable
    let score:      Double   // confidence [0,1]: higher = more reliable this frame
}

enum FusionAlgorithmMode: String, CaseIterable, Identifiable {
    case ensemble = "Ensemble"
    case asa = "ASA"
    case pso = "PSO"
    case gd = "GD+Momentum"
    case aStar = "A* Search"

    var id: String { rawValue }

    var shortName: String {
        switch self {
        case .ensemble: return "Ensemble"
        case .asa: return "ASA"
        case .pso: return "PSO"
        case .gd: return "GD"
        case .aStar: return "A*"
        }
    }
}

// MARK: - PSO Particle (private)

private struct Particle {
    var pos:        (Double, Double)    // (θ_lidar, θ_camera)
    var vel:        (Double, Double)    // velocity in θ-space
    var pBest:      (Double, Double)    // personal best position
    var pBestEnergy: Double = .infinity
}

// MARK: - FogFusionEngine

@MainActor
final class FogFusionEngine: ObservableObject {

    // MARK: Published outputs

    // MARK: – Published outputs

    @Published var fusedVisibility: Double   = 100.0
    @Published var fusedFogLevel:   FogLevel = .clear
    @Published var wLidar:          Double   = 0.5
    @Published var wCamera:         Double   = 0.5

    /// Ensemble contribution of each algorithm ∈ [0,1], sum ≈ 1.
    @Published var asaContrib:   Double = 1.0 / 3.0
    @Published var psoContrib:   Double = 1.0 / 3.0
    @Published var gdContrib:    Double = 1.0 / 3.0
    @Published var aStarContrib: Double = 0.0
    @Published var dominantAlgo: String = "Ensemble"

    // MARK: – ASA state

    private var asaTheta:    (Double, Double) = (0.0, 0.0)
    private var temperature: Double = 1.0
    private let coolingRate: Double = 0.98
    private let tempFloor:   Double = 0.01
    private let tempReset:   Double = 1.0

    private var stepSize:  Double = 0.30
    private let stepMin:   Double = 0.02
    private let stepMax:   Double = 1.50

    private var recentAccepts: [Bool] = []
    private let windowSize = 20
    private var asaBestEnergy: Double = .infinity

    // MARK: – PSO state

    private var particles:          [Particle] = []
    private var psoGlobalBest:       (Double, Double) = (0.0, 0.0)
    private var psoGlobalBestEnergy: Double = .infinity

    private let psoW:      Double = 0.72    // inertia weight
    private let psoC1:     Double = 1.49    // cognitive coefficient
    private let psoC2:     Double = 1.49    // social coefficient
    private let psoMaxVel: Double = 0.80
    private let psoCount          = 6

    // MARK: – GD+Momentum state

    private var gdTheta:    (Double, Double) = (0.3, -0.3)   // slight LiDAR bias initially
    private var gdMomentum: (Double, Double) = (0.0,  0.0)
    private let gdLR:   Double = 0.10    // learning rate η
    private let gdBeta: Double = 0.85    // momentum coefficient β
    private let gdEps:  Double = 0.01    // finite-difference step ε

    // MARK: – A* best-first state

    private struct SearchNode {
        var theta: (Double, Double)
        var g: Double   // cost-so-far (energy)
        var h: Double   // heuristic
        var f: Double { g + h }
    }

    private var aStarTheta: (Double, Double) = (0.0, 0.0)
    private var aStarStep: Double = 0.35
    private let aStarStepMin: Double = 0.05
    private let aStarStepMax: Double = 1.20
    private let aStarMaxExpansions = 14
    private let aStarHeuristicWeight: Double = 0.08

    // MARK: – Init

    init() {
        initPSO()
    }

    private func initPSO() {
        particles = (0..<psoCount).map { _ in
            let p = (Double.random(in: -1.5...1.5), Double.random(in: -1.5...1.5))
            return Particle(pos: p, vel: (0, 0), pBest: p)
        }
    }

    // MARK: – Public API

    /// Feed new sensor readings; returns the ensemble-fused visibility (metres).
    @discardableResult
    func update(lidar: SensorReading,
                camera: SensorReading,
                mode: FusionAlgorithmMode = .ensemble) -> Double {

        let finalTheta: (Double, Double)
        var wASA = 0.0
        var wPSO = 0.0
        var wGD = 0.0
        var wAStar = 0.0

        switch mode {
        case .ensemble:
            // ── One step from each algorithm ─────────────────────────────
            let asaVis = stepASA(lidar: lidar, camera: camera)
            let psoVis = stepPSO(lidar: lidar, camera: camera)
            let gdVis = stepGD(lidar: lidar, camera: camera)
            let aStarVis = stepAStar(lidar: lidar, camera: camera)

            // ── Inverse-energy ensemble weights ──────────────────────────
            let k = 8.0
            let wa = exp(-k * energy(fused: asaVis,   lidar: lidar, camera: camera))
            let wp = exp(-k * energy(fused: psoVis,   lidar: lidar, camera: camera))
            let wg = exp(-k * energy(fused: gdVis,    lidar: lidar, camera: camera))
            let wx = exp(-k * energy(fused: aStarVis, lidar: lidar, camera: camera))
            let ws = wa + wp + wg + wx + 1e-12

            wASA = wa / ws
            wPSO = wp / ws
            wGD = wg / ws
            wAStar = wx / ws

            finalTheta = (
                wASA * asaTheta.0 + wPSO * psoGlobalBest.0 + wGD * gdTheta.0 + wAStar * aStarTheta.0,
                wASA * asaTheta.1 + wPSO * psoGlobalBest.1 + wGD * gdTheta.1 + wAStar * aStarTheta.1
            )

        case .asa:
            _ = stepASA(lidar: lidar, camera: camera)
            finalTheta = asaTheta
            wASA = 1.0

        case .pso:
            _ = stepPSO(lidar: lidar, camera: camera)
            finalTheta = psoGlobalBest
            wPSO = 1.0

        case .gd:
            _ = stepGD(lidar: lidar, camera: camera)
            finalTheta = gdTheta
            wGD = 1.0

        case .aStar:
            _ = stepAStar(lidar: lidar, camera: camera)
            finalTheta = aStarTheta
            wAStar = 1.0
        }

        let (wLf, wCf) = softmax(finalTheta)
        let fusedFinal = fusedEstimate(wL: wLf, wC: wCf, lidar: lidar, camera: camera)
        let level = FogLevel.from(visibility: Float(fusedFinal))

        let dominant: String
        if mode == .ensemble {
            dominant = [
                ("ASA", wASA),
                ("PSO", wPSO),
                ("GD", wGD),
                ("A*", wAStar)
            ].max(by: { $0.1 < $1.1 })?.0 ?? "Ensemble"
        } else {
            dominant = mode.shortName
        }

        // ── Publish ───────────────────────────────────────────────────────
        fusedVisibility = fusedFinal
        fusedFogLevel = level
        wLidar = wLf
        wCamera = wCf
        asaContrib = wASA
        psoContrib = wPSO
        gdContrib = wGD
        aStarContrib = wAStar
        dominantAlgo = dominant

        return fusedFinal
    }

    // MARK: – ASA step

    private func stepASA(lidar: SensorReading, camera: SensorReading) -> Double {
        let (wL, wC) = softmax(asaTheta)
        let fused    = fusedEstimate(wL: wL, wC: wC, lidar: lidar, camera: camera)
        let eNow     = energy(fused: fused, lidar: lidar, camera: camera)

        let tn = (asaTheta.0 + sampleGaussian() * stepSize,
                  asaTheta.1 + sampleGaussian() * stepSize)
        let (wLn, wCn) = softmax(tn)
        let eNew = energy(fused: fusedEstimate(wL: wLn, wC: wCn, lidar: lidar, camera: camera),
                          lidar: lidar, camera: camera)

        let dE = eNew - eNow
        let accepted = dE < 0 || Double.random(in: 0..<1) < exp(-dE / max(temperature, 1e-9))
        if accepted { asaTheta = tn }

        // Adaptive step size
        recentAccepts.append(accepted)
        if recentAccepts.count > windowSize { recentAccepts.removeFirst() }
        if recentAccepts.count == windowSize {
            let r = Double(recentAccepts.filter { $0 }.count) / Double(windowSize)
            if      r > 0.70 { stepSize = min(stepSize * 1.10, stepMax) }
            else if r < 0.30 { stepSize = max(stepSize * 0.90, stepMin) }
        }

        temperature = max(temperature * coolingRate, tempFloor)

        let div = abs((lidar.visibility >= 0 ? lidar.visibility : fused)
                      - (camera.visibility >= 0 ? camera.visibility : fused))
        if div > 40 { temperature = max(temperature, tempReset * 0.5) }

        let (wLf, wCf) = softmax(asaTheta)
        return fusedEstimate(wL: wLf, wC: wCf, lidar: lidar, camera: camera)
    }

    // MARK: – PSO step

    private func stepPSO(lidar: SensorReading, camera: SensorReading) -> Double {
        for i in 0..<particles.count {
            let r1 = (Double.random(in: 0...1), Double.random(in: 0...1))
            let r2 = (Double.random(in: 0...1), Double.random(in: 0...1))

            var v0 = psoW * particles[i].vel.0
                   + psoC1 * r1.0 * (particles[i].pBest.0 - particles[i].pos.0)
                   + psoC2 * r2.0 * (psoGlobalBest.0       - particles[i].pos.0)
            var v1 = psoW * particles[i].vel.1
                   + psoC1 * r1.1 * (particles[i].pBest.1 - particles[i].pos.1)
                   + psoC2 * r2.1 * (psoGlobalBest.1       - particles[i].pos.1)

            v0 = max(-psoMaxVel, min(psoMaxVel, v0))
            v1 = max(-psoMaxVel, min(psoMaxVel, v1))
            particles[i].vel = (v0, v1)
            particles[i].pos = (particles[i].pos.0 + v0, particles[i].pos.1 + v1)

            let (wL, wC) = softmax(particles[i].pos)
            let e = energy(fused: fusedEstimate(wL: wL, wC: wC, lidar: lidar, camera: camera),
                           lidar: lidar, camera: camera)

            if e < particles[i].pBestEnergy {
                particles[i].pBest       = particles[i].pos
                particles[i].pBestEnergy = e
            }
            if e < psoGlobalBestEnergy {
                psoGlobalBest       = particles[i].pos
                psoGlobalBestEnergy = e
            }
        }
        let (wL, wC) = softmax(psoGlobalBest)
        return fusedEstimate(wL: wL, wC: wC, lidar: lidar, camera: camera)
    }

    // MARK: – Gradient Descent + Momentum step

    private func stepGD(lidar: SensorReading, camera: SensorReading) -> Double {
        let (wL0, wC0) = softmax(gdTheta)
        let e0 = energy(fused: fusedEstimate(wL: wL0, wC: wC0, lidar: lidar, camera: camera),
                        lidar: lidar, camera: camera)

        let (wL1, wC1) = softmax((gdTheta.0 + gdEps, gdTheta.1))
        let e1 = energy(fused: fusedEstimate(wL: wL1, wC: wC1, lidar: lidar, camera: camera),
                        lidar: lidar, camera: camera)

        let (wL2, wC2) = softmax((gdTheta.0, gdTheta.1 + gdEps))
        let e2 = energy(fused: fusedEstimate(wL: wL2, wC: wC2, lidar: lidar, camera: camera),
                        lidar: lidar, camera: camera)

        let grad0 = (e1 - e0) / gdEps
        let grad1 = (e2 - e0) / gdEps

        gdMomentum = (gdBeta * gdMomentum.0 + gdLR * grad0,
                      gdBeta * gdMomentum.1 + gdLR * grad1)
        gdTheta    = (gdTheta.0 - gdMomentum.0,
                      gdTheta.1 - gdMomentum.1)

        let (wLf, wCf) = softmax(gdTheta)
        return fusedEstimate(wL: wLf, wC: wCf, lidar: lidar, camera: camera)
    }

    // MARK: – A* best-first step

    private func stepAStar(lidar: SensorReading, camera: SensorReading) -> Double {
        let startEnergy = energyForTheta(aStarTheta, lidar: lidar, camera: camera)
        var bestTheta = aStarTheta
        var bestEnergy = startEnergy

        var open: [SearchNode] = [
            SearchNode(theta: aStarTheta, g: startEnergy, h: 0.0)
        ]
        var seen: Set<String> = [quantizedKey(aStarTheta, step: aStarStep)]

        let dirs: [(Double, Double)] = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1)
        ]

        var expansions = 0
        while !open.isEmpty && expansions < aStarMaxExpansions {
            open.sort { $0.f < $1.f }
            let node = open.removeFirst()
            expansions += 1

            if node.g < bestEnergy {
                bestEnergy = node.g
                bestTheta = node.theta
            }

            for dir in dirs {
                let next = (
                    node.theta.0 + dir.0 * aStarStep,
                    node.theta.1 + dir.1 * aStarStep
                )
                let key = quantizedKey(next, step: aStarStep)
                if seen.contains(key) { continue }
                seen.insert(key)

                let g = energyForTheta(next, lidar: lidar, camera: camera)
                let h = aStarHeuristicWeight * hypot(next.0 - aStarTheta.0,
                                                     next.1 - aStarTheta.1)
                open.append(SearchNode(theta: next, g: g, h: h))
            }
        }

        if bestEnergy < startEnergy - 1e-4 {
            aStarTheta = bestTheta
            aStarStep = min(aStarStep * 1.05, aStarStepMax)
        } else {
            aStarStep = max(aStarStep * 0.90, aStarStepMin)
        }

        let (wLf, wCf) = softmax(aStarTheta)
        return fusedEstimate(wL: wLf, wC: wCf, lidar: lidar, camera: camera)
    }

    // MARK: – Shared helpers

    private func fusedEstimate(wL: Double, wC: Double,
                                lidar: SensorReading, camera: SensorReading) -> Double {
        switch (lidar.visibility >= 0, camera.visibility >= 0) {
        case (true,  true):  return wL * lidar.visibility + wC * camera.visibility
        case (true,  false): return lidar.visibility
        case (false, true):  return camera.visibility
        case (false, false): return fusedVisibility
        }
    }

    private func energy(fused: Double, lidar: SensorReading, camera: SensorReading) -> Double {
        var e = 0.0;  var n = 0.0
        if lidar.visibility  >= 0 { let d = fused-lidar.visibility;  e += lidar.score  * d*d; n += lidar.score  }
        if camera.visibility >= 0 { let d = fused-camera.visibility; e += camera.score * d*d; n += camera.score }
        return n > 0 ? e / n : 0
    }

    private func energyForTheta(_ theta: (Double, Double),
                                lidar: SensorReading,
                                camera: SensorReading) -> Double {
        let (wL, wC) = softmax(theta)
        let fused = fusedEstimate(wL: wL, wC: wC, lidar: lidar, camera: camera)
        return energy(fused: fused, lidar: lidar, camera: camera)
    }

    private func quantizedKey(_ theta: (Double, Double), step: Double) -> String {
        let safeStep = max(step, 1e-5)
        let q0 = Int((theta.0 / safeStep).rounded())
        let q1 = Int((theta.1 / safeStep).rounded())
        return "\(q0)|\(q1)"
    }

    private func softmax(_ t: (Double, Double)) -> (Double, Double) {
        let e0 = exp(t.0);  let e1 = exp(t.1);  let s = e0 + e1
        return (e0 / s, e1 / s)
    }

    private func sampleGaussian() -> Double {
        let u1 = Double.random(in: 1e-10...1.0)
        let u2 = Double.random(in: 0.0..<1.0)
        return sqrt(-2.0 * log(u1)) * cos(2.0 * .pi * u2)
    }
}
///?Why These 3 Algorithms Were Chosen
/* The selection represents three fundamentally different optimization paradigms that complement each other's weaknesses:
Adaptive Simulated Annealing (ASA) was chosen for its global search capability and robustness to noisy sensor data. Fog detection inherently involves noisy measurements, and ASA's stochastic acceptance of worse solutions helps escape local optima that could trap other algorithms. The adaptive temperature and step size make it particularly suited for dynamic environments where sensor reliability changes.

Particle Swarm Optimization (PSO) provides population-based exploration with multiple particles simultaneously exploring different regions of the parameter space. This is crucial when sensor readings disagree significantly - PSO can maintain multiple hypotheses about the optimal sensor weighting until one proves superior. The social intelligence aspect helps it converge faster than pure random search.
Gradient Descent + Momentum (GDM) serves as the fast convergence specialist. When sensors are providing consistent, reliable data, GDM can quickly fine-tune weights to the optimal values. The momentum component helps it escape shallow local minima while maintaining computational efficiency.

The ensemble approach with inverse-energy weighting creates a "survival of the fittest" dynamic - whichever algorithm is performing best at any moment dominates the output, while still allowing others to contribute and potentially take over if conditions change. */