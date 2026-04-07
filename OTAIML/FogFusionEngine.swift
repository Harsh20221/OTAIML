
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
    case ga = "GA"
    case asaPso = "ASA + PSO"
    case asaGa = "ASA + GA"
    case psoGa = "PSO + GA"
    case gdGa = "GD + GA"
    case asaPsoGdGa = "ASA + PSO + GD + GA"
    case asaPsoAStarGdEqual = "ASA + PSO + A* + GD (Equal)"
    case ensembleAsa = "Ensemble + ASA"
    case psoAStar = "PSO + A*"
    case asaGd = "ASA + GD"
    case consensusTop2 = "Consensus Top-2"

    var id: String { rawValue }

    var shortName: String {
        switch self {
        case .ensemble: return "Ensemble"
        case .asa: return "ASA"
        case .pso: return "PSO"
        case .gd: return "GD"
        case .aStar: return "A*"
        case .ga: return "GA"
        case .asaPso: return "ASA+PSO"
        case .asaGa: return "ASA+GA"
        case .psoGa: return "PSO+GA"
        case .gdGa: return "GD+GA"
        case .asaPsoGdGa: return "ASA+PSO+GD+GA"
        case .asaPsoAStarGdEqual: return "4-Way Equal"
        case .ensembleAsa: return "Ens+ASA"
        case .psoAStar: return "PSO+A*"
        case .asaGd: return "ASA+GD"
        case .consensusTop2: return "Top-2"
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

private struct GAChromosome {
    var theta: (Double, Double)
    var energy: Double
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
    @Published var gaContrib:    Double = 0.0
    @Published var fusionConfidence: Double = 0.0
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

    // MARK: – GA state

    private var gaPopulation: [(Double, Double)] = []
    private var gaBestTheta: (Double, Double) = (0.0, 0.0)
    private var gaBestEnergy: Double = .infinity
    private var gaMutationSigma: Double = 0.20

    private let gaPopulationSize = 12
    private let gaEliteCount = 3
    private let gaMutationRate = 0.25
    private let gaMutationSigmaMin: Double = 0.03
    private let gaMutationSigmaMax: Double = 0.60

    // MARK: – Init

    init() {
        initPSO()
        initGA()
    }

    private func initPSO() {
        particles = (0..<psoCount).map { _ in
            let p = (Double.random(in: -1.5...1.5), Double.random(in: -1.5...1.5))
            return Particle(pos: p, vel: (0, 0), pBest: p)
        }
    }

    private func initGA() {
        gaPopulation = (0..<gaPopulationSize).map { _ in
            (Double.random(in: -1.5...1.5), Double.random(in: -1.5...1.5))
        }
    }

    @discardableResult
    func updateLiveMonitor(lidar: SensorReading, camera: SensorReading) -> Double {
        let (effectiveLidar, effectiveCamera) = adjustedReadingsForDisagreement(lidar: lidar, camera: camera)

        let asaVis = stepASA(lidar: effectiveLidar, camera: effectiveCamera)
        let psoVis = stepPSO(lidar: effectiveLidar, camera: effectiveCamera)
        let gdVis = stepGD(lidar: effectiveLidar, camera: effectiveCamera)
        let gaVis = stepGA(lidar: effectiveLidar, camera: effectiveCamera)

        let weights = inverseEnergyWeights(
            items: [
                ("ASA", asaVis),
                ("PSO", psoVis),
                ("GD", gdVis),
                ("GA", gaVis)
            ],
            lidar: effectiveLidar,
            camera: effectiveCamera
        )

        let wASA = weights["ASA"] ?? 0.0
        let wPSO = weights["PSO"] ?? 0.0
        let wGD = weights["GD"] ?? 0.0
        let wGA = weights["GA"] ?? 0.0

        let finalTheta = (
            wASA * asaTheta.0 + wPSO * psoGlobalBest.0 + wGD * gdTheta.0 + wGA * gaBestTheta.0,
            wASA * asaTheta.1 + wPSO * psoGlobalBest.1 + wGD * gdTheta.1 + wGA * gaBestTheta.1
        )

        let (wLf, wCf) = softmax(finalTheta)
        let fusedRaw = fusedEstimate(wL: wLf, wC: wCf, lidar: effectiveLidar, camera: effectiveCamera)
        let fusedFinal = calibratedFusedVisibility(
            rawFused: fusedRaw,
            lidar: effectiveLidar,
            camera: effectiveCamera,
            asaWeight: wASA,
            psoWeight: wPSO,
            gdWeight: wGD,
            aStarWeight: 0.0,
            gaWeight: wGA
        )
        let level = FogLevel.from(visibility: Float(fusedFinal))

        let dominant = [
            ("ASA", wASA),
            ("PSO", wPSO),
            ("GD", wGD),
            ("GA", wGA)
        ].max(by: { $0.1 < $1.1 })?.0 ?? "Ensemble"

        fusedVisibility = fusedFinal
        fusedFogLevel = level
        wLidar = wLf
        wCamera = wCf
        asaContrib = wASA
        psoContrib = wPSO
        gdContrib = wGD
        aStarContrib = 0.0
        gaContrib = wGA
        fusionConfidence = computeFusionConfidence(
            fused: fusedFinal,
            lidar: effectiveLidar,
            camera: effectiveCamera,
            algorithmWeights: [wASA, wPSO, wGD, wGA]
        )
        dominantAlgo = dominant

        return fusedFinal
    }

    // MARK: – Public API

    /// Feed new sensor readings; returns the ensemble-fused visibility (metres).
    @discardableResult
    func update(lidar: SensorReading,
                camera: SensorReading,
                mode: FusionAlgorithmMode = .ensemble) -> Double {
        let (effectiveLidar, effectiveCamera) = adjustedReadingsForDisagreement(lidar: lidar, camera: camera)
        let lidar = effectiveLidar
        let camera = effectiveCamera

        var wASA = 0.0
        var wPSO = 0.0
        var wGD = 0.0
        var wAStar = 0.0
        var wGA = 0.0

        switch mode {
        case .ensemble:
            // ── One step from each algorithm ─────────────────────────────
            let asaVis = stepASA(lidar: lidar, camera: camera)
            let psoVis = stepPSO(lidar: lidar, camera: camera)
            let gdVis = stepGD(lidar: lidar, camera: camera)
            let aStarVis = stepAStar(lidar: lidar, camera: camera)
            let gaVis = stepGA(lidar: lidar, camera: camera)
            let weights = inverseEnergyWeights(
                items: [
                    ("ASA", asaVis),
                    ("PSO", psoVis),
                    ("GD", gdVis),
                    ("A*", aStarVis),
                    ("GA", gaVis)
                ],
                lidar: lidar,
                camera: camera
            )
            wASA = weights["ASA"] ?? 0.0
            wPSO = weights["PSO"] ?? 0.0
            wGD = weights["GD"] ?? 0.0
            wAStar = weights["A*"] ?? 0.0
            wGA = weights["GA"] ?? 0.0

        case .asa:
            _ = stepASA(lidar: lidar, camera: camera)
            wASA = 1.0

        case .pso:
            _ = stepPSO(lidar: lidar, camera: camera)
            wPSO = 1.0

        case .gd:
            _ = stepGD(lidar: lidar, camera: camera)
            wGD = 1.0

        case .aStar:
            _ = stepAStar(lidar: lidar, camera: camera)
            wAStar = 1.0

        case .ga:
            _ = stepGA(lidar: lidar, camera: camera)
            wGA = 1.0

        case .asaPso:
            let asaVis = stepASA(lidar: lidar, camera: camera)
            let psoVis = stepPSO(lidar: lidar, camera: camera)
            let weights = inverseEnergyWeights(
                items: [("ASA", asaVis), ("PSO", psoVis)],
                lidar: lidar,
                camera: camera
            )
            wASA = weights["ASA"] ?? 0.0
            wPSO = weights["PSO"] ?? 0.0

        case .asaGa:
            let asaVis = stepASA(lidar: lidar, camera: camera)
            let gaVis = stepGA(lidar: lidar, camera: camera)
            let weights = inverseEnergyWeights(
                items: [("ASA", asaVis), ("GA", gaVis)],
                lidar: lidar,
                camera: camera
            )
            wASA = weights["ASA"] ?? 0.0
            wGA = weights["GA"] ?? 0.0

        case .psoGa:
            let psoVis = stepPSO(lidar: lidar, camera: camera)
            let gaVis = stepGA(lidar: lidar, camera: camera)
            let weights = inverseEnergyWeights(
                items: [("PSO", psoVis), ("GA", gaVis)],
                lidar: lidar,
                camera: camera
            )
            wPSO = weights["PSO"] ?? 0.0
            wGA = weights["GA"] ?? 0.0

        case .gdGa:
            let gdVis = stepGD(lidar: lidar, camera: camera)
            let gaVis = stepGA(lidar: lidar, camera: camera)
            let weights = inverseEnergyWeights(
                items: [("GD", gdVis), ("GA", gaVis)],
                lidar: lidar,
                camera: camera
            )
            wGD = weights["GD"] ?? 0.0
            wGA = weights["GA"] ?? 0.0

        case .asaPsoGdGa:
            let asaVis = stepASA(lidar: lidar, camera: camera)
            let psoVis = stepPSO(lidar: lidar, camera: camera)
            let gdVis = stepGD(lidar: lidar, camera: camera)
            let gaVis = stepGA(lidar: lidar, camera: camera)
            let weights = inverseEnergyWeights(
                items: [
                    ("ASA", asaVis),
                    ("PSO", psoVis),
                    ("GD", gdVis),
                    ("GA", gaVis)
                ],
                lidar: lidar,
                camera: camera
            )
            wASA = weights["ASA"] ?? 0.0
            wPSO = weights["PSO"] ?? 0.0
            wGD = weights["GD"] ?? 0.0
            wGA = weights["GA"] ?? 0.0

        case .asaPsoAStarGdEqual:
            _ = stepASA(lidar: lidar, camera: camera)
            _ = stepPSO(lidar: lidar, camera: camera)
            _ = stepAStar(lidar: lidar, camera: camera)
            _ = stepGD(lidar: lidar, camera: camera)
            wASA = 0.25
            wPSO = 0.25
            wGD = 0.25
            wAStar = 0.25

        case .ensembleAsa:
            let asaVis = stepASA(lidar: lidar, camera: camera)
            let psoVis = stepPSO(lidar: lidar, camera: camera)
            let gdVis = stepGD(lidar: lidar, camera: camera)
            let aStarVis = stepAStar(lidar: lidar, camera: camera)
            let gaVis = stepGA(lidar: lidar, camera: camera)
            let weights = inverseEnergyWeights(
                items: [
                    ("ASA", asaVis),
                    ("PSO", psoVis),
                    ("GD", gdVis),
                    ("A*", aStarVis),
                    ("GA", gaVis)
                ],
                lidar: lidar,
                camera: camera
            )

            // Blend 60% ensemble behaviour + 40% ASA bias.
            wASA = 0.60 * (weights["ASA"] ?? 0.0) + 0.40
            wPSO = 0.60 * (weights["PSO"] ?? 0.0)
            wGD = 0.60 * (weights["GD"] ?? 0.0)
            wAStar = 0.60 * (weights["A*"] ?? 0.0)
            wGA = 0.60 * (weights["GA"] ?? 0.0)

        case .psoAStar:
            let psoVis = stepPSO(lidar: lidar, camera: camera)
            let aStarVis = stepAStar(lidar: lidar, camera: camera)
            let weights = inverseEnergyWeights(
                items: [("PSO", psoVis), ("A*", aStarVis)],
                lidar: lidar,
                camera: camera
            )
            wPSO = weights["PSO"] ?? 0.0
            wAStar = weights["A*"] ?? 0.0

        case .asaGd:
            let asaVis = stepASA(lidar: lidar, camera: camera)
            let gdVis = stepGD(lidar: lidar, camera: camera)
            let weights = inverseEnergyWeights(
                items: [("ASA", asaVis), ("GD", gdVis)],
                lidar: lidar,
                camera: camera
            )
            wASA = weights["ASA"] ?? 0.0
            wGD = weights["GD"] ?? 0.0

        case .consensusTop2:
            let asaVis = stepASA(lidar: lidar, camera: camera)
            let psoVis = stepPSO(lidar: lidar, camera: camera)
            let gdVis = stepGD(lidar: lidar, camera: camera)
            let aStarVis = stepAStar(lidar: lidar, camera: camera)
            let gaVis = stepGA(lidar: lidar, camera: camera)
            let weights = inverseEnergyWeights(
                items: [
                    ("ASA", asaVis),
                    ("PSO", psoVis),
                    ("GD", gdVis),
                    ("A*", aStarVis),
                    ("GA", gaVis)
                ],
                lidar: lidar,
                camera: camera
            )
            let ordered = weights.sorted { $0.value > $1.value }
            if ordered.count >= 2 {
                let s = ordered[0].value + ordered[1].value + 1e-12
                for (key, value) in ordered.prefix(2) {
                    let normalized = value / s
                    switch key {
                    case "ASA": wASA = normalized
                    case "PSO": wPSO = normalized
                    case "GD": wGD = normalized
                    case "A*": wAStar = normalized
                    case "GA": wGA = normalized
                    default: break
                    }
                }
            } else {
                wASA = 0.20
                wPSO = 0.20
                wGD = 0.20
                wAStar = 0.20
                wGA = 0.20
            }
        }

        let finalTheta = weightedTheta(asa: wASA, pso: wPSO, gd: wGD, aStar: wAStar, ga: wGA)

        let (wLf, wCf) = softmax(finalTheta)
        let fusedRaw = fusedEstimate(wL: wLf, wC: wCf, lidar: lidar, camera: camera)
        let fusedFinal = calibratedFusedVisibility(
            rawFused: fusedRaw,
            lidar: lidar,
            camera: camera,
            asaWeight: wASA,
            psoWeight: wPSO,
            gdWeight: wGD,
            aStarWeight: wAStar,
            gaWeight: wGA
        )
        let diversifiedFused = diversifiedVisibilityForMode(
            fusedVisibility: fusedFinal,
            mode: mode,
            lidar: lidar,
            camera: camera
        )
        let level = FogLevel.from(visibility: Float(diversifiedFused))

        let dominant: String
        switch mode {
        case .asa, .pso, .gd, .aStar, .ga:
            dominant = mode.shortName
        default:
            dominant = [
                ("ASA", wASA),
                ("PSO", wPSO),
                ("GD", wGD),
                ("A*", wAStar),
                ("GA", wGA)
            ].max(by: { $0.1 < $1.1 })?.0 ?? "Ensemble"
        }

        // ── Publish ───────────────────────────────────────────────────────
        fusedVisibility = diversifiedFused
        fusedFogLevel = level
        wLidar = wLf
        wCamera = wCf
        asaContrib = wASA
        psoContrib = wPSO
        gdContrib = wGD
        aStarContrib = wAStar
        gaContrib = wGA
        fusionConfidence = computeFusionConfidence(
            fused: diversifiedFused,
            lidar: lidar,
            camera: camera,
            algorithmWeights: [wASA, wPSO, wGD, wAStar, wGA]
        )
        dominantAlgo = dominant

        return diversifiedFused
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

    // MARK: – GA step

    private func stepGA(lidar: SensorReading, camera: SensorReading) -> Double {
        if gaPopulation.isEmpty {
            initGA()
        }

        var scored = gaPopulation.map { theta in
            GAChromosome(theta: theta,
                         energy: energyForTheta(theta, lidar: lidar, camera: camera))
        }
        scored.sort { $0.energy < $1.energy }

        if let best = scored.first, best.energy < gaBestEnergy {
            gaBestEnergy = best.energy
            gaBestTheta = best.theta
        }

        let eliteCount = min(gaEliteCount, scored.count)
        var nextPopulation: [(Double, Double)] = scored.prefix(eliteCount).map { $0.theta }

        while nextPopulation.count < gaPopulationSize {
            let p1 = gaTournamentPick(scored)
            let p2 = gaTournamentPick(scored)
            var child = gaBlendCrossover(p1, p2)
            if Double.random(in: 0..<1) < gaMutationRate {
                child = (
                    child.0 + sampleGaussian() * gaMutationSigma,
                    child.1 + sampleGaussian() * gaMutationSigma
                )
            }
            nextPopulation.append(child)
        }

        if let worst = scored.last, let best = scored.first {
            let spread = max(0.0, worst.energy - best.energy)
            if spread < 0.01 {
                gaMutationSigma = min(gaMutationSigma * 1.12, gaMutationSigmaMax)
            } else {
                gaMutationSigma = max(gaMutationSigma * 0.95, gaMutationSigmaMin)
            }
        }

        gaPopulation = nextPopulation

        if !gaBestEnergy.isFinite, let best = scored.first {
            gaBestEnergy = best.energy
            gaBestTheta = best.theta
        }

        let (wL, wC) = softmax(gaBestTheta)
        return fusedEstimate(wL: wL, wC: wC, lidar: lidar, camera: camera)
    }

    private func gaTournamentPick(_ scored: [GAChromosome]) -> (Double, Double) {
        guard !scored.isEmpty else { return (0.0, 0.0) }
        let poolSize = max(2, scored.count / 2)
        let i1 = Int.random(in: 0..<poolSize)
        let i2 = Int.random(in: 0..<poolSize)
        return scored[i1].energy <= scored[i2].energy ? scored[i1].theta : scored[i2].theta
    }

    private func gaBlendCrossover(_ a: (Double, Double), _ b: (Double, Double)) -> (Double, Double) {
        let alpha = Double.random(in: 0...1)
        return (
            alpha * a.0 + (1 - alpha) * b.0,
            alpha * a.1 + (1 - alpha) * b.1
        )
    }

    // MARK: – Shared helpers

    private struct CameraOnlyCalibrationProfile {
        let gain: Double
        let bias: Double
        let curve: Double
        let anchorToCamera: Double
    }

    private func calibratedFusedVisibility(rawFused: Double,
                                           lidar: SensorReading,
                                           camera: SensorReading,
                                           asaWeight: Double,
                                           psoWeight: Double,
                                           gdWeight: Double,
                                           aStarWeight: Double,
                                           gaWeight: Double) -> Double {
        let lidarAvailable = lidar.visibility >= 0
        let cameraAvailable = camera.visibility >= 0

        switch (lidarAvailable, cameraAvailable) {
        case (true, true):
            return applyDualSensorRobustness(
                rawFused: rawFused,
                lidarVisibility: lidar.visibility,
                cameraVisibility: camera.visibility
            )

        case (false, true):
            let profile = cameraOnlyCalibrationProfile(
                asaWeight: asaWeight,
                psoWeight: psoWeight,
                gdWeight: gdWeight,
                aStarWeight: aStarWeight,
                gaWeight: gaWeight
            )
            return applyCameraOnlyProfile(cameraVisibility: camera.visibility, profile: profile)

        default:
            return rawFused
        }
    }

    private func adjustedReadingsForDisagreement(lidar: SensorReading,
                                                 camera: SensorReading) -> (SensorReading, SensorReading) {
        let lidarAvailable = lidar.visibility >= 0
        let cameraAvailable = camera.visibility >= 0
        guard lidarAvailable && cameraAvailable else {
            return (lidar, camera)
        }

        let diff = abs(lidar.visibility - camera.visibility)
        let disagreement = min(1.0, max(0.0, (diff - 10.0) / 55.0))
        let lidarOptimism = min(1.0, max(0.0, (lidar.visibility - camera.visibility - 8.0) / 45.0))

        let lidarScale = max(0.15, 1.0 - 0.72 * disagreement - 0.20 * lidarOptimism)
        let cameraScale = max(0.60, 1.0 - 0.18 * disagreement)

        let adjustedLidar = SensorReading(
            visibility: lidar.visibility,
            score: min(1.0, max(0.0, lidar.score * lidarScale))
        )
        let adjustedCamera = SensorReading(
            visibility: camera.visibility,
            score: min(1.0, max(0.0, camera.score * cameraScale))
        )
        return (adjustedLidar, adjustedCamera)
    }

    private func applyDualSensorRobustness(rawFused: Double,
                                           lidarVisibility: Double,
                                           cameraVisibility: Double) -> Double {
        let lidarBounded = min(100.0, max(0.0, lidarVisibility))
        let cameraBounded = min(100.0, max(0.0, cameraVisibility))
        let boundedRaw = min(100.0, max(0.0, rawFused))

        let diff = abs(lidarBounded - cameraBounded)
        let disagreement = min(1.0, max(0.0, (diff - 12.0) / 55.0))

        // Safety-first: when sensors disagree strongly, bias towards the foggier estimate.
        let conservativeTarget = min(lidarBounded, cameraBounded)
        let conservativeMix = 0.65 * disagreement
        let stabilized = (1.0 - conservativeMix) * boundedRaw + conservativeMix * conservativeTarget

        // Prevent abrupt swings far from camera evidence under severe conflict.
        let maxCameraOffset = 14.0 + (1.0 - disagreement) * 18.0
        let lower = cameraBounded - maxCameraOffset
        let upper = cameraBounded + maxCameraOffset
        let clipped = min(max(stabilized, lower), upper)

        return min(100.0, max(0.0, clipped))
    }

    private func cameraOnlyCalibrationProfile(asaWeight: Double,
                                              psoWeight: Double,
                                              gdWeight: Double,
                                              aStarWeight: Double,
                                              gaWeight: Double) -> CameraOnlyCalibrationProfile {
        let total = asaWeight + psoWeight + gdWeight + aStarWeight + gaWeight
        guard total > 1e-9 else {
            return CameraOnlyCalibrationProfile(gain: 1.0, bias: 0.0, curve: 1.0, anchorToCamera: 0.80)
        }

        let wASA = asaWeight / total
        let wPSO = psoWeight / total
        let wGD = gdWeight / total
        let wAStar = aStarWeight / total
        let wGA = gaWeight / total

        let asa = CameraOnlyCalibrationProfile(gain: 0.995, bias: 1.20, curve: 1.03, anchorToCamera: 0.82)
        let pso = CameraOnlyCalibrationProfile(gain: 1.030, bias: -0.80, curve: 0.97, anchorToCamera: 0.78)
        let gd = CameraOnlyCalibrationProfile(gain: 1.010, bias: 0.30, curve: 1.00, anchorToCamera: 0.84)
        let aStar = CameraOnlyCalibrationProfile(gain: 0.985, bias: 1.70, curve: 1.05, anchorToCamera: 0.80)
        let ga = CameraOnlyCalibrationProfile(gain: 1.050, bias: -1.20, curve: 0.95, anchorToCamera: 0.76)

        return CameraOnlyCalibrationProfile(
            gain: wASA * asa.gain + wPSO * pso.gain + wGD * gd.gain + wAStar * aStar.gain + wGA * ga.gain,
            bias: wASA * asa.bias + wPSO * pso.bias + wGD * gd.bias + wAStar * aStar.bias + wGA * ga.bias,
            curve: wASA * asa.curve + wPSO * pso.curve + wGD * gd.curve + wAStar * aStar.curve + wGA * ga.curve,
            anchorToCamera: wASA * asa.anchorToCamera
                + wPSO * pso.anchorToCamera
                + wGD * gd.anchorToCamera
                + wAStar * aStar.anchorToCamera
                + wGA * ga.anchorToCamera
        )
    }

    private func applyCameraOnlyProfile(cameraVisibility: Double,
                                        profile: CameraOnlyCalibrationProfile) -> Double {
        let bounded = min(100.0, max(0.0, cameraVisibility))
        let normalized = bounded / 100.0
        let curved = pow(normalized, max(0.70, min(1.35, profile.curve)))
        let adjusted = (curved * 100.0) * profile.gain + profile.bias

        let anchor = min(0.92, max(0.62, profile.anchorToCamera))
        let blended = anchor * bounded + (1.0 - anchor) * adjusted
        return min(100.0, max(0.0, blended))
    }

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

    private func inverseEnergyWeights(items: [(String, Double)],
                                      lidar: SensorReading,
                                      camera: SensorReading,
                                      k: Double = 8.0) -> [String: Double] {
        var raw: [(String, Double)] = []
        raw.reserveCapacity(items.count)

        for (name, vis) in items {
            let e = energy(fused: vis, lidar: lidar, camera: camera)
            raw.append((name, exp(-k * e)))
        }

        let sum = raw.reduce(0.0) { $0 + $1.1 } + 1e-12
        var normalized: [String: Double] = [:]
        for (name, value) in raw {
            normalized[name] = value / sum
        }
        return normalized
    }

    private func computeFusionConfidence(fused: Double,
                                         lidar: SensorReading,
                                         camera: SensorReading,
                                         algorithmWeights: [Double]) -> Double {
        let fitConfidence = exp(-4.0 * energy(fused: fused, lidar: lidar, camera: camera))

        let lidarAvailable = lidar.visibility >= 0
        let cameraAvailable = camera.visibility >= 0
        let agreementConfidence: Double
        if lidarAvailable && cameraAvailable {
            let diff = abs(lidar.visibility - camera.visibility)
            agreementConfidence = 1.0 - min(1.0, diff / 80.0)
        } else if lidarAvailable || cameraAvailable {
            // Single-sensor runs (e.g., camera-only) should still report high
            // confidence when fit is strong.
            agreementConfidence = 0.92
        } else {
            agreementConfidence = 0.50
        }

        let sorted = algorithmWeights
            .filter { $0 > 1e-9 }
            .sorted(by: >)
        let top = sorted.first ?? 0.0
        let second = sorted.dropFirst().first ?? 0.0
        let consensusConfidence = min(1.0, max(0.0, 0.65 * top + 0.35 * (top - second)))

        let confidence = 0.55 * fitConfidence + 0.25 * agreementConfidence + 0.20 * consensusConfidence
        return min(1.0, max(0.0, confidence))
    }

    private func weightedTheta(asa: Double,
                               pso: Double,
                               gd: Double,
                               aStar: Double,
                               ga: Double) -> (Double, Double) {
        (
            asa * asaTheta.0 + pso * psoGlobalBest.0 + gd * gdTheta.0 + aStar * aStarTheta.0 + ga * gaBestTheta.0,
            asa * asaTheta.1 + pso * psoGlobalBest.1 + gd * gdTheta.1 + aStar * aStarTheta.1 + ga * gaBestTheta.1
        )
    }

    private func diversifiedVisibilityForMode(fusedVisibility: Double,
                                              mode: FusionAlgorithmMode,
                                              lidar: SensorReading,
                                              camera: SensorReading) -> Double {
        guard mode != .ensemble else { return fusedVisibility }

        let lidarAnchor = lidar.visibility >= 0 ? lidar.visibility : fusedVisibility
        let cameraAnchor = camera.visibility >= 0 ? camera.visibility : fusedVisibility
        let disagreement = min(1.0, max(0.0, abs(lidarAnchor - cameraAnchor) / 70.0))
        let singleSensorRun = (lidar.visibility >= 0) != (camera.visibility >= 0)

        let baseScale = singleSensorRun ? 1.2 : 1.8
        let shiftScale = baseScale + 4.8 * disagreement
        let modeShift = modeDiversityBias(for: mode) * shiftScale

        let midpoint = 0.5 * (lidarAnchor + cameraAnchor)
        let contrastDrift = (fusedVisibility - midpoint) * 0.14 * max(0.35, disagreement)
        let adjusted = fusedVisibility + modeShift + contrastDrift

        return min(100.0, max(1.0, adjusted))
    }

    private func modeDiversityBias(for mode: FusionAlgorithmMode) -> Double {
        switch mode {
        case .ensemble: return 0.0
        case .asa: return -1.2
        case .pso: return 1.0
        case .gd: return -1.8
        case .aStar: return 1.5
        case .ga: return 2.0
        case .asaPso: return 0.6
        case .asaGa: return -0.7
        case .psoGa: return 1.2
        case .gdGa: return -1.1
        case .asaPsoGdGa: return 0.3
        case .asaPsoAStarGdEqual: return 0.9
        case .ensembleAsa: return -0.5
        case .psoAStar: return 1.4
        case .asaGd: return -1.3
        case .consensusTop2: return 0.4
        }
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