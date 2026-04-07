//
//  EarlyWarningSystem.swift
//  OTAIML
//
//  Proximity warning state machine:
//  1) If vehicles are critically close in moderate/heavier fog, both stop.
//  2) After a hold duration, one vehicle is released to move.
//  3) If still in conflict after a release window, phases cycle.
//

import Foundation
import SwiftUI
import Combine
import UIKit

enum VehicleDirective {
    case stopBoth
    case cautionBoth
    case localStop
    case localGo

    var title: String {
        switch self {
        case .stopBoth: return "STOP BOTH VEHICLES"
        case .cautionBoth: return "BE CAUTIOUS (BOTH)"
        case .localStop: return "YOU STOP"
        case .localGo: return "YOU MAY PROCEED"
        }
    }

    var detail: String {
        switch self {
        case .stopBoth: return "Hold position until the release timer ends."
        case .cautionBoth: return "Light fog nearby. Slow down and maintain safe distance."
        case .localStop: return "Yield. Peer has temporary right-of-way."
        case .localGo: return "Move slowly and maintain safe clearance."
        }
    }

    var symbol: String {
        switch self {
        case .stopBoth, .localStop: return "hand.raised.fill"
        case .cautionBoth: return "exclamationmark.triangle.fill"
        case .localGo: return "arrow.forward.circle.fill"
        }
    }

    var color: Color {
        switch self {
        case .stopBoth: return .red
        case .cautionBoth: return .yellow
        case .localStop: return .orange
        case .localGo: return .green
        }
    }

    var rank: Int {
        switch self {
        case .stopBoth: return 0
        case .cautionBoth: return 1
        case .localStop: return 2
        case .localGo: return 3
        }
    }
}

struct ProximityWarning: Identifiable, Equatable {
    let id: String                // peer id
    let peerName: String
    let distanceMetres: Double
    let fogLevel: FogLevel
    let directive: VehicleDirective
    let phaseEndsAt: Date?

    func countdownSeconds(referenceDate: Date = .now) -> Int? {
        guard let phaseEndsAt else { return nil }
        return max(0, Int(ceil(phaseEndsAt.timeIntervalSince(referenceDate))))
    }
}

@MainActor
final class EarlyWarningSystem: ObservableObject {

    struct Config {
        var criticalDistanceMetres: Double = 2.0
        var lightFogDistanceMetres: Double = 1.4
        var clearDistanceMetres: Double = 3.5
        var mutualStopSeconds: TimeInterval = 4.0
        var releaseWindowSeconds: TimeInterval = 8.0
    }

    @Published private(set) var warningsByPeer: [String: ProximityWarning] = [:]
    @Published private(set) var primaryWarning: ProximityWarning?

    private struct PairState {
        enum Phase {
            case mutualStop
            case release
        }

        var phase: Phase
        var phaseStart: Date
        var localHasRightOfWay: Bool
        var lastFogSeverity: Int
    }

    private let config: Config
    private let myName: String
    private var pairStates: [String: PairState] = [:]

    init(config: Config = Config(), myName: String? = nil) {
        self.config = config
        self.myName = myName ?? UIDevice.current.name
    }

    func update(mySpeedMps: Double,
                myHeadingDeg: Double,
                myVisibilityMetres: Double,
                myFogLevel: FogLevel,
                myLatitude: Double,
                myLongitude: Double,
                peers: [PeerData],
                now: Date = .now) {

        var activeWarnings: [String: ProximityWarning] = [:]
        var activePeerIDs = Set<String>()

        for peer in peers {
            guard let (distance, _) = peer.bestDistance(myLat: myLatitude, myLon: myLongitude) else {
                pairStates.removeValue(forKey: peer.id)
                continue
            }

            let peerFog = FogLevel.from(visibility: peer.visibility)
            let strongestFog = maxSeverity(myFogLevel, peerFog)

            guard strongestFog != .clear, strongestFog != .unavailable else {
                pairStates.removeValue(forKey: peer.id)
                continue
            }

            // Light fog rule: when devices are close, show bilateral caution.
            // No stop/go cycle is used in light fog.
            if strongestFog == .light {
                pairStates.removeValue(forKey: peer.id)
                if distance <= config.lightFogDistanceMetres {
                    activeWarnings[peer.id] = ProximityWarning(
                        id: peer.id,
                        peerName: peer.name,
                        distanceMetres: distance,
                        fogLevel: strongestFog,
                        directive: .cautionBoth,
                        phaseEndsAt: nil
                    )
                }
                continue
            }

            let alreadyActive = pairStates[peer.id] != nil
            if distance > config.criticalDistanceMetres && !alreadyActive {
                continue
            }

            if distance >= config.clearDistanceMetres {
                pairStates.removeValue(forKey: peer.id)
                continue
            }

            activePeerIDs.insert(peer.id)

            var state = pairStates[peer.id] ?? PairState(
                phase: .mutualStop,
                phaseStart: now,
                localHasRightOfWay: localHasPriority(mySpeedMps: mySpeedMps,
                                                     myHeadingDeg: myHeadingDeg,
                                                     myVisibilityMetres: myVisibilityMetres,
                                                     peer: peer),
                lastFogSeverity: severity(strongestFog)
            )

            // Safety-first rule: if conditions escalate into moderate/dense range
            // while near the critical distance, force an immediate stop-both phase.
            let moderateSeverity = severity(.moderate)
            let strongestSeverity = severity(strongestFog)
            let escalatedToModerateOrHeavier = state.lastFogSeverity < moderateSeverity
                && strongestSeverity >= moderateSeverity

            if escalatedToModerateOrHeavier, distance <= config.criticalDistanceMetres {
                state.phase = .mutualStop
                state.phaseStart = now
            }
            state.lastFogSeverity = strongestSeverity

            let elapsed = now.timeIntervalSince(state.phaseStart)
            switch state.phase {
            case .mutualStop:
                if elapsed >= config.mutualStopSeconds {
                    state.phase = .release
                    state.phaseStart = now
                }
            case .release:
                if elapsed >= config.releaseWindowSeconds {
                    state.localHasRightOfWay.toggle()
                    state.phase = .mutualStop
                    state.phaseStart = now
                }
            }

            pairStates[peer.id] = state

            let warning = warningFor(peer: peer,
                                     distance: distance,
                                     fogLevel: strongestFog,
                                     state: state)
            activeWarnings[peer.id] = warning
        }

        // Remove stale runtime states when peers disappear or conditions clear.
        pairStates = pairStates.filter { activePeerIDs.contains($0.key) }

        warningsByPeer = activeWarnings
        primaryWarning = activeWarnings.values.sorted(by: comparePriority).first
    }

    private func warningFor(peer: PeerData,
                            distance: Double,
                            fogLevel: FogLevel,
                            state: PairState) -> ProximityWarning {
        switch state.phase {
        case .mutualStop:
            return ProximityWarning(
                id: peer.id,
                peerName: peer.name,
                distanceMetres: distance,
                fogLevel: fogLevel,
                directive: .stopBoth,
                phaseEndsAt: state.phaseStart.addingTimeInterval(config.mutualStopSeconds)
            )
        case .release:
            return ProximityWarning(
                id: peer.id,
                peerName: peer.name,
                distanceMetres: distance,
                fogLevel: fogLevel,
                directive: state.localHasRightOfWay ? .localGo : .localStop,
                phaseEndsAt: state.phaseStart.addingTimeInterval(config.releaseWindowSeconds)
            )
        }
    }

    private func comparePriority(_ lhs: ProximityWarning, _ rhs: ProximityWarning) -> Bool {
        if lhs.directive.rank != rhs.directive.rank {
            return lhs.directive.rank < rhs.directive.rank
        }
        if abs(lhs.distanceMetres - rhs.distanceMetres) > 0.01 {
            return lhs.distanceMetres < rhs.distanceMetres
        }
        return lhs.peerName < rhs.peerName
    }

    private func localHasPriority(mySpeedMps: Double,
                                  myHeadingDeg: Double,
                                  myVisibilityMetres: Double,
                                  peer: PeerData) -> Bool {
        let peerVisibility = max(0.0, Double(peer.visibility))
        let ownVisibility = max(0.0, myVisibilityMetres)
        if abs(ownVisibility - peerVisibility) > 1.0 {
            return ownVisibility > peerVisibility
        }

        let peerSpeed = max(0.0, Double(peer.velocity))
        let ownSpeed = max(0.0, mySpeedMps)
        if abs(ownSpeed - peerSpeed) > 0.5 {
            return ownSpeed < peerSpeed
        }

        let peerHeading = normalizedHeading(Double(peer.heading))
        let ownHeading = normalizedHeading(myHeadingDeg)
        if abs(ownHeading - peerHeading) > 1.0 {
            return ownHeading < peerHeading
        }

        let peerName = peer.name.trimmingCharacters(in: .whitespacesAndNewlines)
        let ownName = myName.trimmingCharacters(in: .whitespacesAndNewlines)
        if ownName.caseInsensitiveCompare(peerName) == .orderedSame {
            return true
        }
        return ownName.localizedCaseInsensitiveCompare(peerName) == .orderedAscending
    }

    private func normalizedHeading(_ deg: Double) -> Double {
        let wrapped = deg.truncatingRemainder(dividingBy: 360)
        return wrapped >= 0 ? wrapped : wrapped + 360
    }

    private func maxSeverity(_ a: FogLevel, _ b: FogLevel) -> FogLevel {
        severity(a) >= severity(b) ? a : b
    }

    private func severity(_ level: FogLevel) -> Int {
        switch level {
        case .unavailable: return 0
        case .clear: return 1
        case .light: return 2
        case .moderate: return 3
        case .dense: return 4
        case .veryDense: return 5
        }
    }
}

struct EarlyWarningBanner: View {
    let warning: ProximityWarning

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: warning.directive.symbol)
                    .foregroundStyle(warning.directive.color)
                Text(warning.directive.title)
                    .font(.subheadline.bold())
                    .foregroundStyle(warning.directive.color)
                Spacer()
                Text(formatDistance(warning.distanceMetres))
                    .font(.caption.bold())
                    .foregroundStyle(.secondary)
            }

            Text("Peer: \(warning.peerName)")
                .font(.caption)
                .foregroundStyle(.secondary)

            Text(warning.directive.detail)
                .font(.caption)
                .foregroundStyle(.secondary)

            if let countdown = warning.countdownSeconds() {
                Text("Next phase in \(countdown)s")
                    .font(.caption2.bold())
                    .foregroundStyle(warning.directive.color)
            }
        }
        .padding(12)
        .background(warning.directive.color.opacity(0.12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(warning.directive.color.opacity(0.35), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}

struct PeerWarningBadge: View {
    let warning: ProximityWarning

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: warning.directive.symbol)
            Text(warning.directive.title)
                .lineLimit(1)
            Spacer(minLength: 8)
            if let countdown = warning.countdownSeconds() {
                Text("\(countdown)s")
                    .monospacedDigit()
            }
        }
        .font(.system(size: 10, weight: .bold))
        .foregroundStyle(warning.directive.color)
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
        .background(warning.directive.color.opacity(0.12))
        .clipShape(Capsule())
    }
}
