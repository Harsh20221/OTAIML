//
//  ContentView.swift
//  OTAIML
//
//  Created by Harsh Kumar on 04/03/26.
//

import SwiftUI
import CoreLocation
import CoreBluetooth
import Combine

// MARK: - Root View

struct ContentView: View {

    @StateObject private var locationManager = LocationManager()
    @StateObject private var bleManager      = BLEManager()
    @Environment(\.scenePhase) private var scenePhase

    /// Simulation mode lets you test BLE sharing without needing a GPS fix
    @State private var simMode    = false
    @State private var simSpeed   = 40.0    // km/h
    @State private var simHeading = 90.0    // degrees

    private var displaySpeedKmh: Double  { simMode ? simSpeed   : locationManager.speedKmh }
    private var displayHeading:  Double  { simMode ? simHeading : locationManager.heading  }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 20) {

                    // ── BLE status row ──────────────────────────────────
                    BLEStatusRow(bleManager: bleManager)

                    // ── My speed + heading ─────────────────────────────
                    MyStatusCard(
                        speedKmh:        displaySpeedKmh,
                        heading:         displayHeading,
                        isSpeedValid:    simMode || locationManager.isSpeedValid,
                        simMode:         $simMode,
                        simSpeed:        $simSpeed,
                        simHeading:      $simHeading,
                        locationManager: locationManager
                    )

                    // ── Nearby devices ─────────────────────────────────
                    NearbyDevicesSection(peers: bleManager.peers)
                }
                .padding()
            }
            .navigationTitle("🌫️ Fog Detection")
            .navigationBarTitleDisplayMode(.large)
        }
        .onAppear { locationManager.requestPermission() }
        // Restart location + heading every time app comes to foreground
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .active { locationManager.startUpdating() }
        }
        // Push to BLE immediately on every sensor value change.
        // BLEManager also has its own internal 5 Hz timer that keeps
        // the stream alive independently of SwiftUI's render cycle.
        .onReceive(locationManager.$heading) { _ in if !simMode { pushToBLE() } }
        .onReceive(locationManager.$speed)   { _ in if !simMode { pushToBLE() } }
        .onChange(of: simMode)    { _, _ in pushToBLE() }
        .onChange(of: simSpeed)   { _, _ in if simMode { pushToBLE() } }
        .onChange(of: simHeading) { _, _ in if simMode { pushToBLE() } }
    }

    private func pushToBLE() {
        let v = simMode ? Float(simSpeed / 3.6) : Float(locationManager.speed)
        let h = simMode ? Float(simHeading)     : Float(locationManager.heading)
        bleManager.updateMyData(velocity: v, heading: h)
    }
}

// MARK: - BLE Status Row

struct BLEStatusRow: View {
    @ObservedObject var bleManager: BLEManager

    private var btLabel: (text: String, color: Color) {
        switch bleManager.centralState {
        case .poweredOn:    return ("BT On",   .green)
        case .poweredOff:   return ("BT Off",  .red)
        case .unauthorized: return ("BT Denied", .red)
        default:            return ("BT …",    .orange)
        }
    }

    var body: some View {
        HStack(spacing: 14) {
            StatusPill(dot: bleManager.isAdvertising, label: "Broadcasting", activeColor: .green)
            StatusPill(dot: bleManager.isScanning,    label: "Scanning",     activeColor: .blue)
            Spacer()
            HStack(spacing: 4) {
                Image(systemName: "antenna.radiowaves.left.and.right")
                    .font(.caption)
                Text(btLabel.text)
                    .font(.caption.bold())
            }
            .foregroundStyle(btLabel.color)
        }
        .padding(.vertical, 10)
        .padding(.horizontal, 14)
        .background(.regularMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}

struct StatusPill: View {
    let dot: Bool
    let label: String
    let activeColor: Color

    var body: some View {
        HStack(spacing: 5) {
            Circle()
                .fill(dot ? activeColor : Color.secondary.opacity(0.4))
                .frame(width: 7, height: 7)
            Text(label)
                .font(.caption.bold())
                .foregroundStyle(dot ? activeColor : .secondary)
        }
    }
}

// MARK: - My Status Card

struct MyStatusCard: View {
    let speedKmh:     Double
    let heading:      Double
    let isSpeedValid: Bool
    @Binding var simMode:    Bool
    @Binding var simSpeed:   Double
    @Binding var simHeading: Double
    @ObservedObject var locationManager: LocationManager

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {

            // Header
            HStack {
                Label("My Status", systemImage: "person.wave.2.fill")
                    .font(.headline)
                Spacer()
                Toggle("Simulate", isOn: $simMode)
                    .font(.caption)
                    .toggleStyle(.button)
                    .controlSize(.mini)
                    .tint(.purple)
            }

            // Metric tiles
            HStack(spacing: 12) {
                MetricTile(
                    icon:     "speedometer",
                    label:    "VELOCITY",
                    value:    isSpeedValid ? String(format: "%.1f", speedKmh) : "--",
                    unit:     isSpeedValid ? "km/h" : "Searching GPS…",
                    color:    isSpeedValid ? .blue : .secondary,
                    dimmed:   !isSpeedValid
                )
                MetricTile(
                    icon:     "location.north.fill",
                    label:    "HEADING",
                    value:    String(format: "%.0f°", heading),
                    unit:     compassLabel(heading),
                    color:    .orange,
                    rotation: heading
                )
            }

            // Simulation sliders
            if simMode {
                Divider()
                VStack(spacing: 12) {
                    SliderRow(
                        label: "Speed",
                        formatted: String(format: "%.0f km/h", simSpeed),
                        value: $simSpeed,
                        range: 0...200,
                        color: .blue
                    )
                    SliderRow(
                        label: "Heading",
                        formatted: String(format: "%.0f° (\(compassLabel(simHeading)))", simHeading),
                        value: $simHeading,
                        range: 0...359,
                        color: .orange
                    )
                }
            }

            // Location permission warning
            if !simMode && locationManager.authorizationStatus != .authorizedWhenInUse
                       && locationManager.authorizationStatus != .authorizedAlways {
                Button { locationManager.requestPermission() } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "location.slash.fill")
                        Text(locationManager.authorizationStatus == .denied
                             ? "Location access denied — enable in Settings"
                             : "Tap to allow location access")
                            .font(.caption)
                        Spacer()
                        Image(systemName: "chevron.right")
                            .font(.caption2)
                    }
                    .foregroundStyle(.orange)
                    .padding(10)
                    .background(Color.orange.opacity(0.12))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                }
                .buttonStyle(.plain)
            }
        }
        .padding()
        .background(.regularMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }
}

struct MetricTile: View {
    let icon:  String
    let label: String
    let value: String
    let unit:  String
    let color: Color
    var rotation: Double = 0
    var dimmed:   Bool   = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 5) {
                Image(systemName: icon)
                    .foregroundStyle(dimmed ? AnyShapeStyle(.secondary) : AnyShapeStyle(color))
                    .rotationEffect(.degrees(rotation))
                    .animation(.easeInOut(duration: 0.4), value: rotation)
                Text(label)
                    .font(.caption2.bold())
                    .foregroundStyle(.secondary)
            }
            Text(value)
                .font(.system(size: 36, weight: .bold, design: .rounded))
                .foregroundStyle(dimmed ? AnyShapeStyle(.secondary) : AnyShapeStyle(.primary))
            HStack(spacing: 4) {
                if dimmed {
                    ProgressView()
                        .scaleEffect(0.6)
                        .frame(width: 12, height: 12)
                }
                Text(unit)
                    .font(.footnote.bold())
                    .foregroundStyle(color)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.systemBackground))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}

struct SliderRow: View {
    let label:     String
    let formatted: String
    @Binding var value: Double
    let range:     ClosedRange<Double>
    let color:     Color

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(label).font(.caption.bold()).foregroundStyle(.secondary)
                Spacer()
                Text(formatted).font(.caption.bold()).foregroundStyle(color)
            }
            Slider(value: $value, in: range, step: 1).tint(color)
        }
    }
}

// MARK: - Nearby Devices Section

struct NearbyDevicesSection: View {
    let peers: [PeerData]

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Nearby Devices", systemImage: "antenna.radiowaves.left.and.right")
                    .font(.headline)
                Spacer()
                if !peers.isEmpty {
                    Text("\(peers.count)")
                        .font(.caption.bold())
                        .padding(.horizontal, 9).padding(.vertical, 3)
                        .background(Color.blue)
                        .foregroundStyle(.white)
                        .clipShape(Capsule())
                }
            }

            if peers.isEmpty {
                EmptyPeersView()
            } else {
                ForEach(peers) { peer in
                    PeerRow(peer: peer)
                }
            }
        }
    }
}

struct EmptyPeersView: View {
    var body: some View {
        VStack(spacing: 12) {
            Image(systemName: "wifi.exclamationmark")
                .font(.system(size: 40))
                .foregroundStyle(.secondary)
            Text("No nearby devices")
                .font(.subheadline.bold())
                .foregroundStyle(.secondary)
            Text("Other devices running this app will appear here")
                .font(.caption)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 36)
        .background(.regularMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }
}

struct PeerRow: View {
    let peer: PeerData

    var body: some View {
        HStack(spacing: 14) {
            // Device avatar
            ZStack {
                Circle()
                    .fill(Color.blue.opacity(0.15))
                    .frame(width: 46, height: 46)
                Image(systemName: "iphone")
                    .foregroundStyle(.blue)
                    .font(.title3)
            }

            // Data
            VStack(alignment: .leading, spacing: 5) {
                Text(peer.name)
                    .font(.subheadline.bold())
                    .lineLimit(1)
                HStack(spacing: 14) {
                    Label(String(format: "%.1f km/h", peer.velocityKmh),
                          systemImage: "speedometer")
                        .font(.caption)
                        .foregroundStyle(.blue)
                        .contentTransition(.numericText())
                        .animation(.easeInOut(duration: 0.2), value: peer.velocityKmh)
                    Label(String(format: "%.0f° %@", peer.heading,
                                 compassLabel(Double(peer.heading))),
                          systemImage: "location.north.fill")
                        .font(.caption)
                        .foregroundStyle(.orange)
                        .contentTransition(.numericText())
                        .animation(.easeInOut(duration: 0.2), value: peer.heading)
                }
            }

            Spacer()

            // Live indicator
            VStack(alignment: .trailing, spacing: 3) {
                Circle().fill(.green).frame(width: 8, height: 8)
                Text(peer.timeAgo)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(.regularMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}

// MARK: - Helpers

/// Maps a degree value to an 8-point compass abbreviation.
func compassLabel(_ degrees: Double) -> String {
    let dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    let norm  = (degrees.truncatingRemainder(dividingBy: 360) + 360)
                    .truncatingRemainder(dividingBy: 360)
    return dirs[Int((norm + 22.5) / 45) % 8]
}

// MARK: - Preview

#Preview {
    ContentView()
}
