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

enum AppMode: String, CaseIterable, Identifiable {
    case live = "Live Monitor"
    case testLab = "Test Lab"

    var id: String { rawValue }
}

struct ContentView: View {

    @StateObject private var locationManager = LocationManager()
    @StateObject private var bleManager      = BLEManager()
    @StateObject private var lidarManager    = LiDARManager()
    @StateObject private var warningSystem   = EarlyWarningSystem()
    @Environment(\.scenePhase) private var scenePhase
    private let warningTicker = Timer.publish(every: 1.0, on: .main, in: .common).autoconnect()

    @State private var simMode       = false
    @State private var simSpeed      = 40.0    // km/h
    @State private var simHeading    = 90.0    // degrees
    /// Simulated visibility in metres (1 = very dense fog … 100 = clear)
    @State private var simVisibility = 100.0
    @State private var showLightFogPopup = false
    @State private var previousFogLevel: FogLevel = .unavailable
    @State private var lastLightFogPopupAt: Date = .distantPast
    @State private var appMode: AppMode = .live

    private let lightFogPopupCooldown: TimeInterval = 12.0

    private var displaySpeedKmh: Double { simMode ? simSpeed   : locationManager.speedKmh }
    private var displayHeading:  Double { simMode ? simHeading : locationManager.heading  }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 20) {

                    Picker("Mode", selection: $appMode) {
                        ForEach(AppMode.allCases) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)

                    if appMode == .live {
                        BLEStatusRow(bleManager: bleManager)

                        if let warning = warningSystem.primaryWarning {
                            EarlyWarningBanner(warning: warning)
                        }

                        MyStatusCard(
                            speedKmh:        displaySpeedKmh,
                            heading:         displayHeading,
                            isSpeedValid:    simMode || locationManager.isSpeedValid,
                            fogLevel:        simMode ? FogLevel.from(visibility: Float(simVisibility))
                                                      : lidarManager.fogLevel,
                            visibilityRange: simMode ? simVisibility
                                                      : lidarManager.visibilityRange,
                            lidarAvailable:  lidarManager.isAvailable,
                            lidarVis:        lidarManager.lidarVisibility,
                            cameraVis:       lidarManager.cameraVisibility,
                            wLidar:          lidarManager.wLidar,
                            wCamera:         lidarManager.wCamera,
                            simMode:         $simMode,
                            simSpeed:        $simSpeed,
                            simHeading:      $simHeading,
                            simVisibility:   $simVisibility,
                            locationManager: locationManager,
                            selectedAlgorithm: lidarManager.dominantAlgo
                        )

                        SensorFeedCard(lidar: lidarManager)

                        NearbyDevicesSection(
                            peers:  bleManager.peers,
                            myLat:  locationManager.latitude,
                            myLon:  locationManager.longitude,
                            warningLookup: warningSystem.warningsByPeer
                        )
                    } else {
                        FogTestModeView()
                    }
                }
                .padding()
            }
            .navigationTitle(appMode == .live ? "🌫️ Fog Detection" : "🧪 Fog Test Lab")
            .navigationBarTitleDisplayMode(.large)
        }
        .alert("Be Cautious", isPresented: $showLightFogPopup) {
            Button("OK", role: .cancel) {}
        } message: {
            Text("Light fog detected. Reduce speed and maintain safe distance.")
        }
        .onAppear {
            locationManager.requestPermission()
            refreshWarnings()
            maybeShowLightFogPopup(for: activeFogLevel)
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .active {
                locationManager.startUpdating()
                lidarManager.startSession()
                refreshWarnings()
            }
        }
        // Immediate BLE push on any sensor change
        .onReceive(locationManager.$heading)         { _ in if !simMode { pushToBLE() } }
        .onReceive(locationManager.$speed)           { _ in if !simMode { pushToBLE() } }
        .onReceive(locationManager.$latitude)        { _ in if !simMode { pushToBLE() } }
        .onReceive(locationManager.$longitude)       { _ in if !simMode { pushToBLE() } }
        .onReceive(lidarManager.$visibilityRange)    { _ in pushToBLE() }
        .onReceive(lidarManager.$fogLevel)           { level in
            refreshWarnings()
            if appMode == .live && !simMode { maybeShowLightFogPopup(for: level) }
        }
        .onReceive(bleManager.$peers)                { _ in refreshWarnings() }
        .onReceive(warningTicker)                    { now in refreshWarnings(now: now) }
        .onChange(of: simMode)       { _, _ in
            pushToBLE()
            maybeShowLightFogPopup(for: activeFogLevel)
        }
        .onChange(of: simSpeed)      { _, _ in if simMode { pushToBLE() } }
        .onChange(of: simHeading)    { _, _ in if simMode { pushToBLE() } }
        .onChange(of: simVisibility) { _, _ in
            if simMode {
                pushToBLE()
                maybeShowLightFogPopup(for: activeFogLevel)
            }
        }
    }

    private var activeFogLevel: FogLevel {
        simMode ? FogLevel.from(visibility: Float(simVisibility)) : lidarManager.fogLevel
    }

    private func pushToBLE() {
        guard appMode == .live else { return }
        let v   = simMode ? Float(simSpeed / 3.6) : Float(locationManager.speed)
        let h   = simMode ? Float(simHeading)     : Float(locationManager.heading)
        // In sim mode use the manual fog slider; otherwise use fused sensor output
        let vis = simMode ? Float(simVisibility) : Float(lidarManager.visibilityRange)
        // Pass lat/lon as Double — no Float cast — preserves full GPS precision
        let lat = locationManager.latitude
        let lon = locationManager.longitude
        bleManager.updateMyData(velocity: v, heading: h,
                                visibility: vis, latitude: lat, longitude: lon)
        refreshWarnings()
    }

    private func refreshWarnings(now: Date = .now) {
        guard appMode == .live else {
            warningSystem.update(
                mySpeedMps: 0,
                myHeadingDeg: 0,
                myVisibilityMetres: 100,
                myFogLevel: .clear,
                myLatitude: locationManager.latitude,
                myLongitude: locationManager.longitude,
                peers: [],
                now: now
            )
            return
        }

        let mySpeed = simMode ? simSpeed / 3.6 : locationManager.speed
        let myHeading = simMode ? simHeading : locationManager.heading
        let myVisibility = simMode ? simVisibility : lidarManager.visibilityRange
        let myFog = simMode
            ? FogLevel.from(visibility: Float(simVisibility))
            : lidarManager.fogLevel

        warningSystem.update(
            mySpeedMps: mySpeed,
            myHeadingDeg: myHeading,
            myVisibilityMetres: myVisibility,
            myFogLevel: myFog,
            myLatitude: locationManager.latitude,
            myLongitude: locationManager.longitude,
            peers: bleManager.peers,
            now: now
        )
    }

    private func maybeShowLightFogPopup(for level: FogLevel, now: Date = .now) {
        guard appMode == .live else { return }
        defer { previousFogLevel = level }
        guard level == .light else { return }
        let enteredLightFog = previousFogLevel != .light
        let cooldownPassed = now.timeIntervalSince(lastLightFogPopupAt) >= lightFogPopupCooldown
        guard enteredLightFog && cooldownPassed else { return }
        showLightFogPopup = true
        lastLightFogPopupAt = now
    }
}

// MARK: - BLE Status Row

struct BLEStatusRow: View {
    @ObservedObject var bleManager: BLEManager

    private var btLabel: (text: String, color: Color) {
        switch bleManager.centralState {
        case .poweredOn:    return ("BT On",     .green)
        case .poweredOff:   return ("BT Off",    .red)
        case .unauthorized: return ("BT Denied", .red)
        default:            return ("BT …",      .orange)
        }
    }

    var body: some View {
        HStack(spacing: 14) {
            StatusPill(dot: bleManager.isAdvertising, label: "Broadcasting", activeColor: .green)
            StatusPill(dot: bleManager.isScanning,    label: "Scanning",     activeColor: .blue)
            Spacer()
            HStack(spacing: 4) {
                Image(systemName: "antenna.radiowaves.left.and.right").font(.caption)
                Text(btLabel.text).font(.caption.bold())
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
    let dot: Bool; let label: String; let activeColor: Color
    var body: some View {
        HStack(spacing: 5) {
            Circle()
                .fill(dot ? activeColor : Color.secondary.opacity(0.4))
                .frame(width: 7, height: 7)
            Text(label).font(.caption.bold())
                .foregroundStyle(dot ? activeColor : .secondary)
        }
    }
}

// MARK: - My Status Card

struct MyStatusCard: View {
    let speedKmh:        Double
    let heading:         Double
    let isSpeedValid:    Bool
    let fogLevel:        FogLevel
    let visibilityRange: Double
    let lidarAvailable:  Bool
    let lidarVis:        Double
    let cameraVis:       Double
    let wLidar:          Double
    let wCamera:         Double
    @Binding var simMode:       Bool
    @Binding var simSpeed:      Double
    @Binding var simHeading:    Double
    @Binding var simVisibility: Double
    @ObservedObject var locationManager: LocationManager
    let selectedAlgorithm: String

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {

            // Header
            HStack {
                Label("My Status", systemImage: "person.wave.2.fill").font(.headline)
                Spacer()
                Toggle("Simulate", isOn: $simMode)
                    .font(.caption).toggleStyle(.button).controlSize(.mini).tint(.purple)
            }

            // Speed + Heading tiles
            HStack(spacing: 12) {
                MetricTile(
                    icon:   "speedometer",
                    label:  "VELOCITY",
                    value:  isSpeedValid ? String(format: "%.1f", speedKmh) : "--",
                    unit:   isSpeedValid ? "km/h" : "Searching GPS…",
                    color:  isSpeedValid ? .blue : .secondary,
                    dimmed: !isSpeedValid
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

            // LiDAR Fog Gauge
            FogGaugeTile(fogLevel: fogLevel,
                         visibilityRange: visibilityRange,
                         isAvailable: lidarAvailable,
                         lidarVis: lidarVis,
                         cameraVis: cameraVis,
                         wLidar: wLidar,
                         wCamera: wCamera,
                         selectedAlgorithm: selectedAlgorithm)

            // Simulation sliders
            if simMode {
                Divider()
                VStack(spacing: 12) {
                    SliderRow(label: "Speed",
                              formatted: String(format: "%.0f km/h", simSpeed),
                              value: $simSpeed, range: 0...200, color: .blue)
                    SliderRow(label: "Heading",
                              formatted: String(format: "%.0f° (\(compassLabel(simHeading)))",
                                                simHeading),
                              value: $simHeading, range: 0...359, color: .orange)
                    // Fog preset picker
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Fog Level").font(.caption.bold()).foregroundStyle(.secondary)
                            Spacer()
                            let fl = FogLevel.from(visibility: Float(simVisibility))
                            Label(fl.label, systemImage: fl.sfSymbol)
                                .font(.caption.bold())
                                .foregroundStyle(fl.color)
                        }
                        // Quick preset buttons
                        HStack(spacing: 6) {
                            ForEach(FogPreset.allCases) { preset in
                                Button {
                                    withAnimation { simVisibility = preset.visibility }
                                } label: {
                                    Text(preset.label)
                                        .font(.caption2.bold())
                                        .padding(.horizontal, 8).padding(.vertical, 4)
                                        .background(preset.color.opacity(
                                            abs(simVisibility - preset.visibility) < 5 ? 0.25 : 0.08))
                                        .foregroundStyle(preset.color)
                                        .clipShape(Capsule())
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        Slider(value: $simVisibility, in: 1...100, step: 1)
                            .tint(FogLevel.from(visibility: Float(simVisibility)).color)
                    }
                }
            }

            // Location permission warning
            if !simMode
               && locationManager.authorizationStatus != .authorizedWhenInUse
               && locationManager.authorizationStatus != .authorizedAlways {
                Button { locationManager.requestPermission() } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "location.slash.fill")
                        Text(locationManager.authorizationStatus == .denied
                             ? "Location access denied — enable in Settings"
                             : "Tap to allow location access")
                            .font(.caption)
                        Spacer()
                        Image(systemName: "chevron.right").font(.caption2)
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

// MARK: - Fog Gauge Tile

struct FogGaugeTile: View {
    let fogLevel:        FogLevel
    let visibilityRange: Double
    let isAvailable:     Bool
    let lidarVis:        Double
    let cameraVis:       Double
    let wLidar:          Double
    let wCamera:         Double
    let selectedAlgorithm: String

    @State private var showBreakdown = false

    private var visLabel: String {
        guard visibilityRange >= 0 else { return "" }
        if fogLevel == .clear {
            return "≥ \(String(format: "%.0f", visibilityRange)) m visible"
        }
        return "~\(String(format: "%.0f", visibilityRange)) m est."
    }

    var body: some View {
        VStack(spacing: 0) {
            // ── Main row ──────────────────────────────────────────────────
            Button {
                withAnimation(.easeInOut(duration: 0.25)) { showBreakdown.toggle() }
            } label: {
                HStack(spacing: 12) {
                    Image(systemName: fogLevel.sfSymbol)
                        .font(.title2)
                        .foregroundStyle(fogLevel.color)
                        .frame(width: 36)
                    VStack(alignment: .leading, spacing: 3) {
                        Text("FOG LEVEL  (Fused)")
                            .font(.caption2.bold())
                            .foregroundStyle(.secondary)
                        Text(fogLevel.label)
                            .font(.subheadline.bold())
                            .foregroundStyle(fogLevel.color)
                            .contentTransition(.interpolate)
                            .animation(.easeInOut(duration: 0.4), value: fogLevel)
                    }
                    Spacer()
                    if !visLabel.isEmpty {
                        Text(visLabel)
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(fogLevel.color)
                    } else if !isAvailable && cameraVis < 0 {
                        Text("Sensors\nunavailable")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.trailing)
                    }
                    Image(systemName: showBreakdown ? "chevron.up" : "chevron.down")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
            .buttonStyle(.plain)

            // ── Sensor breakdown (expandable) ─────────────────────────────
            if showBreakdown {
                Divider().padding(.vertical, 8)
                VStack(spacing: 6) {
                    SensorWeightRow(
                        icon:       "sensor.tag.radiowaves.forward.fill",
                        label:      "LiDAR",
                        visibility: lidarVis,
                        weight:     wLidar,
                        color:      .indigo,
                        available:  isAvailable
                    )
                    SensorWeightRow(
                        icon:       "camera.fill",
                        label:      "Camera",
                        visibility: cameraVis,
                        weight:     wCamera,
                        color:      .cyan,
                        available:  true
                    )
                    HStack(spacing: 4) {
                        Image(systemName: "waveform.path.ecg")
                            .font(.caption2).foregroundStyle(.secondary)
                        Text(selectedAlgorithm == "Ensemble"
                             ? "Ensemble mode active"
                             : "\(selectedAlgorithm) mode active")
                            .font(.caption2).foregroundStyle(.secondary)
                    }
                    .padding(.top, 2)
                }
            }
        }
        .padding(12)
        .background(fogLevel == .unavailable
                    ? Color(.systemBackground)
                    : fogLevel.color.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(fogLevel.color.opacity(0.25), lineWidth: 1)
        )
    }
}

struct SensorWeightRow: View {
    let icon:       String
    let label:      String
    let visibility: Double
    let weight:     Double
    let color:      Color
    let available:  Bool

    private var visText: String {
        guard available && visibility >= 0 else { return "N/A" }
        return visibility >= 100 ? "≥100 m" : "\(String(format: "%.0f", visibility)) m"
    }

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: icon).font(.caption).foregroundStyle(color).frame(width: 16)
            Text(label).font(.caption.bold()).foregroundStyle(.secondary).frame(width: 50, alignment: .leading)
            // Weight bar
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3).fill(color.opacity(0.15))
                        .frame(height: 6)
                    RoundedRectangle(cornerRadius: 3).fill(color)
                        .frame(width: geo.size.width * weight, height: 6)
                        .animation(.easeInOut(duration: 0.4), value: weight)
                }
            }
            .frame(height: 6)
            Text(String(format: "%.0f%%", weight * 100))
                .font(.caption2.monospacedDigit()).foregroundStyle(color).frame(width: 34, alignment: .trailing)
            Text(visText)
                .font(.caption2.monospacedDigit()).foregroundStyle(.secondary).frame(width: 48, alignment: .trailing)
        }
    }
}

// MARK: - Metric Tile

struct MetricTile: View {
    let icon: String; let label: String
    let value: String; let unit: String; let color: Color
    var rotation: Double = 0
    var dimmed:   Bool   = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 5) {
                Image(systemName: icon)
                    .foregroundStyle(dimmed ? AnyShapeStyle(.secondary) : AnyShapeStyle(color))
                    .rotationEffect(.degrees(rotation))
                    .animation(.easeInOut(duration: 0.4), value: rotation)
                Text(label).font(.caption2.bold()).foregroundStyle(.secondary)
            }
            Text(value)
                .font(.system(size: 36, weight: .bold, design: .rounded))
                .foregroundStyle(dimmed ? AnyShapeStyle(.secondary) : AnyShapeStyle(.primary))
            HStack(spacing: 4) {
                if dimmed { ProgressView().scaleEffect(0.6).frame(width: 12, height: 12) }
                Text(unit).font(.footnote.bold()).foregroundStyle(color)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.systemBackground))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}

struct SliderRow: View {
    let label: String; let formatted: String
    @Binding var value: Double
    let range: ClosedRange<Double>; let color: Color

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
    let myLat: Double
    let myLon: Double
    let warningLookup: [String: ProximityWarning]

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
                    PeerRow(peer: peer,
                            myLat: myLat,
                            myLon: myLon,
                            warning: warningLookup[peer.id])
                }
            }
        }
    }
}

struct EmptyPeersView: View {
    var body: some View {
        VStack(spacing: 12) {
            Image(systemName: "wifi.exclamationmark").font(.system(size: 40)).foregroundStyle(.secondary)
            Text("No nearby devices").font(.subheadline.bold()).foregroundStyle(.secondary)
            Text("Other devices running this app will appear here")
                .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 36)
        .background(.regularMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }
}

struct PeerRow: View {
    let peer:  PeerData
    let myLat: Double
    let myLon: Double
    let warning: ProximityWarning?

    // Closing-speed tracking
    @State private var prevDist: Double? = nil
    @State private var prevTime: Date   = .now
    @State private var closingSpeed: Double? = nil   // m/s; <0 approaching, >0 diverging

    var body: some View {
        let best = peer.bestDistance(myLat: myLat, myLon: myLon)

        HStack(spacing: 14) {

            // Avatar
            ZStack {
                Circle().fill(Color.blue.opacity(0.15)).frame(width: 46, height: 46)
                Image(systemName: "iphone").foregroundStyle(.blue).font(.title3)
            }

            // Data
            VStack(alignment: .leading, spacing: 6) {
                Text(peer.name).font(.subheadline.bold()).lineLimit(1)

                // Row 1 — velocity + heading
                HStack(spacing: 14) {
                    Label(String(format: "%.1f km/h", peer.velocityKmh),
                          systemImage: "speedometer")
                        .font(.caption).foregroundStyle(.blue)
                        .contentTransition(.numericText())
                        .animation(.easeInOut(duration: 0.2), value: peer.velocityKmh)
                    Label(String(format: "%.0f° %@",
                                 peer.heading, compassLabel(Double(peer.heading))),
                          systemImage: "location.north.fill")
                        .font(.caption).foregroundStyle(.orange)
                }

                // Row 2 — distance + source tag + fog level
                HStack(spacing: 14) {
                    if let (d, src) = best {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 5) {
                                Label(formatDistance(d),
                                      systemImage: src == .gps ? "location.fill" : "antenna.radiowaves.left.and.right")
                                    .font(.caption.bold())
                                    .foregroundStyle(src == .gps ? .teal : .indigo)
                                    .contentTransition(.numericText())
                                    .animation(.easeInOut(duration: 0.3), value: d)
                                // Source badge — shows GPS or raw signal strength in dBm
                                Text(src == .gps ? "GPS" : "\(peer.rssi) dBm")
                                    .font(.system(size: 8, weight: .bold))
                                    .padding(.horizontal, 4).padding(.vertical, 1)
                                    .background(src == .gps ? Color.teal.opacity(0.18) : Color.indigo.opacity(0.18))
                                    .foregroundStyle(src == .gps ? .teal : .indigo)
                                    .clipShape(Capsule())
                            }
                            if let cs = closingSpeed, abs(cs) > 0.3 {
                                let arrow = cs < 0 ? "arrow.down.circle.fill" : "arrow.up.circle.fill"
                                let col: Color = cs < 0 ? .green : .red
                                Label(String(format: "%+.1f m/s", cs), systemImage: arrow)
                                    .font(.system(size: 9)).foregroundStyle(col)
                            }
                        }
                    } else {
                        // No GPS fix and no RSSI yet — show signal bars as placeholder
                        Label("Locating…", systemImage: "dot.radiowaves.left.and.right")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    if peer.visibility >= 0 {
                        Label(peer.fogLevel.label, systemImage: peer.fogLevel.sfSymbol)
                            .font(.caption).foregroundStyle(peer.fogLevel.color)
                    }
                }

                if let warning {
                    PeerWarningBadge(warning: warning)
                }
            }

            Spacer()

            // Live indicator + RSSI dots + time-ago
            VStack(alignment: .trailing, spacing: 3) {
                Circle().fill(.green).frame(width: 8, height: 8)
                // Signal strength: 4 bars, filled proportionally to RSSI
                HStack(spacing: 1) {
                    ForEach(rssiBarsFilled(peer.rssi).indices, id: \.self) { i in
                        RoundedRectangle(cornerRadius: 1)
                            .fill(rssiBarsFilled(peer.rssi)[i] ? Color.green : Color.secondary.opacity(0.3))
                            .frame(width: 3, height: CGFloat(4 + i * 3))
                    }
                }
                TimelineView(.periodic(from: .now, by: 1.0)) { _ in
                    Text(peer.timeAgo).font(.caption2).foregroundStyle(.secondary)
                }
            }
        }
        .padding(12)
        .background(.regularMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .onChange(of: best?.metres) { _, newDist in
            if let old = prevDist, let new = newDist {
                let dt = Date.now.timeIntervalSince(prevTime)
                if dt > 0.5 {
                    closingSpeed = (new - old) / dt
                    prevTime = .now
                }
            }
            prevDist = newDist
        }
    }
}

/// Returns 4 booleans: whether each RSSI signal-strength bar is filled.
/// -50 dBm = excellent (4 bars), -95 dBm = very weak (1 bar).
private func rssiBarsFilled(_ rssi: Int) -> [Bool] {
    let bars: Int
    switch rssi {
    case ..<(-90):  bars = 0
    case -90 ..< -75: bars = 1
    case -75 ..< -60: bars = 2
    case -60 ..< -50: bars = 3
    default:          bars = 4
    }
    return (0..<4).map { $0 < bars }
}

// MARK: - Helpers

func compassLabel(_ degrees: Double) -> String {
    let dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    let norm  = (degrees.truncatingRemainder(dividingBy: 360) + 360)
                    .truncatingRemainder(dividingBy: 360)
    return dirs[Int((norm + 22.5) / 45) % 8]
}

func formatDistance(_ metres: Double) -> String {
    metres < 1000
        ? String(format: "%.0f m", metres)
        : String(format: "%.1f km", metres / 1000)
}

// MARK: - FogPreset (demo quick-select)

enum FogPreset: String, CaseIterable, Identifiable {
    case clear, light, moderate, dense, veryDense
    var id: String { rawValue }
    var label: String {
        switch self {
        case .clear:     return "Clear"
        case .light:     return "Light"
        case .moderate:  return "Mod"
        case .dense:     return "Dense"
        case .veryDense: return "V.Dense"
        }
    }
    var visibility: Double {
        switch self {
        case .clear:     return 100.0
        case .light:     return 22.0
        case .moderate:  return 10.0
        case .dense:     return 3.5
        case .veryDense: return 1.0
        }
    }
    var color: Color {
        switch self {
        case .clear:     return .green
        case .light:     return .yellow
        case .moderate:  return .orange
        case .dense:     return .red
        case .veryDense: return .purple
        }
    }
}

// MARK: - Preview

#Preview {
    ContentView()
}
