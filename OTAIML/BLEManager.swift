//
//  BLEManager.swift
//  OTAIML
//
//  Full-duplex BLE — ONE connection carries data in BOTH directions.
//
//  Architecture
//  ┌────────────────────────────────────────────────────────────────────┐
//  │ Each device is both a Peripheral (advertiser) and Central.        │
//  │                                                                    │
//  │ When A (central) connects to B (peripheral):                      │
//  │  • A subscribes to B's notifyChar → receives B's data             │
//  │  • A writes its OWN data to B's writeChar                         │
//  │    → B's didReceiveWrite fires → B stores A's data                │
//  │                                                                    │
//  │ Result: one BLE link, both directions. No reverse-connection.     │
//  └────────────────────────────────────────────────────────────────────┘
//
//  Service UUID     : A1B2C3D4-E5F6-7890-ABCD-EF1234567890
//  Notify Char UUID : A1B2C3D4-E5F6-7890-ABCD-EF1234567891 (peripheral→central)
//  Write  Char UUID : A1B2C3D4-E5F6-7890-ABCD-EF1234567892 (central→peripheral)
//
//  Payload (20 bytes):
//    bytes  0– 3  Float32 velocity   (m/s)
//    bytes  4– 7  Float32 heading    (°)
//    bytes  8–11  Float32 visibility (m), –1 = no LiDAR
//    bytes 12–15  Float32 latitude   (°)
//    bytes 16–19  Float32 longitude  (°)

import Foundation
import Combine
import CoreBluetooth
import UIKit

// MARK: - PeerData

/// Indicates which sensor produced the displayed distance.
enum DistanceSource {
    case gps   // haversine from GPS coordinates
    case ble   // log-distance path-loss from RSSI
}

struct PeerData: Identifiable, Equatable {
    let id: String
    var name:       String
    var velocity:   Float
    var heading:    Float
    var visibility: Float    // metres; –1 = peer has no LiDAR
    var latitude:   Float    // decimal degrees; 0 = no GPS fix
    var longitude:  Float
    var lastSeen:   Date
    var rssi:       Int = -100   // dBm; -100 = not yet measured

    var velocityKmh: Float { max(0, velocity * 3.6) }
    var fogLevel:    FogLevel { FogLevel.from(visibility: visibility) }

    var timeAgo: String {
        let s = Int(Date().timeIntervalSince(lastSeen))
        return s < 60 ? "\(s)s ago" : "\(s / 60)m ago"
    }

    /// Haversine distance in metres from a reference point.
    /// Returns nil when the peer has no GPS fix (lat ≈ lon ≈ 0).
    func distanceTo(lat: Double, lon: Double) -> Double? {
        guard abs(latitude) > 0.001 || abs(longitude) > 0.001 else { return nil }
        return haversineMetres(lat1: lat, lon1: lon,
                               lat2: Double(latitude), lon2: Double(longitude))
    }

    /// BLE signal-strength distance using the log-distance path-loss model.
    ///   d = 10 ^ ((A − RSSI) / (10 · n))
    /// A = −59 dBm  — typical iPhone BLE measured RSSI at exactly 1 m
    /// n = 2.5      — balanced indoor/outdoor path-loss exponent
    /// Returns nil when RSSI is unknown or too low to be meaningful.
    var rssiDistance: Double? {
        guard rssi > -95 && rssi < 0 else { return nil }
        let d = pow(10.0, (-59.0 - Double(rssi)) / 25.0)
        return min(d, 200)   // cap at 200 m (max reliable BLE range)
    }

    /// Returns the most accurate available distance estimate and its source.
    /// Strategy:
    ///   • GPS (haversine) when both devices have a real GPS fix — accurate outdoors.
    ///   • BLE RSSI path-loss model as fallback — works indoors / no GPS.
    func bestDistance(myLat: Double, myLon: Double) -> (metres: Double, source: DistanceSource)? {
        let myHasFix  = abs(myLat)      > 0.001 || abs(myLon)      > 0.001
        let peerHasFix = abs(latitude)  > 0.001 || abs(longitude)  > 0.001
        if myHasFix && peerHasFix,
           let g = distanceTo(lat: myLat, lon: myLon) {
            return (g, .gps)
        }
        if let b = rssiDistance { return (b, .ble) }
        return nil
    }
}

private func haversineMetres(lat1: Double, lon1: Double,
                              lat2: Double, lon2: Double) -> Double {
    let R  = 6_371_000.0
    let φ1 = lat1 * .pi / 180;  let φ2 = lat2 * .pi / 180
    let Δφ = (lat2 - lat1) * .pi / 180
    let Δλ = (lon2 - lon1) * .pi / 180
    let a  = sin(Δφ/2) * sin(Δφ/2) + cos(φ1) * cos(φ2) * sin(Δλ/2) * sin(Δλ/2)
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))
}

// MARK: - BLEManager

@MainActor
class BLEManager: NSObject, ObservableObject {

    // MARK: UUIDs
    static let serviceUUID    = CBUUID(string: "A1B2C3D4-E5F6-7890-ABCD-EF1234567890")
    static let notifyCharUUID = CBUUID(string: "A1B2C3D4-E5F6-7890-ABCD-EF1234567891")
    static let writeCharUUID  = CBUUID(string: "A1B2C3D4-E5F6-7890-ABCD-EF1234567892")

    // MARK: Central side
    private var central: CBCentralManager!
    private var managedPeripherals: [String: CBPeripheral]    = [:]
    private var peerWriteChars:     [String: CBCharacteristic] = [:]
    private var peerRSSI:           [String: Int]             = [:]   // most-recent dBm per peer
    private var rssiPollCounter = 0

    // MARK: Peripheral side
    private var peripheralMgr: CBPeripheralManager!
    private var notifyChar: CBMutableCharacteristic?
    private var bufferFull = false

    // MARK: Timers
    private var notifyTimer:  Timer?
    private var writeTimer:   Timer?
    private var cleanupTimer: Timer?

    // MARK: Published state
    @Published var peers:           [PeerData]     = []
    @Published var isAdvertising:   Bool           = false
    @Published var isScanning:      Bool           = false
    @Published var centralState:    CBManagerState = .unknown
    @Published var peripheralState: CBManagerState = .unknown

    // MARK: Own data
    private(set) var ownVelocity:   Float = 0.0
    private(set) var ownHeading:    Float = 0.0
    private(set) var ownVisibility: Float = -1.0
    private(set) var ownLatitude:   Float = 0.0
    private(set) var ownLongitude:  Float = 0.0

    // MARK: Init

    override init() {
        super.init()
        central = CBCentralManager(delegate: self, queue: .main,
                                   options: [CBCentralManagerOptionShowPowerAlertKey: true])
        peripheralMgr = CBPeripheralManager(delegate: self, queue: .main,
                                            options: [CBPeripheralManagerOptionShowPowerAlertKey: true])

        // 5 Hz: notify subscribed centrals (peripheral → central path)
        notifyTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in self?.notifySubscribers() }
        }
        // 5 Hz: write to connected peripherals (central → peripheral path)
        writeTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in self?.writeToAllPeers() }
        }
        cleanupTimer = Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in self?.removeStalePeers() }
        }
    }

    deinit {
        notifyTimer?.invalidate()
        writeTimer?.invalidate()
        cleanupTimer?.invalidate()
    }

    // MARK: - Public API

    func updateMyData(velocity: Float, heading: Float,
                      visibility: Float, latitude: Float, longitude: Float) {
        ownVelocity   = velocity
        ownHeading    = heading
        ownVisibility = visibility
        ownLatitude   = latitude
        ownLongitude  = longitude
        notifySubscribers()   // immediate push as peripheral
        writeToAllPeers()     // immediate write as central
    }

    // MARK: - Peripheral helpers

    private func setupService() {
        peripheralMgr.removeAllServices()
        notifyChar = nil
        bufferFull = false

        let nc = CBMutableCharacteristic(
            type: BLEManager.notifyCharUUID, properties: [.read, .notify],
            value: nil, permissions: [.readable])
        let wc = CBMutableCharacteristic(
            type: BLEManager.writeCharUUID, properties: [.write, .writeWithoutResponse],
            value: nil, permissions: [.writeable])
        notifyChar = nc

        let service = CBMutableService(type: BLEManager.serviceUUID, primary: true)
        service.characteristics = [nc, wc]
        peripheralMgr.add(service)
    }

    private func notifySubscribers() {
        guard !bufferFull, let char = notifyChar,
              peripheralState == .poweredOn else { return }
        let sent = peripheralMgr.updateValue(
            encode(velocity: ownVelocity, heading: ownHeading,
                   visibility: ownVisibility, latitude: ownLatitude, longitude: ownLongitude),
            for: char, onSubscribedCentrals: nil)
        if !sent { bufferFull = true }
    }

    // MARK: - Central helpers

    private func startScanning() {
        guard centralState == .poweredOn else { return }
        central.scanForPeripherals(withServices: [BLEManager.serviceUUID],
                                   options: [CBCentralManagerScanOptionAllowDuplicatesKey: false])
        isScanning = true
    }

    private func writeToAllPeers() {
        let data = encode(velocity: ownVelocity, heading: ownHeading,
                          visibility: ownVisibility, latitude: ownLatitude, longitude: ownLongitude)
        for (id, peripheral) in managedPeripherals {
            guard peripheral.state == .connected, let wc = peerWriteChars[id] else { continue }
            peripheral.writeValue(data, for: wc, type: .withoutResponse)
        }
        // Poll RSSI every 2 s (10 ticks × 0.2 s timer).
        rssiPollCounter += 1
        if rssiPollCounter % 10 == 0 {
            for peripheral in managedPeripherals.values where peripheral.state == .connected {
                peripheral.readRSSI()
            }
        }
    }

    // MARK: - Encode / Decode

    private func encode(velocity: Float, heading: Float,
                        visibility: Float, latitude: Float, longitude: Float) -> Data {
        var data = Data(count: 20)
        var v   = velocity
        var h   = heading
        var vis = visibility
        // Encode lat/lon as Int32 × 1e7 — 1e-7° precision ≈ 1.1 cm at equator.
        // Same 4 bytes as Float32, but no quantization at ~1 m.
        var latI = Int32(clamping: Int64(Double(latitude)  * 1e7))
        var lonI = Int32(clamping: Int64(Double(longitude) * 1e7))
        withUnsafeBytes(of: &v)    { data.replaceSubrange( 0..<4,  with: $0) }
        withUnsafeBytes(of: &h)    { data.replaceSubrange( 4..<8,  with: $0) }
        withUnsafeBytes(of: &vis)  { data.replaceSubrange( 8..<12, with: $0) }
        withUnsafeBytes(of: &latI) { data.replaceSubrange(12..<16, with: $0) }
        withUnsafeBytes(of: &lonI) { data.replaceSubrange(16..<20, with: $0) }
        return data
    }

    private func decode(_ data: Data) -> (velocity: Float, heading: Float,
                                          visibility: Float,
                                          latitude: Float, longitude: Float)? {
        guard data.count >= 8 else { return nil }
        let v   = data.withUnsafeBytes { $0.load(fromByteOffset:  0, as: Float.self) }
        let h   = data.withUnsafeBytes { $0.load(fromByteOffset:  4, as: Float.self) }
        let vis = data.count >= 12 ? data.withUnsafeBytes { $0.load(fromByteOffset:  8, as: Float.self) } : -1
        let lat: Float
        let lon: Float
        if data.count >= 20 {
            let latI = data.withUnsafeBytes { $0.load(fromByteOffset: 12, as: Int32.self) }
            let lonI = data.withUnsafeBytes { $0.load(fromByteOffset: 16, as: Int32.self) }
            lat = Float(Double(latI) / 1e7)
            lon = Float(Double(lonI) / 1e7)
        } else {
            lat = 0;  lon = 0
        }
        return (v, h, vis, lat, lon)
    }

    // MARK: - Peer management

    private func upsertPeer(id: String, name: String,
                             velocity: Float, heading: Float,
                             visibility: Float, latitude: Float, longitude: Float) {
        let rssiNow = peerRSSI[id] ?? -100
        var copy = peers
        if let i = copy.firstIndex(where: { $0.id == id }) {
            copy[i].velocity   = velocity
            copy[i].heading    = heading
            copy[i].visibility = visibility
            copy[i].latitude   = latitude
            copy[i].longitude  = longitude
            copy[i].lastSeen   = Date()
            copy[i].rssi       = rssiNow
        } else {
            copy.append(PeerData(id: id, name: name,
                                 velocity: velocity, heading: heading,
                                 visibility: visibility, latitude: latitude, longitude: longitude,
                                 lastSeen: Date(), rssi: rssiNow))
        }
        peers = copy
    }

    private func removeStalePeers() {
        peers.removeAll { Date().timeIntervalSince($0.lastSeen) > 15 }
    }
}

// MARK: - CBCentralManagerDelegate

extension BLEManager: CBCentralManagerDelegate {

    func centralManagerDidUpdateState(_ central: CBCentralManager) {
        centralState = central.state
        if central.state == .poweredOn { startScanning() }
        else { isScanning = false }
    }

    func centralManager(_ central: CBCentralManager,
                        didDiscover peripheral: CBPeripheral,
                        advertisementData: [String: Any], rssi RSSI: NSNumber) {
        let id = peripheral.identifier.uuidString
        peerRSSI[id] = RSSI.intValue   // store initial signal strength at discovery
        guard managedPeripherals[id] == nil else { return }
        peripheral.delegate = self
        managedPeripherals[id] = peripheral
        central.connect(peripheral, options: nil)
    }

    func centralManager(_ central: CBCentralManager,
                        didConnect peripheral: CBPeripheral) {
        peripheral.discoverServices([BLEManager.serviceUUID])
        startScanning()
    }

    func centralManager(_ central: CBCentralManager,
                        didDisconnectPeripheral peripheral: CBPeripheral,
                        error: (any Error)?) {
        let id = peripheral.identifier.uuidString
        peerWriteChars.removeValue(forKey: id)
        peers.removeAll { $0.id == id }
        central.connect(peripheral, options: nil)
        startScanning()
    }

    func centralManager(_ central: CBCentralManager,
                        didFailToConnect peripheral: CBPeripheral,
                        error: (any Error)?) {
        managedPeripherals.removeValue(forKey: peripheral.identifier.uuidString)
        startScanning()
    }
}

// MARK: - CBPeripheralDelegate

extension BLEManager: CBPeripheralDelegate {

    func peripheral(_ peripheral: CBPeripheral,
                    didDiscoverServices error: (any Error)?) {
        guard error == nil, let services = peripheral.services else { return }
        for svc in services where svc.uuid == BLEManager.serviceUUID {
            peripheral.discoverCharacteristics(
                [BLEManager.notifyCharUUID, BLEManager.writeCharUUID], for: svc)
        }
    }

    func peripheral(_ peripheral: CBPeripheral,
                    didDiscoverCharacteristicsFor service: CBService,
                    error: (any Error)?) {
        guard error == nil, let chars = service.characteristics else { return }
        let id = peripheral.identifier.uuidString
        for char in chars {
            switch char.uuid {
            case BLEManager.notifyCharUUID:
                peripheral.readValue(for: char)
                peripheral.setNotifyValue(true, for: char)
            case BLEManager.writeCharUUID:
                peerWriteChars[id] = char
                let data = encode(velocity: ownVelocity, heading: ownHeading,
                                  visibility: ownVisibility, latitude: ownLatitude, longitude: ownLongitude)
                peripheral.writeValue(data, for: char, type: .withoutResponse)
            default:
                break
            }
        }
    }

    func peripheral(_ peripheral: CBPeripheral,
                    didUpdateValueFor characteristic: CBCharacteristic,
                    error: (any Error)?) {
        guard error == nil,
              characteristic.uuid == BLEManager.notifyCharUUID,
              let data = characteristic.value,
              let (v, h, vis, lat, lon) = decode(data) else { return }
        let id   = peripheral.identifier.uuidString
        let name = peripheral.name ?? "Peer \(String(id.prefix(4)).uppercased())"
        upsertPeer(id: id, name: name, velocity: v, heading: h,
                   visibility: vis, latitude: lat, longitude: lon)
    }

    func peripheral(_ peripheral: CBPeripheral,
                    didReadRSSI RSSI: NSNumber, error: (any Error)?) {
        guard error == nil else { return }
        let id  = peripheral.identifier.uuidString
        let val = RSSI.intValue
        peerRSSI[id] = val
        // Live-update the published peer so the UI reflects new RSSI immediately.
        if let i = peers.firstIndex(where: { $0.id == id }) {
            peers[i].rssi = val
        }
    }
}

// MARK: - CBPeripheralManagerDelegate

extension BLEManager: CBPeripheralManagerDelegate {

    func peripheralManagerDidUpdateState(_ peripheral: CBPeripheralManager) {
        peripheralState = peripheral.state
        if peripheral.state == .poweredOn {
            setupService()
        } else {
            isAdvertising = false
            notifyChar    = nil
            bufferFull    = false
        }
    }

    func peripheralManager(_ peripheral: CBPeripheralManager,
                           didAdd service: CBService, error: (any Error)?) {
        guard error == nil else { return }
        peripheral.startAdvertising([
            CBAdvertisementDataServiceUUIDsKey: [BLEManager.serviceUUID],
            CBAdvertisementDataLocalNameKey:    UIDevice.current.name
        ])
    }

    func peripheralManagerDidStartAdvertising(_ peripheral: CBPeripheralManager,
                                              error: (any Error)?) {
        isAdvertising = (error == nil)
    }

    func peripheralManager(_ peripheral: CBPeripheralManager, central: CBCentral,
                           didSubscribeTo characteristic: CBCharacteristic) {
        peripheral.setDesiredConnectionLatency(.low, for: central)
        bufferFull = false
        notifySubscribers()
    }

    func peripheralManager(_ peripheral: CBPeripheralManager, central: CBCentral,
                           didUnsubscribeFrom characteristic: CBCharacteristic) {}

    func peripheralManagerIsReady(toUpdateSubscribers peripheral: CBPeripheralManager) {
        bufferFull = false
        notifySubscribers()
    }

    func peripheralManager(_ peripheral: CBPeripheralManager,
                           didReceiveRead request: CBATTRequest) {
        guard request.characteristic.uuid == BLEManager.notifyCharUUID else { return }
        request.value = encode(velocity: ownVelocity, heading: ownHeading,
                               visibility: ownVisibility, latitude: ownLatitude, longitude: ownLongitude)
        peripheral.respond(to: request, withResult: .success)
    }

    func peripheralManager(_ peripheral: CBPeripheralManager,
                           didReceiveWrite requests: [CBATTRequest]) {
        for request in requests {
            guard request.characteristic.uuid == BLEManager.writeCharUUID,
                  let data = request.value,
                  let (v, h, vis, lat, lon) = decode(data) else { continue }
            let id   = request.central.identifier.uuidString
            let name = managedPeripherals[id]?.name ?? "Peer \(String(id.prefix(4)).uppercased())"
            upsertPeer(id: id, name: name, velocity: v, heading: h,
                       visibility: vis, latitude: lat, longitude: lon)
            if request.characteristic.properties.contains(.write) {
                peripheral.respond(to: request, withResult: .success)
            }
        }
    }
}
