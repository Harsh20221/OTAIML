//
//  BLEManager.swift
//  OTAIML
//
//  Created by Harsh Kumar on 04/03/26.
//
//  Dual-role BLE manager:
//    • Peripheral – advertises and notifies subscribed centrals at 5 Hz
//    • Central   – scans, connects, and reads notifications from peers
//
//  Protocol
//    Service UUID       : A1B2C3D4-E5F6-7890-ABCD-EF1234567890
//    Characteristic UUID: A1B2C3D4-E5F6-7890-ABCD-EF1234567891
//    Payload (8 bytes)  : Float32 velocity (m/s) | Float32 heading (°)

import Foundation
import Combine
import CoreBluetooth
import UIKit

// MARK: - PeerData

struct PeerData: Identifiable, Equatable {
    let id: String
    var name: String
    var velocity: Float
    var heading: Float
    var lastSeen: Date

    var velocityKmh: Float { max(0, velocity * 3.6) }

    var timeAgo: String {
        let s = Int(Date().timeIntervalSince(lastSeen))
        return s < 60 ? "\(s)s ago" : "\(s / 60)m ago"
    }
    // NOTE: No custom == — Swift synthesises full structural equality.
    // This is critical: SwiftUI uses == to diff view inputs. If we only
    // compared by id, SwiftUI would skip re-rendering PeerRow when
    // heading or velocity changed.
}

// MARK: - BLEManager

@MainActor
class BLEManager: NSObject, ObservableObject {

    // MARK: UUIDs
    static let serviceUUID  = CBUUID(string: "A1B2C3D4-E5F6-7890-ABCD-EF1234567890")
    static let dataCharUUID = CBUUID(string: "A1B2C3D4-E5F6-7890-ABCD-EF1234567891")

    // MARK: Central
    private var central: CBCentralManager!
    private var managedPeripherals: [String: CBPeripheral] = [:]

    // MARK: Peripheral
    private var peripheralMgr: CBPeripheralManager!
    private var dataChar: CBMutableCharacteristic?
    /// True when CoreBluetooth's transmit queue is full; cleared in peripheralManagerIsReady.
    private var bufferFull = false

    // MARK: Internal timers
    private var pushTimer:    Timer?
    private var cleanupTimer: Timer?

    // MARK: Published state
    @Published var peers:           [PeerData]     = []
    @Published var isAdvertising:   Bool           = false
    @Published var isScanning:      Bool           = false
    @Published var centralState:    CBManagerState = .unknown
    @Published var peripheralState: CBManagerState = .unknown

    // MARK: Own data (set by ContentView)
    private(set) var ownVelocity: Float = 0.0
    private(set) var ownHeading:  Float = 0.0

    // MARK: Init

    override init() {
        super.init()
        // Both managers deliver callbacks on the main queue
        central = CBCentralManager(delegate: self, queue: .main,
                                   options: [CBCentralManagerOptionShowPowerAlertKey: true])
        peripheralMgr = CBPeripheralManager(delegate: self, queue: .main,
                                            options: [CBPeripheralManagerOptionShowPowerAlertKey: true])

        // 5 Hz push timer – completely independent of SwiftUI's render loop
        pushTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            self?.pushToSubscribers()
        }
        // Prune peers that haven't been heard from in 15 s
        cleanupTimer = Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in
            self?.removeStalePeers()
        }
    }

    deinit {
        pushTimer?.invalidate()
        cleanupTimer?.invalidate()
    }

    // MARK: - Public API

    /// Called by ContentView whenever local velocity/heading changes.
    /// Updates cached values and triggers an immediate BLE push.
    func updateMyData(velocity: Float, heading: Float) {
        ownVelocity = velocity
        ownHeading  = heading
        pushToSubscribers()
    }

    // MARK: - Peripheral helpers

    private func setupAndAdvertise() {
        peripheralMgr.removeAllServices()
        dataChar  = nil
        bufferFull = false

        let char = CBMutableCharacteristic(
            type:        BLEManager.dataCharUUID,
            properties:  [.read, .notify],
            value:       nil,
            permissions: [.readable]
        )
        dataChar = char

        let service = CBMutableService(type: BLEManager.serviceUUID, primary: true)
        service.characteristics = [char]
        peripheralMgr.add(service)
        // Advertising starts in peripheralManager(_:didAdd:error:)
    }

    /// Sends current velocity+heading to all subscribed centrals.
    /// Skips only when the transmit buffer is full (bufferFull) or peripheral not ready.
    /// Does NOT gate on a subscriber-ID set — that set could be stale after a BT restart.
    /// CoreBluetooth's updateValue silently no-ops when no one is subscribed.
    private func pushToSubscribers() {
        guard !bufferFull,
              let char = dataChar,
              peripheralState == .poweredOn else { return }
        let data = encode(velocity: ownVelocity, heading: ownHeading)
        let sent = peripheralMgr.updateValue(data, for: char, onSubscribedCentrals: nil)
        if !sent { bufferFull = true }
    }

    // MARK: - Central helpers

    private func startScanning() {
        guard centralState == .poweredOn else { return }
        central.scanForPeripherals(
            withServices: [BLEManager.serviceUUID],
            options: [CBCentralManagerScanOptionAllowDuplicatesKey: false]
        )
        isScanning = true
    }

    // MARK: - Encode / Decode

    private func encode(velocity: Float, heading: Float) -> Data {
        var data = Data(count: 8)
        var v = velocity, h = heading
        withUnsafeBytes(of: &v) { data.replaceSubrange(0..<4, with: $0) }
        withUnsafeBytes(of: &h) { data.replaceSubrange(4..<8, with: $0) }
        return data
    }

    private func decode(data: Data) -> (velocity: Float, heading: Float)? {
        guard data.count >= 8 else { return nil }
        let v = data.withUnsafeBytes { $0.load(fromByteOffset: 0, as: Float.self) }
        let h = data.withUnsafeBytes { $0.load(fromByteOffset: 4, as: Float.self) }
        return (v, h)
    }

    // MARK: - Peer management

    private func upsertPeer(id: String, name: String, velocity: Float, heading: Float) {
        var copy = peers
        if let i = copy.firstIndex(where: { $0.id == id }) {
            copy[i].velocity = velocity
            copy[i].heading  = heading
            copy[i].lastSeen = Date()
        } else {
            copy.append(PeerData(id: id, name: name,
                                 velocity: velocity, heading: heading,
                                 lastSeen: Date()))
        }
        peers = copy   // single assignment → @Published fires exactly once
    }

    private func removeStalePeers() {
        peers.removeAll { Date().timeIntervalSince($0.lastSeen) > 15 }
    }
}

// MARK: - CBCentralManagerDelegate

extension BLEManager: CBCentralManagerDelegate {

    func centralManagerDidUpdateState(_ central: CBCentralManager) {
        centralState = central.state
        if central.state == .poweredOn {
            startScanning()
        } else {
            isScanning = false
        }
    }

    func centralManager(_ central: CBCentralManager,
                        didDiscover peripheral: CBPeripheral,
                        advertisementData: [String: Any],
                        rssi RSSI: NSNumber) {
        let id = peripheral.identifier.uuidString
        guard managedPeripherals[id] == nil else { return }
        peripheral.delegate = self
        managedPeripherals[id] = peripheral
        central.connect(peripheral, options: nil)
    }

    func centralManager(_ central: CBCentralManager,
                        didConnect peripheral: CBPeripheral) {
        peripheral.discoverServices([BLEManager.serviceUUID])
        // Keep scanning for additional peers
        startScanning()
    }

    func centralManager(_ central: CBCentralManager,
                        didDisconnectPeripheral peripheral: CBPeripheral,
                        error: (any Error)?) {
        let id = peripheral.identifier.uuidString
        peers.removeAll { $0.id == id }
        // Immediately try to reconnect to this peripheral
        central.connect(peripheral, options: nil)
        // Also resume scanning so new peers can be found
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
            peripheral.discoverCharacteristics([BLEManager.dataCharUUID], for: svc)
        }
    }

    func peripheral(_ peripheral: CBPeripheral,
                    didDiscoverCharacteristicsFor service: CBService,
                    error: (any Error)?) {
        guard error == nil, let chars = service.characteristics else { return }
        for char in chars where char.uuid == BLEManager.dataCharUUID {
            peripheral.readValue(for: char)             // read current value immediately
            peripheral.setNotifyValue(true, for: char)  // subscribe to ongoing updates
        }
    }

    func peripheral(_ peripheral: CBPeripheral,
                    didUpdateValueFor characteristic: CBCharacteristic,
                    error: (any Error)?) {
        guard error == nil,
              characteristic.uuid == BLEManager.dataCharUUID,
              let data = characteristic.value,
              let (v, h) = decode(data: data) else { return }
        let id   = peripheral.identifier.uuidString
        let name = peripheral.name ?? "Peer \(String(id.prefix(4)).uppercased())"
        upsertPeer(id: id, name: name, velocity: v, heading: h)
    }
}

// MARK: - CBPeripheralManagerDelegate

extension BLEManager: CBPeripheralManagerDelegate {

    func peripheralManagerDidUpdateState(_ peripheral: CBPeripheralManager) {
        peripheralState = peripheral.state
        if peripheral.state == .poweredOn {
            setupAndAdvertise()
        } else {
            isAdvertising = false
            dataChar   = nil
            bufferFull = false
        }
    }

    func peripheralManager(_ peripheral: CBPeripheralManager,
                           didAdd service: CBService,
                           error: (any Error)?) {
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

    func peripheralManager(_ peripheral: CBPeripheralManager,
                           central: CBCentral,
                           didSubscribeTo characteristic: CBCharacteristic) {
        // Request minimum connection latency for real-time updates
        peripheral.setDesiredConnectionLatency(.low, for: central)
        // Push immediately so the central gets a reading right away
        bufferFull = false
        pushToSubscribers()
    }

    func peripheralManager(_ peripheral: CBPeripheralManager,
                           central: CBCentral,
                           didUnsubscribeFrom characteristic: CBCharacteristic) {
        // Nothing to track — updateValue handles empty subscriber lists gracefully
    }

    /// CoreBluetooth calls this when the transmit queue drains after a
    /// previous updateValue returned false – retry immediately.
    func peripheralManagerIsReady(toUpdateSubscribers peripheral: CBPeripheralManager) {
        bufferFull = false   // queue drained — safe to push again
        pushToSubscribers()
    }

    func peripheralManager(_ peripheral: CBPeripheralManager,
                           didReceiveRead request: CBATTRequest) {
        guard request.characteristic.uuid == BLEManager.dataCharUUID else { return }
        request.value = encode(velocity: ownVelocity, heading: ownHeading)
        peripheral.respond(to: request, withResult: .success)
    }
}
