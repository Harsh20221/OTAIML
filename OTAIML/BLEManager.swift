//
//  BLEManager.swift
//  OTAIML
//
//  Created by Harsh Kumar on 04/03/26.
//
//  Full-duplex BLE — ONE connection carries data in BOTH directions.
//
//  Architecture
//  ┌────────────────────────────────────────────────────────────────────┐
//  │ Each device is both a Peripheral (advertiser) and Central.        │
//  │                                                                    │
//  │ When A (central) connects to B (peripheral):                      │
//  │  • A subscribes to B's notifyChar → receives B's heading/speed    │
//  │  • A writes its OWN data to B's writeChar                         │
//  │    → B's didReceiveWrite fires → B stores A's heading/speed       │
//  │                                                                    │
//  │ Result: one BLE link, both directions. No reverse-connection.     │
//  │ This avoids the iOS advertising-throttle that causes half-duplex. │
//  └────────────────────────────────────────────────────────────────────┘
//
//  Service UUID     : A1B2C3D4-E5F6-7890-ABCD-EF1234567890
//  Notify Char UUID : A1B2C3D4-E5F6-7890-ABCD-EF1234567891 (peripheral→central)
//  Write  Char UUID : A1B2C3D4-E5F6-7890-ABCD-EF1234567892 (central→peripheral)
//  Payload (8 bytes): Float32 velocity (m/s) ‖ Float32 heading (°)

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
    // No custom == — Swift synthesises full structural equality so SwiftUI
    // re-renders PeerRow whenever velocity, heading, or lastSeen changes.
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
    /// Peripherals discovered and being managed (connected or connecting)
    private var managedPeripherals: [String: CBPeripheral] = [:]
    /// Write characteristic per connected peripheral — used to send OUR data to each peer
    private var peerWriteChars: [String: CBCharacteristic] = [:]

    // MARK: Peripheral side
    private var peripheralMgr: CBPeripheralManager!
    private var notifyChar: CBMutableCharacteristic?
    private var bufferFull = false

    // MARK: Timers — run independently of SwiftUI's render loop
    private var notifyTimer:  Timer?   // push our data via notifyChar (peripheral→central)
    private var writeTimer:   Timer?   // write our data via writeChar (central→peripheral)
    private var cleanupTimer: Timer?

    // MARK: Published state
    @Published var peers:           [PeerData]     = []
    @Published var isAdvertising:   Bool           = false
    @Published var isScanning:      Bool           = false
    @Published var centralState:    CBManagerState = .unknown
    @Published var peripheralState: CBManagerState = .unknown

    // MARK: Own data
    private(set) var ownVelocity: Float = 0.0
    private(set) var ownHeading:  Float = 0.0

    // MARK: Init

    override init() {
        super.init()
        central = CBCentralManager(delegate: self, queue: .main,
                                   options: [CBCentralManagerOptionShowPowerAlertKey: true])
        peripheralMgr = CBPeripheralManager(delegate: self, queue: .main,
                                            options: [CBPeripheralManagerOptionShowPowerAlertKey: true])

        // 5 Hz: push our data to subscribed centrals (peripheral→central path)
        notifyTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            self?.notifySubscribers()
        }
        // 5 Hz: write our data to all connected peripheral write characteristics (central→peripheral path)
        writeTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            self?.writeToAllPeers()
        }
        cleanupTimer = Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in
            self?.removeStalePeers()
        }
    }

    deinit {
        notifyTimer?.invalidate()
        writeTimer?.invalidate()
        cleanupTimer?.invalidate()
    }

    // MARK: - Public API

    func updateMyData(velocity: Float, heading: Float) {
        ownVelocity = velocity
        ownHeading  = heading
        notifySubscribers()   // immediate push as peripheral
        writeToAllPeers()     // immediate write as central
    }

    // MARK: - Peripheral helpers

    private func setupService() {
        peripheralMgr.removeAllServices()
        notifyChar = nil
        bufferFull = false

        // notifyChar: peripheral pushes its own data to subscribed centrals
        let nc = CBMutableCharacteristic(
            type:        BLEManager.notifyCharUUID,
            properties:  [.read, .notify],
            value:       nil,
            permissions: [.readable]
        )
        // writeChar: centrals write THEIR own data here so peripheral knows about them
        let wc = CBMutableCharacteristic(
            type:        BLEManager.writeCharUUID,
            properties:  [.write, .writeWithoutResponse],
            value:       nil,
            permissions: [.writeable]
        )
        notifyChar = nc

        let service = CBMutableService(type: BLEManager.serviceUUID, primary: true)
        service.characteristics = [nc, wc]
        peripheralMgr.add(service)
    }

    private func notifySubscribers() {
        guard !bufferFull,
              let char = notifyChar,
              peripheralState == .poweredOn else { return }
        let sent = peripheralMgr.updateValue(
            encode(velocity: ownVelocity, heading: ownHeading),
            for: char,
            onSubscribedCentrals: nil
        )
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

    /// Write our own data to every connected peer's write characteristic.
    /// This is the central→peripheral direction of the full-duplex link.
    private func writeToAllPeers() {
        let data = encode(velocity: ownVelocity, heading: ownHeading)
        for (id, peripheral) in managedPeripherals {
            guard peripheral.state == .connected,
                  let wc = peerWriteChars[id] else { continue }
            peripheral.writeValue(data, for: wc, type: .withoutResponse)
        }
    }

    // MARK: - Encode / Decode

    private func encode(velocity: Float, heading: Float) -> Data {
        var data = Data(count: 8)
        var v = velocity, h = heading
        withUnsafeBytes(of: &v) { data.replaceSubrange(0..<4, with: $0) }
        withUnsafeBytes(of: &h) { data.replaceSubrange(4..<8, with: $0) }
        return data
    }

    private func decode(_ data: Data) -> (velocity: Float, heading: Float)? {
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
        peers = copy   // single assignment fires @Published exactly once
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
        startScanning()   // keep scanning for additional peers
    }

    func centralManager(_ central: CBCentralManager,
                        didDisconnectPeripheral peripheral: CBPeripheral,
                        error: (any Error)?) {
        let id = peripheral.identifier.uuidString
        peerWriteChars.removeValue(forKey: id)
        peers.removeAll { $0.id == id }
        central.connect(peripheral, options: nil)   // auto-reconnect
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
                [BLEManager.notifyCharUUID, BLEManager.writeCharUUID],
                for: svc
            )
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
                // Subscribe to receive the peer's velocity/heading
                peripheral.readValue(for: char)
                peripheral.setNotifyValue(true, for: char)
            case BLEManager.writeCharUUID:
                // Store so writeToAllPeers() can use it, then send immediately
                peerWriteChars[id] = char
                let data = encode(velocity: ownVelocity, heading: ownHeading)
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
              let (v, h) = decode(data) else { return }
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
            setupService()
        } else {
            isAdvertising = false
            notifyChar = nil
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
        peripheral.setDesiredConnectionLatency(.low, for: central)
        bufferFull = false
        notifySubscribers()   // push current data immediately on subscribe
    }

    func peripheralManager(_ peripheral: CBPeripheralManager,
                           central: CBCentral,
                           didUnsubscribeFrom characteristic: CBCharacteristic) {}

    func peripheralManagerIsReady(toUpdateSubscribers peripheral: CBPeripheralManager) {
        bufferFull = false
        notifySubscribers()
    }

    func peripheralManager(_ peripheral: CBPeripheralManager,
                           didReceiveRead request: CBATTRequest) {
        guard request.characteristic.uuid == BLEManager.notifyCharUUID else { return }
        request.value = encode(velocity: ownVelocity, heading: ownHeading)
        peripheral.respond(to: request, withResult: .success)
    }

    /// Central is writing its own velocity/heading to our writeChar.
    /// This is how full-duplex works: the connected central tells US about itself.
    func peripheralManager(_ peripheral: CBPeripheralManager,
                           didReceiveWrite requests: [CBATTRequest]) {
        for request in requests {
            guard request.characteristic.uuid == BLEManager.writeCharUUID,
                  let data = request.value,
                  let (v, h) = decode(data) else { continue }
            let id   = request.central.identifier.uuidString
            let name = managedPeripherals[id]?.name
                    ?? "Peer \(String(id.prefix(4)).uppercased())"
            upsertPeer(id: id, name: name, velocity: v, heading: h)
            // Respond only for .write (not .writeWithoutResponse)
            if request.characteristic.properties.contains(.write) {
                peripheral.respond(to: request, withResult: .success)
            }
        }
    }
}
