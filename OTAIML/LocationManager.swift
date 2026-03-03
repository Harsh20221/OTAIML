//
//  LocationManager.swift
//  OTAIML
//
//  Created by Harsh Kumar on 04/03/26.
//

import Foundation
import Combine
import CoreLocation

class LocationManager: NSObject, ObservableObject {

    private let clManager = CLLocationManager()

    @Published var speed:       Double = 0.0    // m/s from GPS
    @Published var heading:     Double = 0.0    // magnetic heading, degrees 0–360
    @Published var latitude:    Double = 0.0    // decimal degrees
    @Published var longitude:   Double = 0.0    // decimal degrees
    @Published var authorizationStatus: CLAuthorizationStatus = .notDetermined
    @Published var isHeadingAvailable: Bool = false
    /// True once GPS provides a speed reading with a valid accuracy estimate.
    /// False when there's no satellite fix yet (CLLocation.speed == –1).
    @Published var isSpeedValid: Bool = false

    /// Convenience: speed converted to km/h, clamped to zero when invalid
    var speedKmh: Double { max(0, speed * 3.6) }

    override init() {
        super.init()
        clManager.delegate = self
        clManager.desiredAccuracy = kCLLocationAccuracyBestForNavigation
        clManager.distanceFilter  = kCLDistanceFilterNone
        clManager.headingFilter   = kCLHeadingFilterNone   // fire on every compass change
        authorizationStatus = clManager.authorizationStatus
        isHeadingAvailable  = CLLocationManager.headingAvailable()
    }

    func requestPermission() {
        clManager.requestWhenInUseAuthorization()
    }

    func startUpdating() {
        clManager.startUpdatingLocation()
        if CLLocationManager.headingAvailable() {
            clManager.startUpdatingHeading()
        }
    }

    func stopUpdating() {
        clManager.stopUpdatingLocation()
        clManager.stopUpdatingHeading()
    }
}

// MARK: - CLLocationManagerDelegate

extension LocationManager: CLLocationManagerDelegate {

    // CLLocationManager was created on the main thread (LocationManager is @MainActor
    // by default in this project), so all delegate callbacks arrive on the main thread.
    // We can therefore set @Published properties directly with no Task wrapping.

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        authorizationStatus = manager.authorizationStatus
        if authorizationStatus == .authorizedWhenInUse ||
           authorizationStatus == .authorizedAlways {
            startUpdating()
        }
    }

    func locationManager(_ manager: CLLocationManager,
                         didUpdateLocations locations: [CLLocation]) {
        guard let loc = locations.last else { return }
        let hasFix   = loc.horizontalAccuracy >= 0   // any position fix (cell/Wi-Fi/GPS)
        // speedAccuracy may stay -1 indoors even when we have a position fix.
        // Show the readout (0 km/h) whenever CoreLocation has any fix.
        let hasSpeed = hasFix && loc.speedAccuracy >= 0
        speed        = hasSpeed ? max(0, loc.speed) : 0.0
        isSpeedValid = hasFix   // gates UI display; 0 shown when stationary or no speed data
        if hasFix {
            latitude  = loc.coordinate.latitude
            longitude = loc.coordinate.longitude
        }
    }

    func locationManager(_ manager: CLLocationManager,
                         didUpdateHeading newHeading: CLHeading) {
        // Accept any reading; magneticHeading is valid even when accuracy is -1
        // (accuracy == -1 just means calibration data unavailable, not that the
        // heading value itself is wrong).
        heading = newHeading.magneticHeading
    }

    func locationManagerShouldDisplayHeadingCalibration(
        _ manager: CLLocationManager
    ) -> Bool { true }

    func locationManager(_ manager: CLLocationManager,
                         didFailWithError error: any Error) {
        // Silently ignore – expected on Simulator or without GPS
    }
}
