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
//*This code is basically a GPS and compass manager for the fog detection app. Think of it as the part that knows where you are, how fast you're moving, and which direction you're facing.

//*What It Does
//?This is like having a digital dashboard in your car - it shows your speed, location (latitude/longitude), and compass direction. The app needs this information because fog conditions can vary by location and it helps other nearby devices know where you are when sharing fog data over Bluetooth.

//*The Main Parts
//?Published Variables - These are like the display screens on your dashboard that automatically update:
//?speed - How fast you're moving in meters per second heading - Which compass direction you're facing (0-360 degrees) latitude/longitude - Your exact position on Earth authorizationStatus - Whether you've given the app permission to use GPS Permission Handling - Just like how apps ask "Can this app use your location?", this code manages that permission and automatically starts tracking once you say yes.

//*How It Works
//#Setup Phase: When the app starts, it asks iOS for the most accurate GPS possible (like navigation-grade accuracy) and says "tell me about every little movement or direction change."

//?Getting Your Location: Every time you move, iOS sends a location update. The code is smart about this - it knows that sometimes you can get your position but not your speed (like when you're indoors), so it handles both cases gracefully.

///Getting Your Direction: The compass part works separately and tells you which way you're facing. It accepts readings even when the compass isn't perfectly calibrated, because an approximate direction is better than no direction.

//!Smart Speed Handling: Here's the clever part - GPS speed can be unreliable indoors or when stationary. So the code shows "0 km/h" when you're not moving or when GPS can't determine speed, rather than showing confusing negative numbers or error messages.

//*Why It's Built This Way
//?The code automatically starts tracking when you grant permission, so you don't have to remember to turn anything on. It also updates the user interface instantly because it runs on the "main thread" (think of this as the main highway that connects to your screen).

//?It's designed to fail gracefully - if GPS isn't working (like on the iPhone Simulator), it just quietly continues without crashing or showing error messages.

//?Conclusion: This is the part of the app that knows where you are and how you're moving, which it needs to share fog information with other nearby devices and to understand how fog conditions relate to your location.