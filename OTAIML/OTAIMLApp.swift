//
//  OTAIMLApp.swift
//  OTAIML
//
//  Created by Harsh Kumar on 04/03/26.
//

import SwiftUI
import CoreData

@main
struct OTAIMLApp: App {
    let persistenceController = PersistenceController.shared

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environment(\.managedObjectContext, persistenceController.container.viewContext)
        }
    }
}
