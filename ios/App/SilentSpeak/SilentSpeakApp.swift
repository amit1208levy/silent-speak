import SwiftUI
import UIKit

@main
struct SilentSpeakApp: App {
    @StateObject private var coach = Coach()
    @StateObject private var camera = Camera()
    @Environment(\.scenePhase) private var phase
    @State private var problem = Diagnostics.problem()

    init() {
        Diagnostics.setUp()
    }

    var body: some Scene {
        WindowGroup {
            TabView {
                NavigationStack { RecordView(test: false) }
                    .tabItem { Label("הקלטה", systemImage: "mouth") }
                NavigationStack { RecordView(test: true) }
                    .tabItem { Label("מבחן", systemImage: "checkmark.circle") }
                NavigationStack { TrainView() }
                    .tabItem { Label("אימון", systemImage: "brain") }
            }
            .environmentObject(coach)
            .environmentObject(camera)
            .environment(\.layoutDirection, .rightToLeft)
            .environment(\.locale, Locale(identifier: "he"))
            .onChange(of: phase) { _, p in
                // The camera is off whenever the app is not in front, and
                // training stops: iOS ends apps that use the GPU in the background.
                // (Not on "inactive": a banner or Control Center would restart it.)
                if p == .active { camera.start() } else if p == .background, !camera.recording { camera.stop() }
                if p == .background, coach.training {
                    Diagnostics.stage("האפליקציה עברה לרקע")
                    coach.stopTraining()
                }
            }
            .task { try? await coach.loadEncoder() }
            .alert("האפליקציה נסגרה באמצע בפעם הקודמת", isPresented: Binding(
                get: { problem != nil }, set: { if !$0 { problem = nil } })
            ) {
                Button("העתק") {
                    if let problem { UIPasteboard.general.string = Diagnostics.describe(problem) }
                    Diagnostics.clear()
                }
                Button("סגור", role: .cancel) { Diagnostics.clear() }
            } message: {
                Text(problem.map(Diagnostics.describe) ?? "")
            }
        }
    }
}
