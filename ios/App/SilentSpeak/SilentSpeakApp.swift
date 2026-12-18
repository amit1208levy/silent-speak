import SwiftUI

@main
struct SilentSpeakApp: App {
    @StateObject private var coach = Coach()
    @StateObject private var camera = Camera()
    @Environment(\.scenePhase) private var phase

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
                // The camera is off whenever the app is not in front.
                if p == .active { camera.start() } else if !camera.recording { camera.stop() }
            }
        }
    }
}
