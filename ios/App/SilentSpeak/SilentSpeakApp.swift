import SwiftUI
import UIKit

@main
struct SilentSpeakApp: App {
    @StateObject private var coach = Coach()
    @StateObject private var camera = Camera()
    @Environment(\.scenePhase) private var phase
    @State private var problem = Diagnostics.problem()
    @SceneStorage("tab") private var tab = 0

    init() {
        Diagnostics.setUp()
    }

    var body: some Scene {
        WindowGroup {
            TabView(selection: $tab) {
                NavigationStack { RecordView() }
                    .tabItem { Label("מצלמה", systemImage: "mouth") }
                    .tag(0)
                NavigationStack { TrainView() }
                    .tabItem { Label("אימון", systemImage: "brain") }
                    .tag(1)
            }
            .environmentObject(coach)
            .environmentObject(camera)
            .environment(\.layoutDirection, .rightToLeft)
            .environment(\.locale, Locale(identifier: "he"))
            .onChange(of: phase) { _, p in
                // The camera is off whenever the app is not in front.
                // (Not on "inactive": a banner or Control Center would restart it.)
                if p == .active { camera.start() } else if p == .background, !camera.recording { camera.stop() }
                // Training leaves the GPU as soon as the app is not active:
                // iOS ends an iPhone app that uses the GPU in the background.
                coach.moved(active: p == .active, background: p == .background)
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
