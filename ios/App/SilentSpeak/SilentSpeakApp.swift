import LipKit
import SwiftUI
import UIKit

@main
struct SilentSpeakApp: App {
    @StateObject private var coaches = Coaches()
    @StateObject private var camera = Camera()
    @StateObject private var transcriber = Transcriber()
    @Environment(\.scenePhase) private var phase
    /// What is known about the last time, if the app stopped in the middle.
    @State private var report = SilentSpeakApp.lastTime()

    static func lastTime() -> String? {
        let parts = [Diagnostics.problem().map(Diagnostics.describe), CrashWatch.shared.start()].compactMap { $0 }
        return parts.isEmpty ? nil : parts.joined(separator: "\n\n")
    }

    init() {
        Diagnostics.setUp()
        Keyboard.watch()
        // A text that the keyboard had not typed when the app was closed.
        LinkStore()?.delete(.session)
    }

    var body: some Scene {
        WindowGroup {
            Tabs()
            .modifier(OpensModels())
            // Everything is made again for another language.
            .id(coaches.current.language)
            .environmentObject(coaches)
            .environmentObject(coaches.current)
            .environmentObject(camera)
            .environmentObject(transcriber)
            .environment(\.layoutDirection, .rightToLeft)
            .environment(\.locale, Locale(identifier: "he"))
            .onChange(of: phase) { _, p in
                // The camera is off whenever the app is not in front, but for
                // the keyboard mode's window (KeyboardMode).
                // (Not on "inactive": a banner or Control Center would restart it.)
                if p == .active { camera.start() } else if p == .background, !camera.recording, !camera.keepsOn { camera.stop() }
                // Training leaves the GPU as soon as the app is not active:
                // iOS ends an iPhone app that uses the GPU in the background.
                coaches.current.moved(active: p == .active, background: p == .background)
            }
            .onChange(of: phase, initial: true) { _, p in CrashWatch.shared.front(p == .active) }
            // The lip encoder first, which readings and recordings wait for;
            // then the transcriber, if it is ever used here, prepared for the
            // Neural Engine once per build, for minutes.
            .task {
                _ = try? await coaches.current.loadEncoder()
                await transcriber.prepareOnce()
            }
            .alert("האפליקציה נסגרה באמצע בפעם הקודמת", isPresented: Binding(
                get: { report != nil }, set: { if !$0 { report = nil } })
            ) {
                Button("העתק") {
                    if let report { UIPasteboard.general.string = report }
                    Diagnostics.clear()
                }
                Button("סגור", role: .cancel) { Diagnostics.clear() }
            } message: {
                Text((report ?? "") + "\n\nאפשר להעתיק ולשלוח את זה כדי למצוא את הסיבה.")
            }
        }
    }
}

/// The tabs. The chosen tab is kept in scene storage, which works only
/// inside a view (in the App itself every change was undone at once, so
/// the Training tab jumped back to the camera).
struct Tabs: View {
    @SceneStorage("tab") private var tab = 0
    @EnvironmentObject private var camera: Camera
    @ObservedObject private var window = WindowRequest.shared

    var body: some View {
        TabView(selection: $tab) {
            NavigationStack { RecordView() }
                .tabItem { Label("מצלמה", systemImage: "mouth") }
                .tag(0)
            NavigationStack { TrainView() }
                .tabItem { Label("אימון", systemImage: "brain") }
                .tag(1)
            NavigationStack { KeyboardModeView() }
                .tabItem { Label("מקלדת", systemImage: "keyboard") }
                .tag(2)
        }
        .onChange(of: window.waiting, initial: true) { _, waiting in
            guard waiting else { return }
            // Not over something that is being recorded.
            if camera.recording, !camera.keepsOn { window.done() } else { tab = 2 }
        }
    }
}
