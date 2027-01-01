import AppIntents
import LipLink
import SwiftUI

/// The keyboard mode's window by a shortcut: from the Shortcuts app, and from
/// there the Action button, Back Tap, Control Center or Siri. iOS lets an app
/// turn the camera on, and open such a window, only while it is in front: so
/// the shortcut opens the app, which opens the window by itself, and is over
/// once the window is up. A step after it ("Open App") can then go straight
/// back to where the person writes.
struct OpenLipWindow: AppIntent {
    static var title: LocalizedStringResource = "פתח את חלון המקלדת"
    static var description = IntentDescription("מפעיל את מצב המקלדת: המצלמה נדלקת, והחלון הקטן נפתח מעל כל אפליקציה.")
    static var openAppWhenRun = true
    /// Never from a locked phone.
    static var authenticationPolicy: IntentAuthenticationPolicy = .requiresAuthentication

    @MainActor func perform() async throws -> some IntentResult {
        await WindowRequest.shared.open()
        return .result()
    }
}

struct SilentSpeakShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(intent: OpenLipWindow(),
                    phrases: ["פתח את החלון של \(.applicationName)", "Open the \(.applicationName) window"],
                    shortTitle: "חלון המקלדת", systemImageName: "mouth")
    }
}

/// What the shortcut, or the keyboard's button, asks of the screens: the tabs go to the keyboard's, which
/// opens the window as soon as it can.
@MainActor
final class WindowRequest: ObservableObject {
    static let shared = WindowRequest()
    @Published private(set) var waiting = false
    /// The keyboard's letters, when it was the one to ask.
    private(set) var tongue: Tongue?

    /// Asks, and waits until the window is up, or cannot be, or for as long as
    /// a shortcut may take.
    func open() async {
        waiting = true
        for _ in 0..<100 where waiting { try? await Task.sleep(nanoseconds: 200_000_000) }
        done()
    }

    func done() {
        waiting = false
        tongue = nil
    }

    /// The keyboard opened the app. Another app may open the same link, so it
    /// counts only with what the keyboard has just left in the store, once.
    func opened(by url: URL) {
        guard let link = LinkStore.link, url.scheme?.lowercased() == link.scheme?.lowercased(),
              let store = LinkStore(), let ask = Link.opens(store.read(.ask), now: Date()) else { return }
        store.delete(.ask)
        tongue = ask.tongue
        Task { await open() }
    }
}
