import UIKit

/// The keyboard, closed before a text box that it types into changes or goes.
///
/// With build 141 iOS's keyboard got stuck for good right after a sentence
/// typed in the test mode was saved: the screen stopped answering, inside
/// UIKit's keyboard (its task queue, waiting), and iOS ended the app when it
/// was to close (0x8BADF00D). Saving took the box away, or emptied it, at the
/// same moment as the keyboard was told to go, while the keyboard may still
/// have been busy with the typing (autocorrection). So the keyboard goes
/// first, and the box changes once it has.
enum Keyboard {
    /// On screen (iOS's notifications, on the main thread).
    private(set) static var up = false
    private static var observers: [NSObjectProtocol] = []

    /// Follows the keyboard; once, at launch.
    static func watch() {
        guard observers.isEmpty else { return }
        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: UIResponder.keyboardWillShowNotification, object: nil, queue: .main) { _ in Keyboard.up = true },
            center.addObserver(forName: UIResponder.keyboardDidHideNotification, object: nil, queue: .main) { _ in Keyboard.up = false },
        ]
    }

    /// Ends typing at once, wherever it is.
    @MainActor static func close() {
        _ = UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
    }

    /// Ends typing, and does `then` once the keyboard has gone (a moment
    /// later at most), so that no text box changes under it.
    @MainActor static func close(then: @escaping @MainActor () -> Void) {
        let wasUp = up
        close()
        guard wasUp else { return then() }
        Task { @MainActor in
            for _ in 0..<12 where up { try? await Task.sleep(nanoseconds: 50_000_000) }
            // And its own work after that.
            try? await Task.sleep(nanoseconds: 100_000_000)
            then()
        }
    }
}
