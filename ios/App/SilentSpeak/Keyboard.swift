import SwiftUI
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
///
/// With build 152 it got stuck again, while a correction was typed in the test
/// mode or as it was saved. That box stood in the camera's screen, which was
/// drawn again with every frame. So what is typed there is typed in a screen
/// of its own (TypingSheet), and the camera rests while any such screen is up.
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
        // Should it get stuck here, the note says so.
        if wasUp { CrashWatch.shared.doing("סוגר את המקלדת") }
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

extension View {
    /// For a screen to type in, over the camera's.
    func restsCamera(_ camera: Camera) -> some View {
        onAppear { camera.resting = true }.onDisappear { camera.resting = false }
    }
}

/// A text to type or correct, in a screen of its own with nothing in it that
/// moves. `save` is called once the keyboard has gone.
struct TypingSheet: View {
    let title: String
    let button: String
    let rightToLeft: Bool
    /// Why the text cannot be saved, to show; nil when it can.
    let problem: (String) -> String?
    /// The text is not to be saved, for a reason that needs no words.
    let refuses: (String) -> Bool
    let save: (String) -> Void
    @State var text: String
    @State private var closing = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let why = problem(text)
        NavigationStack {
            VStack(alignment: .leading, spacing: 12) {
                TypingBox(text: $text, rightToLeft: rightToLeft)
                    .frame(height: 140)
                    .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 12))
                // Its place is kept, so that nothing moves while typing.
                Text(text.isEmpty ? "" : why ?? "").font(.footnote).foregroundStyle(.orange)
                    .frame(maxWidth: .infinity, minHeight: 40, alignment: .topLeading)
                Spacer(minLength: 0)
            }
            .padding()
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("ביטול") { close {} }.disabled(closing)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(button) { close { save(text) } }
                        .bold()
                        .disabled(closing || why != nil || refuses(text))
                }
            }
        }
        .interactiveDismissDisabled()
    }

    private func close(_ then: @escaping () -> Void) {
        guard !closing else { return }
        closing = true
        Keyboard.close {
            then()
            dismiss()
        }
    }
}

/// UIKit's own text box, with the keyboard up as it appears. Its text is set
/// only when it differs, and what is typed is kept as typed: no
/// autocorrection, which may still be at work as the box goes.
struct TypingBox: UIViewRepresentable {
    @Binding var text: String
    let rightToLeft: Bool

    final class Box: UITextView {
        override func didMoveToWindow() {
            super.didMoveToWindow()
            guard window != nil else { return }
            DispatchQueue.main.async { [weak self] in
                guard let self, self.window != nil else { return }
                _ = self.becomeFirstResponder()
            }
        }
    }

    final class Follower: NSObject, UITextViewDelegate {
        var text: Binding<String>
        init(_ text: Binding<String>) { self.text = text }
        func textViewDidChange(_ view: UITextView) { text.wrappedValue = view.text }
    }

    func makeCoordinator() -> Follower { Follower($text) }

    func makeUIView(context: Context) -> Box {
        let box = Box()
        box.delegate = context.coordinator
        box.font = .preferredFont(forTextStyle: .title3)
        box.backgroundColor = .clear
        box.textAlignment = rightToLeft ? .right : .left
        box.textContainerInset = UIEdgeInsets(top: 12, left: 8, bottom: 12, right: 8)
        box.autocorrectionType = .no
        box.spellCheckingType = .no
        box.smartQuotesType = .no
        box.smartDashesType = .no
        box.inlinePredictionType = .no
        box.text = text
        return box
    }

    func updateUIView(_ box: Box, context: Context) {
        context.coordinator.text = $text
        if box.text != text, box.markedTextRange == nil { box.text = text }
    }
}
