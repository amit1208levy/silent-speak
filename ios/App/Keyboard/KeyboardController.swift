import LipLink
import UIKit

/// The Silent Speak keyboard: it looks and types like the iPhone's own, and has
/// a button that has the app read the lips in its floating window
/// (KeyboardMode in the app) and types what it read. It needs "full access" to
/// reach the app and to click as keys are pressed, and uses it for that alone:
/// it has no code for the network, and keeps and logs nothing that is typed.
final class KeyboardController: UIInputViewController {
    private let model = KeysModel()
    private let board = BoardView()
    private let bar = BarView()
    private var height: NSLayoutConstraint?

    override func viewDidLoad() {
        super.viewDidLoad()
        // The clicks are iOS's own: heard when they are on in its settings.
        let clicks = ClickView(frame: view.bounds, inputViewStyle: .keyboard)
        clicks.allowsSelfSizing = true
        // iOS sizes this view by its frame: without that (translatesAutoresizing…
        // = false) an installed keyboard comes up empty, though not one that
        // an app shows as its own.
        inputView = clicks
        model.keyboard = self
        model.changed = { [weak self] in self?.show() }
        board.model = model
        bar.model = model
        // The bar is under the keys: the letter that rises from the first row covers it.
        for v in [bar, board] {
            v.translatesAutoresizingMaskIntoConstraints = false
            clicks.addSubview(v)
        }
        let height = clicks.heightAnchor.constraint(equalToConstant: total)
        height.priority = .init(999)
        self.height = height
        NSLayoutConstraint.activate([
            bar.leadingAnchor.constraint(equalTo: clicks.leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: clicks.trailingAnchor),
            bar.topAnchor.constraint(equalTo: clicks.topAnchor),
            bar.bottomAnchor.constraint(equalTo: board.topAnchor),
            board.leadingAnchor.constraint(equalTo: clicks.leadingAnchor),
            board.trailingAnchor.constraint(equalTo: clicks.trailingAnchor),
            board.bottomAnchor.constraint(equalTo: clicks.bottomAnchor),
            board.heightAnchor.constraint(equalTo: clicks.heightAnchor, constant: -barHeight),
            height,
        ])
    }

    /// Lying down, the rows are low.
    private var low: Bool { UIScreen.main.bounds.width > UIScreen.main.bounds.height }
    private var barHeight: CGFloat { Board.bar }
    private var total: CGFloat { barHeight + Board.height(width: min(UIScreen.main.bounds.width, UIScreen.main.bounds.height), low: low) }

    override func viewWillLayoutSubviews() {
        super.viewWillLayoutSubviews()
        if height?.constant != total { height?.constant = total }
        board.low = low
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        model.appear(fullAccess: hasFullAccess, globe: needsInputModeSwitchKey)
        requestSupplementaryLexicon { [weak self] lexicon in
            let words = lexicon.entries.map { ($0.userInput, $0.documentText) }
            DispatchQueue.main.async { self?.model.learn(words) }
        }
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        board.letGo()
        model.disappear()
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        model.textChanged()
    }

    override func traitCollectionDidChange(_ previous: UITraitCollection?) {
        super.traitCollectionDidChange(previous)
        show()
    }

    private func show() {
        let dark = textDocumentProxy.keyboardAppearance == .dark || traitCollection.userInterfaceStyle == .dark
        board.show(dark: dark)
        bar.show(dark: dark)
    }
}

private final class ClickView: UIInputView, UIInputViewAudioFeedback {
    var enableInputClicksWhenVisible: Bool { true }
}
