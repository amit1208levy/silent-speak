import LipLink
import SwiftUI
import UIKit

/// The Silent Speak keyboard: letters, and a button that has the app read the
/// lips in its floating window (KeyboardMode in the app) and types what it
/// read. It needs "full access" to reach the app, and uses it for that alone:
/// it has no code for the network, and keeps and logs nothing that is typed.
final class KeyboardController: UIInputViewController {
    private let model = KeysModel()
    private var height: NSLayoutConstraint?

    override func viewDidLoad() {
        super.viewDidLoad()
        model.keyboard = self
        let host = UIHostingController(rootView: KeysView(model: model))
        host.view.backgroundColor = .clear
        host.view.translatesAutoresizingMaskIntoConstraints = false
        addChild(host)
        view.addSubview(host.view)
        host.didMove(toParent: self)
        let height = view.heightAnchor.constraint(equalToConstant: 292)
        height.priority = .init(999)
        self.height = height
        NSLayoutConstraint.activate([
            host.view.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            host.view.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            host.view.topAnchor.constraint(equalTo: view.topAnchor),
            host.view.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            height,
        ])
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        model.appear(fullAccess: hasFullAccess, globe: needsInputModeSwitchKey)
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        model.disappear()
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        model.textChanged()
    }
}

/// What the keyboard shows, and what its keys do.
@MainActor
final class KeysModel: ObservableObject {
    @Published private(set) var side = KeySide()
    @Published private(set) var fullAccess = true
    /// This build can reach the app (LinkStore).
    @Published private(set) var linked = true
    @Published private(set) var globe = true
    @Published var page = Keys.Page.hebrew
    @Published private(set) var capital = false
    /// What was read last: the first was typed, and the others are offered
    /// in its place.
    @Published private(set) var offers: [String] = []

    weak var keyboard: KeyboardController?
    private var store: LinkStore?
    private var bell: Bell?
    private var clock: Timer?
    /// The text just typed for the person, as it was typed.
    private var typed = ""
    /// The text box that the clip was asked for in.
    private var box: UUID?
    private var letters = Keys.Page.hebrew

    private var proxy: UITextDocumentProxy? { keyboard?.textDocumentProxy }

    // MARK: the app

    func appear(fullAccess: Bool, globe: Bool) {
        self.fullAccess = fullAccess
        self.globe = globe
        guard fullAccess, bell == nil else { return }
        store = LinkStore()
        linked = store != nil
        guard let store else { return }
        side = KeySide()
        bell = store.listen(to: .session) { [weak self] in
            MainActor.assumeIsolated { self?.hear() }
        }
        clock = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
        send(side.hello(now: Date()))
    }

    func disappear() {
        if let open = side.open { send(side.done(open, typed: false, now: Date())) }
        clock?.invalidate()
        clock = nil
        bell = nil
        store = nil
        offers = []
        typed = ""
    }

    func tapLips() {
        offers = []
        typed = ""
        let ask = side.tap(now: Date())
        if ask.what == .start { box = proxy?.documentIdentifier }
        send(ask)
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
    }

    private func send(_ ask: Ask) { store?.write(Link.data(ask), as: .ask) }

    private func hear() {
        guard let s = store?.read(.session).flatMap(Link.session) else { return }
        guard let (clip, texts) = side.heard(s, now: Date()) else { return }
        send(side.done(clip, typed: true, now: Date()))
        // Another box than the one it was said for: offered, not typed.
        offers = texts
        if let first = texts.first, box == proxy?.documentIdentifier { type(first) }
    }

    private func tick() {
        let was = side.show
        var now = side
        now.tick(now: Date())
        guard now.show != was else { return }
        side = now
        // The app was closed with a text still there.
        if now.show == .away { store?.delete(.session) }
    }

    // MARK: typing

    private func type(_ text: String) {
        typed = Typing.insertion(text, after: proxy?.documentContextBeforeInput)
        proxy?.insertText(typed)
    }

    /// Takes one of the texts offered, in place of the one typed.
    func take(_ text: String) {
        if !typed.isEmpty {
            guard let n = Typing.undo(typed, before: proxy?.documentContextBeforeInput) else { return offers = [] }
            for _ in 0..<n { proxy?.deleteBackward() }
        }
        type(text)
    }

    func press(_ key: String) {
        proxy?.insertText(capital ? key.uppercased() : key)
        capital = false
        offers = []
        typed = ""
    }

    func delete() {
        proxy?.deleteBackward()
        offers = []
        typed = ""
    }

    /// The box was emptied (a message that was sent). Whether the text typed is
    /// still before the cursor is looked at only when another is taken: some
    /// apps say it late.
    func textChanged() {
        if !typed.isEmpty, proxy?.hasText == false {
            offers = []
            typed = ""
        }
    }

    func shift() { capital.toggle() }
    func turnLetters() {
        letters = letters == .hebrew ? .english : .hebrew
        page = letters
        capital = false
    }
    func turnNumbers() { page = page == .numbers || page == .symbols ? letters : .numbers }
    func turnSymbols() { page = page == .numbers ? .symbols : .numbers }
    func nextKeyboard() { keyboard?.advanceToNextInputMode() }
}
