import LipLink
import UIKit

/// What the keyboard shows, and what its keys do.
@MainActor
final class KeysModel {
    private(set) var side = KeySide()
    private(set) var fullAccess = true
    /// This build can reach the app (LinkStore).
    private(set) var linked = true
    private(set) var globe = false
    /// The letters of the last time, as the iPhone's own keyboard opens.
    private(set) var page = KeysModel.lastLetters
    private(set) var letters = KeysModel.lastLetters
    enum Shift { case off, once, locked }
    private(set) var shift = Shift.off
    /// The person set it: it stays so until a letter is typed.
    private var shifted = false
    /// What was read last: the first was typed, and the others are offered
    /// in its place.
    private(set) var read: [String] = []
    /// The lips button was the last thing pressed: what came of it is said.
    private(set) var asked = false
    /// iOS did not let the keyboard open the app.
    private(set) var shut = false
    /// What the word being typed may become.
    private(set) var offers = Speller.Offers(typed: nil, correction: nil, others: [])

    /// Something that is shown changed.
    var changed: () -> Void = {}
    weak var keyboard: UIInputViewController?
    private var store: LinkStore?
    private var bell: Bell?
    private var clock: Timer?
    /// The text just typed for the person, as it was typed.
    private var typed = ""
    /// The text box that the clip was asked for in, and the one written in now.
    private var box: UUID?, current: UUID?
    private var typist = Typist()
    private var shiftAt = Date.distantPast
    /// A mark was typed since the page of marks was opened: a space goes back.
    private var marked = false

    private static let lettersKey = "letters"
    private static var lastLetters: Keys.Page {
        UserDefaults.standard.string(forKey: lettersKey) == Tongue.english.rawValue ? .english : .hebrew
    }
    private var tongue: Tongue { letters == .english ? .english : .hebrew }
    /// The app is told of other letters once they stay.
    private var telling: Timer?

    private var proxy: UITextDocumentProxy? { keyboard?.textDocumentProxy }
    private var before: String? { proxy?.documentContextBeforeInput }
    /// The text box written in. iOS promises one always, but has none for a
    /// moment as the keyboard comes back from another app, and asking for it
    /// plainly then ends the keyboard.
    private var boxNow: UUID? {
        proxy?.perform(#selector(getter: UITextDocumentProxy.documentIdentifier))?.takeUnretainedValue() as? UUID
    }

    // MARK: words

    private var spellers: [Keys.Page: Speller] = [:]
    private var loading: Set<Keys.Page> = []
    /// Names from the contacts, and the person's own shortcuts, as iOS gives
    /// them to keyboards; in memory, while the keyboard is up.
    private var names: [String] = []
    private var shortcuts: [String: String] = [:]

    func learn(_ words: [(String, String)]) {
        names = words.filter { $0.0.lowercased() == $0.1.lowercased() }.map(\.1)
        shortcuts = Dictionary(words.filter { $0.0.lowercased() != $0.1.lowercased() }.map { ($0.0.lowercased(), $0.1) }) { a, _ in a }
        for page in spellers.keys { for n in names { spellers[page]?.keep(n) } }
    }

    /// The list of a language, read once, aside.
    private func loadWords() {
        let page = letters
        guard spellers[page] == nil, !loading.contains(page),
              let url = Bundle.main.url(forResource: page == .hebrew ? "he_words" : "en_words", withExtension: "txt"),
              let said = Bundle.main.url(forResource: page == .hebrew ? "he" : "en", withExtension: "txt") else { return }
        loading.insert(page)
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let list = try? String(contentsOf: url, encoding: .utf8) else { return }
            let speller = Speller(script: page == .hebrew ? .hebrew : .english, list: list,
                                  sentences: (try? String(contentsOf: said, encoding: .utf8)) ?? "")
            await self?.loaded(speller, page)
        }
    }

    private func loaded(_ speller: Speller, _ page: Keys.Page) {
        spellers[page] = speller
        for n in names { spellers[page]?.keep(n) }
        refresh()
    }

    /// The box wants words, not a name for signing in, an address or a code.
    private var corrects: Bool {
        guard let proxy, proxy.autocorrectionType != .no else { return false }
        switch proxy.keyboardType ?? .default {
        case .URL, .emailAddress, .numberPad, .decimalPad, .phonePad, .asciiCapableNumberPad: return false
        default: return true
        }
    }

    private func corrected(_ word: String) -> String? {
        guard corrects else { return nil }
        return shortcuts[word.lowercased()] ?? spellers[letters]?.correction(word)
    }

    /// What stands in the bar, and the shift key, by what is before the cursor.
    private func refresh() {
        let text = before, word = Typist.word(before: text)
        if let from = typist.undoes(before: text) {
            let last = Typist.last(before: text)
            offers = .init(typed: from, correction: nil, others: last.map { Array((spellers[letters]?.next(after: $0) ?? []).prefix(2)) } ?? [])
        } else if word.isEmpty {
            offers = .init(typed: nil, correction: nil, others: corrects ? Typist.last(before: text).flatMap { spellers[letters]?.next(after: $0) } ?? [] : [])
        } else {
            offers = spellers[letters]?.offers(word, corrects: corrects) ?? .init(typed: nil, correction: nil, others: [])
            if corrects, let long = shortcuts[word.lowercased()] { offers = .init(typed: word, correction: long, others: offers.others.filter { $0 != long }) }
        }
        if shift != .locked, !shifted { shift = letters == .english && Typist.capital(before: text, capitals) ? .once : .off }
        changed()
    }

    private var capitals: Typist.Capitals {
        switch proxy?.autocapitalizationType ?? .sentences {
        case .none: .none
        case .words: .words
        case .allCharacters: .all
        default: .sentences
        }
    }

    // MARK: the app

    func appear(fullAccess: Bool, globe: Bool) {
        self.fullAccess = fullAccess
        self.globe = globe
        keyboard?.primaryLanguage = letters == .hebrew ? "he" : "en-US"
        defer { textChanged() }
        guard fullAccess, bell == nil else { return }
        store = LinkStore()
        linked = store != nil
        guard let store else { return }
        side = KeySide(tongue: tongue)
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
        telling?.invalidate()
        telling = nil
        bell = nil
        store = nil
        forgetReading()
        typist = Typist()
        names = []
        shortcuts = [:]
    }

    private func forgetReading() {
        read = []
        typed = ""
        asked = false
        shut = false
    }

    func tapLips() {
        forgetReading()
        asked = true
        guard fullAccess, linked else { return changed() }
        tellLetters(ask: false)
        guard side.show != .away else { return openApp() }
        let ask = side.tap(now: Date())
        if ask.what == .start { box = boxNow }
        send(ask)
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        changed()
    }

    /// The mode is off: the app comes up for a moment and opens its window.
    private func openApp() {
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        changed()
        guard let link = LinkStore.link, let app = keyboard?.application else { return cannotOpen() }
        send(side.opening(now: Date()))
        app.open(link, options: [:]) { [weak self] opened in
            // On whatever thread iOS calls back.
            DispatchQueue.main.async { if !opened { self?.cannotOpen() } }
        }
    }

    private func cannotOpen() {
        shut = true
        changed()
    }

    private func send(_ ask: Ask) { store?.write(Link.data(ask), as: .ask) }

    private func hear() {
        guard let s = store?.read(.session).flatMap(Link.session) else { return }
        defer { changed() }
        guard let (clip, texts) = side.heard(s, now: Date()) else {
            // The button was pressed, and the camera comes on only with the app in front.
            if side.reopens, asked { openApp() }
            return
        }
        send(side.done(clip, typed: true, now: Date()))
        // Another box than the one it was said for: offered, not typed.
        read = texts
        if let first = texts.first, let box, box == boxNow { type(first) }
    }

    private func tick() {
        let was = side.show
        var now = side
        now.tick(now: Date())
        guard now.show != was else { return }
        side = now
        // The app was closed with a text still there.
        if now.show == .away { store?.delete(.session) }
        // The button was pressed before it was known that the app is not there.
        if now.show == .away, was == .waiting, asked { return openApp() }
        changed()
    }

    // MARK: typing

    private func type(_ text: String) {
        typist.forget()
        typed = Typing.insertion(text, after: before)
        proxy?.insertText(typed)
        refresh()
    }

    /// Takes one of the texts that were read, in place of the one typed.
    func takeRead(_ text: String) {
        click()
        if !typed.isEmpty {
            guard let n = Typing.undo(typed, before: before) else {
                forgetReading()
                return changed()
            }
            for _ in 0..<n { proxy?.deleteBackward() }
        }
        type(text)
    }

    /// Takes a word from the bar.
    func take(_ word: String) {
        click()
        // As it was typed: it is not to be corrected again.
        if offers.typed == word { spellers[letters]?.keep(word) }
        make(typist.take(word, before: before, now: Date()))
    }

    private func make(_ edit: Typist.Edit) {
        shifted = false
        for _ in 0..<edit.delete { proxy?.deleteBackward() }
        if !edit.insert.isEmpty { proxy?.insertText(edit.insert) }
        forgetReading()
        refresh()
    }

    func press(_ key: String) {
        let text = shift != .off && page == .english ? key.uppercased() : key
        make(typist.press(text, before: before, corrected: corrected))
        if page != letters {
            marked = true
            // After an apostrophe comes a letter.
            if key == "'" || key == "׳" { turn(to: letters) }
        }
    }

    func space() {
        make(typist.space(before: before, now: Date(), corrected: corrected))
        if page != letters, marked { turn(to: letters) }
    }

    func enter() { make(typist.newline(before: before, corrected: corrected)) }

    func delete(words: Bool) {
        typist.delete()
        for _ in 0..<Typist.deletes(before: before, words: words) { proxy?.deleteBackward() }
        forgetReading()
        refresh()
    }

    func move(_ letters: Int) {
        typist.forget()
        proxy?.adjustTextPosition(byCharacterOffset: letters)
    }

    /// The text, or the cursor in it, was changed. Whether the text typed is
    /// still before the cursor is looked at only when another is taken: some
    /// apps say it late.
    func textChanged() {
        if !typed.isEmpty, proxy?.hasText == false { forgetReading() }
        if let id = boxNow, id != current {
            current = id
            typist.forget()
            shift = .off
            shifted = false
            if [.numberPad, .decimalPad, .numbersAndPunctuation, .phonePad, .asciiCapableNumberPad].contains(proxy?.keyboardType ?? .default) {
                turn(to: .numbers)
            } else if [.URL, .emailAddress, .asciiCapable].contains(proxy?.keyboardType ?? .default), letters == .hebrew {
                letters = .english
                turn(to: .english)
            } else if page != letters {
                turn(to: letters)
            }
        }
        loadWords()
        refresh()
    }

    // MARK: pages

    private func turn(to page: Keys.Page) {
        if page == letters || self.page == letters { marked = false }
        self.page = page
        refresh()
    }

    /// One tap for a capital, two for all.
    func tapShift() {
        let now = Date()
        switch shift {
        case .off: shift = .once
        case .once: shift = now.timeIntervalSince(shiftAt) < 0.35 ? .locked : .off
        case .locked: shift = .off
        }
        shiftAt = now
        shifted = true
        changed()
    }

    func turnLetters() {
        letters = letters == .hebrew ? .english : .hebrew
        shift = .off
        shifted = false
        keyboard?.primaryLanguage = letters == .hebrew ? "he" : "en-US"
        UserDefaults.standard.set(tongue.rawValue, forKey: Self.lettersKey)
        telling?.invalidate()
        telling = Timer.scheduledTimer(withTimeInterval: 0.7, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated { self?.tellLetters(ask: true) }
        }
        loadWords()
        turn(to: letters)
    }

    /// Whoever reads in the app goes by the letters here: it is told of others
    /// ahead (`ask`), to have the model ready, or with what is asked next.
    private func tellLetters(ask: Bool) {
        telling?.invalidate()
        telling = nil
        if let hello = side.turned(to: tongue, now: Date()), ask { send(hello) }
        changed()
    }

    func turnNumbers() { turn(to: page == letters ? .numbers : letters) }
    func turnSymbols() { turn(to: page == .numbers ? .symbols : .numbers) }
    func nextKeyboard() { keyboard?.advanceToNextInputMode() }
    func click() { UIDevice.current.playInputClick() }

    /// What the key that ends the line does, in the words of the letters shown.
    var enterTitle: String? {
        let he = letters == .hebrew
        switch proxy?.returnKeyType ?? .default {
        case .go: return he ? "עבור" : "go"
        case .google, .yahoo, .search: return he ? "חפש" : "search"
        case .join: return he ? "הצטרף" : "join"
        case .next: return he ? "הבא" : "next"
        case .route: return he ? "מסלול" : "route"
        case .send: return he ? "שלח" : "send"
        case .done: return he ? "סיום" : "done"
        case .continue: return he ? "המשך" : "continue"
        default: return nil
        }
    }
    /// It waits for a text, where the box says so.
    var enterWaits: Bool { proxy?.enablesReturnKeyAutomatically == true && proxy?.hasText == false }
}

private extension UIResponder {
    /// The process's application, up the chain: there is no other way to open
    /// the app from its keyboard, and iOS may one day refuse this one.
    var application: UIApplication? {
        sequence(first: self, next: \.next).lazy.compactMap { $0 as? UIApplication }.first
    }
}
