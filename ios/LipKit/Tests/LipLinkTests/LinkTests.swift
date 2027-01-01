import Foundation
import Testing
@testable import LipLink

/// The keyboard and the app, with nothing between them but the written items.
struct LinkTests {
    /// Both sides, and a clock.
    struct Pair {
        var app = AppSide(), key = KeySide(), now = Date(timeIntervalSince1970: 1_000_000)
        var acts: [AppSide.Act] = [], typed: [[String]] = []

        mutating func send(_ ask: Ask) {
            now += 0.01
            guard let act = app.take(Link.ask(Link.data(ask)!)!, now: now) else { return }
            acts.append(act)
            tell()
        }
        mutating func tell() {
            now += 0.01
            if let got = key.heard(Link.session(Link.data(app.session(now: now))!)!, now: now) {
                typed.append(got.texts)
                send(key.done(got.clip, typed: true, now: now))
            }
        }
        mutating func tap() { now += 1; send(key.tap(now: now)) }
        static func on() -> Pair {
            var p = Pair()
            p.app.ready()
            p.send(p.key.hello(now: p.now))
            return p
        }
    }

    @Test func aClipIsTypedOnceAndDeleted() {
        var p = Pair.on()
        #expect(p.key.show == .ready)
        p.tap()
        #expect(p.key.show == .waiting && p.acts.last == .begin)
        p.app.began(); p.tell()
        #expect(p.key.show == .recording)
        p.tap()
        #expect(p.key.show == .reading && p.acts.last == .end)
        p.app.read(["שלום לך", "שלום לכם"], p.app.clip, now: p.now); p.tell()
        #expect(p.typed == [["שלום לך", "שלום לכם"]] && p.key.show == .ready)
        #expect(p.app.session(now: p.now).texts.isEmpty && p.app.clip == nil)
        p.tell()
        #expect(p.typed.count == 1)
    }

    /// The app opens its window only for what its keyboard has just left.
    @Test func theKeyboardOpensTheWindow() {
        let key = KeySide(), now = Date(timeIntervalSince1970: 1_000_000)
        let left = Link.data(key.opening(now: now))
        #expect(Link.opens(left, now: now + 8) != nil)
        #expect(Link.opens(left, now: now + 60) == nil && Link.opens(left, now: now - 60) == nil)
        #expect(Link.opens(nil, now: now) == nil && Link.opens(Data("{}".utf8), now: now) == nil)
        #expect(Link.opens(Link.data(KeySide(tongue: .english).opening(now: now)), now: now)?.tongue == .english)
        var other = KeySide()
        #expect(Link.opens(Link.data(other.hello(now: now)), now: now) == nil)
        #expect(Link.opens(Link.data(other.tap(now: now)), now: now) == nil)
        // An app whose mode is on after all only says where it is.
        var app = AppSide()
        app.ready()
        let act = app.take(key.opening(now: now), now: now)
        #expect(act == .tell && app.phase == .ready)
    }

    @Test func anAppThatIsNotThere() {
        var key = KeySide()
        let now = Date(timeIntervalSince1970: 1_000_000)
        let ask = key.hello(now: now)
        // What the app wrote long ago is not an answer.
        let old = key.heard(Session(phase: .ready, at: now - 100), now: now)
        #expect(old == nil)
        #expect(key.show == .checking)
        key.tick(now: now + 1)
        #expect(key.show == .checking)
        key.tick(now: now + 3)
        #expect(key.show == .away)
        // Nor does the app do what was asked long ago, or twice.
        var app = AppSide()
        app.ready()
        let start = Ask(.start, UUID(), at: now)
        let acts = [app.take(ask, now: now + 60), app.take(start, now: now), app.take(start, now: now)]
        #expect(acts == [nil, .begin, nil])
    }

    @Test func turnedOffOrStillLoading() {
        var p = Pair()
        p.tap()
        #expect(p.key.show == .loading && p.acts == [.tell])
        p.app.ready(); p.tell()
        #expect(p.key.show == .ready)
        p.app.off(); p.tell()
        #expect(p.key.show == .away)
        p.tap()
        #expect(p.key.show == .away && p.acts.last == .tell)
    }

    /// Who reads goes by the keyboard's letters.
    @Test func theLettersChooseWhoReads() {
        var p = Pair()
        p.app = AppSide(tongue: .hebrew)
        p.key = KeySide(tongue: .hebrew)
        p.app.ready()
        p.send(p.key.hello(now: p.now))
        let same = p.app.turns()
        #expect(same == nil && p.key.show == .ready)
        // The letters change: its model is loaded before anything is said.
        p.now += 1
        let told = p.key.turned(to: .english, now: p.now), again = p.key.turned(to: .english, now: p.now)
        #expect(again == nil)
        p.send(told!)
        let turned = p.app.turns(), twice = p.app.turns()
        #expect(turned == .english && twice == nil && p.app.phase == .loading)
        p.app.ready(); p.tell()
        #expect(p.key.show == .ready && p.app.tongue == .english)
        // In the middle of a clip the letters change nothing of it.
        p.tap(); p.app.began(); p.tell()
        let quiet = p.key.turned(to: .hebrew, now: p.now)
        #expect(quiet == nil)
        p.tap()
        #expect(p.app.phase == .reading)
        p.app.read(["hello"], p.app.clip, now: p.now)
        let early = p.app.turns()                             // not before it is typed
        #expect(early == nil)
        p.tell()
        #expect(p.typed == [["hello"]])
        let after = p.app.turns()
        #expect(after == .hebrew)
    }

    @Test func aClipInAnotherLanguageWaitsForItsModel() {
        var p = Pair()
        p.app = AppSide(tongue: .hebrew)
        p.app.ready()
        p.key = KeySide(tongue: .english)
        p.tap()
        #expect(p.acts == [.tell] && p.key.show == .loading)
        p.app.ready()                                         // the other's model is not enough
        #expect(p.app.phase == .loading)
        let turned = p.app.turns()
        p.app.ready(); p.tell()
        #expect(turned == .english && p.key.show == .ready)
        p.tap()
        #expect(p.acts.last == .begin)
    }

    @Test func aLanguageThatNothingReads() {
        var p = Pair()
        p.app = AppSide(tongue: .hebrew, unread: [.english])
        p.key = KeySide(tongue: .english)
        p.app.ready()
        p.tap()
        let turned = p.app.turns()
        #expect(turned == nil && p.key.problem == .noReader && p.key.show == .ready)
    }

    /// The camera rested and iOS would not turn it on again behind another app.
    @Test func aCameraThatDoesNotWake() {
        var p = Pair.on()
        p.tap()
        p.app.gone(); p.tell()
        #expect(p.key.show == .away && p.key.reopens && p.key.open == nil)
        // Closed by the person: nothing opens by itself.
        p = Pair.on()
        p.tap()
        p.app.off(); p.tell()
        #expect(p.key.show == .away && !p.key.reopens)
    }

    @Test func aStopBeforeTheMouthIsSeen() {
        var p = Pair.on()
        p.tap()
        let clip = p.app.clip!
        p.send(Ask(.stop, clip, at: p.now))
        #expect(p.acts.last == .drop && p.key.problem == .noMouth && p.key.show == .ready)
    }

    @Test func whatWasLetGoIsNotTyped() {
        var p = Pair.on()
        p.tap(); p.app.began(); p.tell(); p.tap()
        let old = p.app.clip
        p.tap()                                               // while it is read
        #expect(p.key.show == .ready && p.app.phase == .ready)
        p.app.read(["לא"], old, now: p.now); p.tell()
        #expect(p.typed.isEmpty)
        // A new clip takes the place of one that another keyboard left open.
        p.send(Ask(.start, UUID(), at: p.now)); p.app.began()
        p.tap()
        #expect(p.acts.last == .begin && p.app.phase == .waiting && p.key.show == .waiting)
    }

    @Test func anotherKeyboardsClip() {
        var p = Pair.on()
        p.send(Ask(.start, UUID(), at: p.now)); p.app.began(); _ = p.app.ended()
        p.app.read(["סוד"], p.app.clip, now: p.now); p.tell()
        #expect(p.typed.isEmpty)
        let gone = [30, 61].map { p.app.expire(now: p.now + $0) }
        #expect(gone == [false, true])
        #expect(p.app.session(now: p.now).texts.isEmpty)
    }

    @Test func problems() {
        var p = Pair.on()
        p.tap(); p.app.began(); p.app.fail(.noCamera); p.tell()
        #expect(p.key.problem == .noCamera && p.key.show == .ready)
        p.tap()
        #expect(p.key.problem == nil)
        p.app.began()
        let ended = p.app.ended()
        #expect(ended)
        p.app.read(["  \n"], p.app.clip, now: p.now); p.tell()
        #expect(p.key.problem == .notRead && p.typed.isEmpty)
        p.app.fail(.noCamera)                                 // no clip: nothing to fail
        #expect(p.app.session(now: p.now).problem == .notRead)
        p.tap(); p.app.began(); p.tell(); p.tap()
        p.key.tick(now: p.now + 60)
        #expect(p.key.show == .reading)
        p.key.tick(now: p.now + 200)
        #expect(p.key.show == .away)
    }

    @Test func whatIsWrittenIsNotTrusted() {
        #expect(Link.session(Data(repeating: 0x20, count: 9000)) == nil)
        #expect(Link.session(Data("{}".utf8)) == nil && Link.ask(Data("[1]".utf8)) == nil)
        let s = Session(phase: .ready, texts: ["א\nב\u{7}ג", "א ב ג", "", String(repeating: "ד", count: 900), "1", "2", "3"], at: Date())
        let back = Link.session(Link.data(s)!)!
        #expect(back.texts.count == 4 && back.texts[0] == "א ב ג" && back.texts[1].count == 300)
    }

    @Test func typing() {
        #expect(Typing.insertion("מה נשמע", after: nil) == "מה נשמע ")
        #expect(Typing.insertion("מה נשמע", after: "היי") == " מה נשמע ")
        #expect(Typing.insertion("מה נשמע", after: "היי ") == "מה נשמע ")
        #expect(Typing.insertion("מה נשמע", after: "(") == "מה נשמע ")
        #expect(Typing.undo("שלום ", before: "אז שלום ") == 5)
        #expect(Typing.undo("שלום ", before: "אז שלום, ") == nil && Typing.undo("שלום ", before: nil) == nil)
    }

    @Test func everyLetterHasAKey() {
        let hebrew = Keys.rows(.hebrew).joined().map { $0 }
        #expect(Set(hebrew) == Set("אבגדהוזחטיךכלםמןנסעףפץצקרשת".map(String.init)) && hebrew.count == 27)
        #expect(Set(Keys.rows(.english).joined()).count == 26)
        #expect(Set((Keys.rows(.numbers) + Keys.rows(.symbols)).joined()).isSuperset(of: "0123456789.,?!".map(String.init)))
    }
}
