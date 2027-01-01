import Foundation

// What the keyboard and the app tell each other. A keyboard may not use the
// camera, so the app reads the lips, in its floating window, and the keyboard
// types what it read. Each side writes one small item that the other reads
// (LinkStore in the app), and nothing in it is trusted: it is checked for its
// size, its age and whom it is about before anything is done with it.
// Without MLX, since iOS gives a keyboard little memory.

/// The language of the keyboard's letters, and so of what is said to it.
public enum Tongue: String, Codable, Sendable {
    case hebrew = "he", english = "en"
}

/// What the keyboard asks of the app.
public struct Ask: Codable, Equatable, Sendable {
    public enum What: String, Codable, Sendable {
        /// Is the keyboard mode on? And these are the letters now: whoever
        /// reads their language is loaded.
        case hello
        /// Record a clip, as soon as the mouth is seen well.
        case start
        /// The clip is over: read it.
        case stop
        /// Never mind that clip.
        case cancel
        /// Its text was typed, and may be deleted.
        case taken
        /// The person pressed the button with the mode off: open the window.
        /// The app is opened with it, and looks for this (Link.opens).
        case open
    }
    public let what: What
    /// The clip it is about; made anew by each start.
    public let clip: UUID
    public let at: Date
    public let tongue: Tongue?

    public init(_ what: What, _ clip: UUID, at: Date, tongue: Tongue? = nil) {
        self.what = what
        self.clip = clip
        self.at = at
        self.tongue = tongue
    }
}

/// Where the app is, and what it read.
public struct Session: Codable, Equatable, Sendable {
    public enum Phase: String, Codable, Sendable { case off, loading, ready, waiting, recording, reading }
    public enum Problem: String, Codable, Sendable {
        /// The mouth was not seen well.
        case noMouth
        case tooShort
        case notRead
        /// Another app took the camera, or iOS stopped it. With the phase off:
        /// it can be turned on again only with the app in front.
        case noCamera
        /// Nothing reads the keyboard's language.
        case noReader
    }
    public var phase: Phase
    /// The clip that the phase, the texts or the problem are about.
    public var clip: UUID?
    /// What was read, the likeliest first.
    public var texts: [String] = []
    public var problem: Problem?
    /// The last ask that the app has dealt with.
    public var after: Ask?
    public var at: Date

    public init(phase: Phase, clip: UUID? = nil, texts: [String] = [], problem: Problem? = nil, after: Ask? = nil, at: Date) {
        self.phase = phase
        self.clip = clip
        self.texts = texts
        self.problem = problem
        self.after = after
        self.at = at
    }
}

/// The items as they are written, and read back with care.
public enum Link {
    static let mostBytes = 8192, mostTexts = 4, longest = 300

    public static func data(_ ask: Ask) -> Data? { try? JSONEncoder().encode(ask) }
    public static func data(_ session: Session) -> Data? { try? JSONEncoder().encode(session) }

    public static func ask(_ data: Data) -> Ask? {
        guard data.count <= mostBytes else { return nil }
        return try? JSONDecoder().decode(Ask.self, from: data)
    }

    public static func session(_ data: Data) -> Session? {
        guard data.count <= mostBytes, var s = try? JSONDecoder().decode(Session.self, from: data) else { return nil }
        s.texts = clean(s.texts)
        return s
    }

    /// How long the app may take to come up after the keyboard opened it.
    static let opening = 20.0

    /// What the keyboard left, if it is that it has just opened the app for
    /// the window. Any app can open this one by its link, so a link alone
    /// turns no camera on.
    public static func opens(_ data: Data?, now: Date) -> Ask? {
        guard let ask = data.flatMap(ask), ask.what == .open else { return nil }
        return abs(now.timeIntervalSince(ask.at)) < opening ? ask : nil
    }

    /// Texts fit to be typed: a line each, no control characters, none twice.
    public static func clean(_ texts: [String]) -> [String] {
        var seen = Set<String>()
        return Array(texts.prefix(20).map { text in
            let plain = String(String.UnicodeScalarView(text.unicodeScalars.map {
                CharacterSet.controlCharacters.contains($0) || CharacterSet.newlines.contains($0) ? " " : $0
            }))
            return String(plain.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(longest))
        }.filter { !$0.isEmpty && seen.insert($0).inserted }.prefix(mostTexts))
    }
}

/// The app's side: what each ask means where it is now.
public struct AppSide: Sendable {
    /// What is to be done about an ask; the keyboard is told the session after each.
    public enum Act: Equatable, Sendable {
        /// Drop what was being recorded, if anything was, and start a clip.
        case begin
        /// Stop recording and read the clip.
        case end
        /// Stop recording, and read nothing.
        case drop
        case tell
    }
    /// An ask older than this is not for now.
    static let fresh = 5.0
    /// How long a text waits to be typed before it is deleted.
    static let keep = 60.0

    public private(set) var phase = Session.Phase.loading
    public private(set) var clip: UUID?
    private var texts: [String] = []
    private var problem: Session.Problem?
    private var readAt: Date?
    private var last: Ask?
    /// The language that is read, and that of the keyboard's letters now.
    public private(set) var tongue: Tongue?
    private var wanted: Tongue?
    /// Languages that nothing reads.
    private let unread: Set<Tongue>
    /// A clip was asked for in another language than is read.
    private var mustTurn = false

    public init(tongue: Tongue? = nil, unread: Set<Tongue> = []) {
        self.tongue = tongue
        self.unread = unread
    }

    public func session(now: Date) -> Session {
        Session(phase: phase, clip: clip, texts: texts, problem: problem, after: last, at: now)
    }

    public mutating func take(_ ask: Ask, now: Date) -> Act? {
        // The same ask is heard more than once, and others may ring the bell.
        guard abs(now.timeIntervalSince(ask.at)) < Self.fresh, ask != last else { return nil }
        last = ask
        if let t = ask.tongue { wanted = t }
        switch ask.what {
        case .hello, .open:
            return .tell
        case .start:
            guard phase != .off, phase != .loading else { return .tell }
            if let wanted, wanted != tongue {
                // Not read by another language's model.
                let busy = phase == .waiting || phase == .recording
                if unread.contains(wanted) {
                    settle(.ready, ask.clip, problem: .noReader)
                } else {
                    settle(.loading, nil)
                    mustTurn = true
                }
                return busy ? .drop : .tell
            }
            settle(.waiting, ask.clip)
            return .begin
        case .stop:
            guard ask.clip == clip else { return .tell }
            if phase == .waiting {
                settle(.ready, clip, problem: .noMouth)
                return .drop
            }
            guard phase == .recording else { return .tell }
            settle(.reading, clip)
            return .end
        case .cancel, .taken:
            guard ask.clip == clip else { return .tell }
            let busy = phase == .waiting || phase == .recording
            if phase != .off, phase != .loading { settle(.ready, nil) }
            return busy ? .drop : .tell
        }
    }

    /// A model is in memory and the camera runs.
    public mutating func ready() { if phase == .loading, !mustTurn { settle(.ready, nil) } }

    /// The language whose model is to be loaded now, if the keyboard's letters
    /// are of another than is read: said once, and not in the middle of a clip.
    public mutating func turns() -> Tongue? {
        guard let wanted, wanted != tongue, !unread.contains(wanted),
              mustTurn || phase == .ready && texts.isEmpty else { return nil }
        tongue = wanted
        mustTurn = false
        settle(.loading, nil)
        return wanted
    }

    /// The clip has begun.
    public mutating func began() { if phase == .waiting { settle(.recording, clip) } }
    /// It reached its longest: it is over, as after a stop. False when there is none.
    public mutating func ended() -> Bool {
        guard phase == .recording else { return false }
        settle(.reading, clip)
        return true
    }

    /// What was read in a clip; none is a problem. Nothing for a clip that is
    /// no longer waited for.
    public mutating func read(_ texts: [String], _ clip: UUID?, now: Date) {
        guard phase == .reading, clip == self.clip else { return }
        let texts = Link.clean(texts)
        settle(.ready, clip, problem: texts.isEmpty ? .notRead : nil)
        self.texts = texts
        readAt = now
    }

    /// The clip there is, if there is one, comes to nothing.
    public mutating func fail(_ problem: Session.Problem) {
        guard phase == .waiting || phase == .recording || phase == .reading else { return }
        settle(.ready, clip, problem: problem)
    }

    /// Deletes a text that nobody typed. True when there was one.
    public mutating func expire(now: Date) -> Bool {
        guard let readAt, now.timeIntervalSince(readAt) > Self.keep else { return false }
        settle(phase, nil)
        return true
    }

    public mutating func off() { settle(.off, nil) }

    /// Off in the middle of a clip that was asked for, since the camera did not
    /// come on: the keyboard opens the app again for it.
    public mutating func gone() { settle(.off, clip, problem: .noCamera) }

    private mutating func settle(_ phase: Session.Phase, _ clip: UUID?, problem: Session.Problem? = nil) {
        self.phase = phase
        self.clip = clip
        self.problem = problem
        texts = []
        readAt = nil
    }
}

/// The keyboard's side: what its button does and shows.
public struct KeySide: Sendable {
    /// The app answers at once when its keyboard mode is on.
    static let patience = 2.0
    /// A clip is not read for longer than this: the app is gone.
    static let longestReading = 120.0

    public enum Show: Equatable, Sendable { case checking, away, loading, ready, waiting, recording, reading }
    public private(set) var show = Show.checking
    public private(set) var problem: Session.Problem?
    /// The clip that this keyboard asked for.
    private var clip: UUID?
    /// What the app has not answered yet.
    private var asked: Ask?
    private var readingSince: Date?
    /// The language of the letters now; the app is told with whatever is asked.
    public private(set) var tongue: Tongue?
    /// The app went off over a clip that was asked for here (AppSide.gone).
    public private(set) var reopens = false

    public init(tongue: Tongue? = nil) { self.tongue = tongue }

    public mutating func hello(now: Date) -> Ask { ask(.hello, UUID(), now) }

    /// The letters are of another language. The app is told at once, to have
    /// its model ready, but for a clip that is going on.
    public mutating func turned(to tongue: Tongue, now: Date) -> Ask? {
        guard tongue != self.tongue else { return nil }
        self.tongue = tongue
        return show == .ready || show == .loading || show == .checking ? hello(now: now) : nil
    }

    /// The button: start, then stop; a clip that is being read is let go of.
    public mutating func tap(now: Date) -> Ask {
        problem = nil
        switch show {
        case .checking, .away, .loading, .ready:
            let new = UUID()
            clip = new
            show = .waiting
            return ask(.start, new, now)
        case .recording:
            show = .reading
            readingSince = now
            return ask(.stop, clip ?? UUID(), now)
        case .waiting, .reading:
            let old = clip ?? UUID()
            clip = nil
            show = .ready
            readingSince = nil
            return ask(.cancel, old, now)
        }
    }

    /// The app is about to be opened for its window. It answers nothing until
    /// the window is up, so nothing is waited for.
    public func opening(now: Date) -> Ask { Ask(.open, UUID(), at: now, tongue: tongue) }

    /// The text of a clip was typed, or the keyboard went away with one open.
    public mutating func done(_ clip: UUID, typed: Bool, now: Date) -> Ask {
        if self.clip == clip { self.clip = nil }
        return ask(typed ? .taken : .cancel, clip, now)
    }

    /// The clip that is open, if one is.
    public var open: UUID? { clip }

    /// What the app says. Returns the texts to type, once, when they are of
    /// the clip that this keyboard asked for.
    public mutating func heard(_ s: Session, now: Date) -> (clip: UUID, texts: [String])? {
        // Written before the app got to the last ask: not the answer to it.
        if let asked, s.after != asked { return nil }
        asked = nil
        let mine = clip != nil && s.clip == clip
        reopens = mine && s.phase == .off && s.problem == .noCamera
        if !mine || s.phase == .off { clip = nil }
        switch s.phase {
        case .off: show = .away
        case .loading: show = .loading
        case .ready: show = .ready
        case .waiting: show = mine ? .waiting : .ready
        case .recording: show = mine ? .recording : .ready
        case .reading: show = mine ? .reading : .ready
        }
        readingSince = show == .reading ? readingSince ?? now : nil
        guard mine, s.phase == .ready, let id = clip else { return nil }
        clip = nil
        problem = s.problem
        return s.texts.isEmpty ? nil : (id, s.texts)
    }

    /// Called now and then: an app that does not answer is not there.
    public mutating func tick(now: Date) {
        let silent = asked.map { now.timeIntervalSince($0.at) > Self.patience } ?? false
        let stuck = readingSince.map { now.timeIntervalSince($0) > Self.longestReading } ?? false
        guard silent || stuck else { return }
        asked = nil
        clip = nil
        readingSince = nil
        show = .away
    }

    private mutating func ask(_ what: Ask.What, _ clip: UUID, _ now: Date) -> Ask {
        let a = Ask(what, clip, at: now, tongue: tongue)
        asked = a
        return a
    }
}
