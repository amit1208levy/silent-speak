import Foundation

/// Cuts a long stretch of speech, as it is heard, into pieces of a sentence
/// or so: at the pauses between them, and never longer than `maxSeconds`
/// (the reading model takes at most 500 frames, 20 s at 25 frames a second).
/// It sees only the loudness of the sound, in windows of `window` seconds;
/// the camera keeps the frames of the piece still open and hands each closed
/// piece over with its stretch of sound.
public struct SpeechCuts: Sendable {
    public struct Piece: Equatable, Sendable {
        /// Seconds on the capture clock.
        public let start: Double
        public let end: Double
        public var seconds: Double { end - start }
    }

    public static let window = 0.02

    /// A pause at least this long ends a piece.
    public var pause = 0.6
    /// Kept before the first sound and after the last, for the lips that move
    /// a little earlier and later than the voice.
    public var margin = 0.3
    /// Less speech than this in a piece: a cough or a click, left out.
    public var minSpeech = 0.4
    /// Longest piece.
    public var maxSeconds = 19.9
    /// Quietest level that counts as speech (RMS, samples in -1...1), whatever
    /// the room.
    public var minLevel: Float = 0.005

    /// The room's own noise: follows the quietest window down at once and
    /// creeps up slowly (0.1% a window, doubling in about 14 s), so that a fan
    /// switched on is learnt but a long sentence is not taken for noise.
    private var floor: Float?
    /// Where the next window begins (nil before the first).
    private var next: Double?
    /// The piece being heard: where it starts, the last loud window's end,
    /// how much of it was loud, and each window's start and loudness.
    private var openAt: Double?
    private var lastLoud = 0.0
    private var spoken = 0.0
    private var windows: [(t: Double, loud: Bool)] = []
    /// No piece starts before the last one ended, or before the sound began.
    private var lastEnd = -Double.infinity
    private var closed: [Piece] = []

    public init() {}

    /// Where a piece is open, from when (the frames from then on are needed).
    public var openSince: Double? { openAt }
    /// Up to when the sound has been heard.
    public var heardUntil: Double? { next }

    /// The loudness (RMS) of consecutive windows, the first starting at `start`.
    public mutating func hear(_ levels: [Float], from start: Double) {
        var t = start
        for level in levels {
            hear(level, at: t)
            t += Self.window
        }
    }

    /// The pieces closed since the last call.
    public mutating func take() -> [Piece] {
        defer { closed = [] }
        return closed
    }

    /// The end: the open piece, if it has enough speech.
    public mutating func finish() -> Piece? {
        defer { reset() }
        guard let openAt, spoken >= minSpeech, let next else { return nil }
        return Piece(start: openAt, end: min(lastLoud + margin, next))
    }

    /// The level above which a window counts as speech: well above the
    /// room's noise.
    public var threshold: Float {
        max(minLevel, 3 * (floor ?? .infinity))
    }

    private mutating func hear(_ level: Float, at t: Double) {
        let loud = floor != nil && level > threshold
        // Started mid-word: the first window may be speech, not the room.
        floor = floor.map { level < $0 ? level : $0 * 1.001 } ?? min(level, 2 * minLevel)
        if next == nil { lastEnd = t }
        next = t + Self.window
        if openAt == nil {
            guard loud else { return }
            openAt = max(t - margin, lastEnd)
            spoken = 0
            windows = []
        }
        windows.append((t, loud))
        if loud {
            lastLoud = t + Self.window
            spoken += Self.window
        }
        guard let start = openAt else { return }
        if !loud, t + Self.window - lastLoud >= pause {
            close(at: lastLoud + margin)
        } else if t + Self.window - start >= maxSeconds {
            close(at: bestCut(after: start))
        }
    }

    /// Where to end a piece that grew too long: in the middle of its latest
    /// pause (a quarter of a second or more) at least two seconds in, else at
    /// the limit.
    private func bestCut(after start: Double) -> Double {
        var runStart: Double?
        var best: Double?
        for w in windows {
            if !w.loud {
                if runStart == nil { runStart = w.t }
            } else if let r = runStart {
                let mid = (r + w.t) / 2
                if w.t - r >= 0.25, mid - start >= 2 { best = mid }
                runStart = nil
            }
        }
        return best ?? start + maxSeconds
    }

    /// Ends the open piece at `end`; what was heard after it opens the next.
    private mutating func close(at end: Double) {
        guard let start = openAt else { return }
        let inPiece = windows.filter { $0.t + Self.window <= end }
        let speech = Double(inPiece.filter(\.loud).count) * Self.window
        if speech >= minSpeech { closed.append(Piece(start: start, end: end)) }
        lastEnd = end
        let rest = windows.filter { $0.t >= end }
        openAt = nil
        windows = []
        spoken = 0
        if let firstLoud = rest.first(where: \.loud) {
            openAt = max(firstLoud.t - margin, end)
            windows = rest.filter { $0.t >= openAt! }
            spoken = Double(windows.filter(\.loud).count) * Self.window
            lastLoud = (windows.last(where: \.loud)?.t ?? firstLoud.t) + Self.window
        }
    }

    private mutating func reset() {
        openAt = nil
        windows = []
        spoken = 0
        lastLoud = 0
        lastEnd = -Double.infinity
        closed = []
        next = nil
        floor = nil
    }
}
