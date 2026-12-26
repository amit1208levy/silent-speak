import Foundation

/// What the microphone heard while the person whispered a sentence (the
/// Recording tab's whisper option), and whether it is their whisper: good to
/// keep, with the video, for training a model that reads whispers. (Not to be
/// confused with Whisper, the transcriber.)
///
/// The aim is two models that read together in the Test tab, the lips and the
/// whisper, trained apart. So the sound is kept only when it can be trusted:
/// a recording whose sound is something else keeps its video alone, as
/// before. Everything is measured per video frame (1/25 s), on the sound as
/// kept with the recording (16 kHz mono, its first sample `offset` seconds
/// after the first frame):
/// - the whisper band (above 1.5 kHz), where a whisper is: how far its loud
///   frames rise above the room (its quietest frames);
/// - the voice band (70 to 800 Hz), where a voice has its pitch: the share of
///   the frames with sound that repeat at a pitch, as speech aloud does and a
///   whisper never does, whether the person's or someone's nearby;
/// - the mouth crops: how much the lips moved from frame to frame, and the
///   share of the frames with sound that came while they moved (a sound while
///   the mouth was still is someone else's, or the room's).
public enum Hush {
    public static let rate = 16_000
    public static let fps = 25
    /// Samples under one frame.
    public static let frameSamples = rate / fps
    /// Of the measures below: a later version may measure otherwise.
    public static let version = 1

    /// Below this, nothing was heard above the room (dB).
    public static let leastLift = 8.0
    /// From this share of voiced frames on, it was a voice, not a whisper.
    public static let mostVoiced = 0.25
    /// Below this share of the sound coming while the lips moved, the sound
    /// was not theirs.
    public static let leastWithMouth = 0.6
    /// Frames left out at the start and the end: the tap that starts or ends
    /// a recording, and the phone's vibration with it, are heard there.
    static let skipStart = 3, skipEnd = 2
    /// How near (in frames) to a movement of the lips a sound counts as said
    /// with it: the lips move a little before the sound starts and stop a
    /// little before it ends.
    static let near = 4
    /// How strongly the voice band must repeat to be a voice (1: exactly).
    static let pitched = 0.6

    public struct Measures: Codable, Equatable, Sendable {
        public var version = Hush.version
        /// Frames measured: those under the sound, the ends left out.
        public var frames: Int
        /// The room in the whisper band (its quietest tenth), in dB of full scale.
        public var room: Double
        /// How far the whisper band's loudest tenth rose above the room, in dB.
        public var lift: Double
        /// Frames with sound: above halfway (in dB) from the room to the loudest tenth.
        public var heard: Int
        /// Of those, the share that was voiced.
        public var voiced: Double
        /// Of those, the share that came while the lips moved.
        public var withMouth: Double
        /// How much more the lips moved at their most than when still, in dB.
        public var mouth: Double
        /// The correlation of the sound's loudness with the lips' movement, at
        /// the best lag (kept to study; it decides nothing yet).
        public var sync: Double
        /// That lag in frames; positive: the sound came after the movement.
        public var lag: Int
    }

    public enum Verdict: String, Codable, Sendable {
        /// A whisper, said while the mouth moved: the sound is kept.
        case whisper
        /// Nothing above the room.
        case quiet
        /// A voice: speech aloud, the person's or someone else's.
        case voiced
        /// The sound came while the mouth was still.
        case apart
    }

    public static func verdict(_ m: Measures) -> Verdict {
        if m.lift < leastLift || m.heard < 3 { return .quiet }
        if m.voiced >= mostVoiced { return .voiced }
        if m.withMouth < leastWithMouth { return .apart }
        return .whisper
    }

    /// The measures of a recording's sound against its mouth crops (one per
    /// frame, `side` x `side` grey); nil when the sound is under fewer than
    /// ten of the frames.
    public static func measure(sound: [Float], offset: Double, crops: [[UInt8]],
                               side: Int = MouthCrop.size) -> Measures? {
        let w = frameSamples
        // Frame k is over samples k * w - shift ..< (k + 1) * w - shift.
        let shift = Int((offset * Double(rate)).rounded())
        let ks = (skipStart..<max(skipStart, crops.count - skipEnd)).filter {
            $0 * w - shift >= 0 && ($0 + 1) * w - shift <= sound.count
        }
        guard ks.count >= 10, crops.allSatisfy({ $0.count == side * side }) else { return nil }
        let at = ks.map { $0 * w - shift }

        let high = Biquad.cascade([.highPass(1500), .highPass(1500)], sound)
        let voice = Biquad.cascade([.highPass(70), .lowPass(800), .lowPass(800)], sound)
        let level = at.map { rms(high, from: $0, count: w) }
        let low = at.map { rms(voice, from: $0, count: w) }

        let room = max(percentile(level, 0.1), 1e-7)
        let top = max(percentile(level, 0.9), room)
        let mid = (room * top).squareRoot()
        let heard = level.indices.filter { level[$0] > mid }
        // Voiced: repeating at a pitch, and well above the voice band's own
        // floor (a hum or a fan repeats too, but all the time).
        let lowFloor = percentile(low, 0.1)
        let voiced = heard.filter {
            low[$0] >= max(2 * lowFloor, 1e-4) && periodicity(voice, center: at[$0] + w / 2) >= pitched
        }

        // The lips: how much the middle of the crop changed from the frame before.
        let motion = smooth(ks.map { movement(crops[$0 - 1], crops[$0], side: side) })
        let still = max(percentile(motion, 0.2), 0.05)
        let moveAt = max(1.6 * still, still + 0.5 * (percentile(motion, 0.8) - still))
        let moving = motion.map { $0 > moveAt }
        let withMouth = heard.filter { i in
            (max(0, i - near)...min(ks.count - 1, i + near)).contains { moving[$0] }
        }

        let loud = smooth(level.map { min(40, max(0, 20 * log10($0 / room))) })
        let (sync, lag) = bestCorrelation(loud, motion, lags: -5...5)
        let share = { (n: Int) in heard.isEmpty ? 0 : Double(n) / Double(heard.count) }
        return Measures(frames: ks.count, room: 20 * log10(room), lift: 20 * log10(top / room),
                        heard: heard.count, voiced: share(voiced.count), withMouth: share(withMouth.count),
                        mouth: 20 * log10(max(percentile(motion, 0.9), still) / still), sync: sync, lag: lag)
    }

    // MARK: pieces

    static func rms(_ x: [Float], from a: Int, count: Int) -> Double {
        var s = 0.0
        for i in a..<(a + count) { s += Double(x[i]) * Double(x[i]) }
        return (s / Double(count)).squareRoot()
    }

    /// The value below which the share `q` of the values lies (nearest rank).
    static func percentile(_ x: [Double], _ q: Double) -> Double {
        guard !x.isEmpty else { return 0 }
        let s = x.sorted()
        return s[Int((Double(s.count - 1) * q).rounded())]
    }

    /// Each value averaged with its neighbours.
    static func smooth(_ x: [Double]) -> [Double] {
        x.indices.map { i in
            let r = max(0, i - 1)...min(x.count - 1, i + 1)
            return r.reduce(0.0) { $0 + x[$1] } / Double(r.count)
        }
    }

    /// How much the middle of a mouth crop changed from the one before, in
    /// grey levels per pixel, each with its own brightness taken away (a
    /// flickering light changes all of it at once).
    static func movement(_ a: [UInt8], _ b: [UInt8], side: Int) -> Double {
        let lo = side / 6, hi = side - side / 6
        var sa = 0.0, sb = 0.0
        for y in lo..<hi {
            for x in lo..<hi {
                sa += Double(a[y * side + x])
                sb += Double(b[y * side + x])
            }
        }
        let n = Double((hi - lo) * (hi - lo))
        let ma = sa / n, mb = sb / n
        var d = 0.0
        for y in lo..<hi {
            for x in lo..<hi { d += abs((Double(b[y * side + x]) - mb) - (Double(a[y * side + x]) - ma)) }
        }
        return d / n
    }

    /// How strongly the voice band repeats at a pitch of 70 to 400 Hz over
    /// two frames around a sample: near 1 for a voice, low for a whisper or
    /// noise. At a quarter of the rate (the band is far below its limit).
    static func periodicity(_ x: [Float], center: Int) -> Double {
        let step = 4
        let a = max(0, center - frameSamples), b = min(x.count, center + frameSamples)
        let y = stride(from: a, to: b, by: step).map { Double(x[$0]) }
        let quarter = Double(rate) / Double(step)
        let shortest = Int(quarter / 400), longest = Int(quarter / 70)
        guard y.count > 2 * longest else { return 0 }
        var best = 0.0
        for lag in shortest...longest {
            var xy = 0.0, xx = 0.0, yy = 0.0
            for j in 0..<(y.count - lag) {
                xy += y[j] * y[j + lag]
                xx += y[j] * y[j]
                yy += y[j + lag] * y[j + lag]
            }
            if xx > 0, yy > 0 { best = max(best, xy / (xx * yy).squareRoot()) }
        }
        return best
    }

    /// The best correlation of `a` with `b` shifted by each lag (a[i] with
    /// b[i - lag]), and that lag; 0 when either does not vary.
    static func bestCorrelation(_ a: [Double], _ b: [Double], lags: ClosedRange<Int>) -> (Double, Int) {
        var best = (0.0, 0)
        for lag in lags {
            let pairs = a.indices.compactMap { i -> (Double, Double)? in
                let j = i - lag
                return b.indices.contains(j) ? (a[i], b[j]) : nil
            }
            guard pairs.count >= 10 else { continue }
            let n = Double(pairs.count)
            let ma = pairs.reduce(0.0) { $0 + $1.0 } / n, mb = pairs.reduce(0.0) { $0 + $1.1 } / n
            var ab = 0.0, aa = 0.0, bb = 0.0
            for (x, y) in pairs {
                ab += (x - ma) * (y - mb)
                aa += (x - ma) * (x - ma)
                bb += (y - mb) * (y - mb)
            }
            guard aa > 0, bb > 0 else { continue }
            let r = ab / (aa * bb).squareRoot()
            if r > best.0 { best = (r, lag) }
        }
        return best
    }
}

/// A second-order filter (the audio cookbook's), at Hush's rate.
struct Biquad {
    let b0, b1, b2, a1, a2: Double

    static func highPass(_ f: Double, q: Double = 0.5.squareRoot()) -> Biquad { make(f, q, high: true) }
    static func lowPass(_ f: Double, q: Double = 0.5.squareRoot()) -> Biquad { make(f, q, high: false) }

    private static func make(_ f: Double, _ q: Double, high: Bool) -> Biquad {
        let w = 2 * Double.pi * f / Double(Hush.rate), c = cos(w), alpha = sin(w) / (2 * q)
        let a0 = 1 + alpha
        let b0 = (high ? 1 + c : 1 - c) / 2
        let b1 = high ? -(1 + c) : 1 - c
        return Biquad(b0: b0 / a0, b1: b1 / a0, b2: b0 / a0, a1: -2 * c / a0, a2: (1 - alpha) / a0)
    }

    func run(_ x: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: x.count)
        var z1 = 0.0, z2 = 0.0
        for i in x.indices {
            let v = Double(x[i])
            let y = b0 * v + z1
            z1 = b1 * v - a1 * y + z2
            z2 = b2 * v - a2 * y
            out[i] = Float(y)
        }
        return out
    }

    static func cascade(_ filters: [Biquad], _ x: [Float]) -> [Float] { filters.reduce(x) { $1.run($0) } }
}
