import Foundation
import Testing
@testable import LipKit

/// Recordings made up here: a room, a whisper (noise in time with the lips),
/// a voice (a pitch and its harmonics), and lips that open and close four
/// times a second, or stay still.
@Suite struct HushTests {
    static let frames = 100
    static let side = MouthCrop.size

    /// Numbers that look random, the same on every run.
    struct Noise {
        var state: UInt64
        mutating func next() -> Float {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= z >> 31
            return Float(Double(z >> 11) / Double(UInt64(1) << 53)) * 2 - 1
        }
    }

    /// How open the lips and how loud the whisper are at a time: four times
    /// a second, between a third and all of it.
    static func syllable(_ t: Double) -> Double { 0.3 + 0.7 * (0.5 + 0.5 * sin(2 * .pi * 4 * t)) }

    enum Said { case nothing, whisper, voice }

    /// `seconds` of sound from `start` (the first frame's time is 0): the
    /// room, and what was said over the frames in `span`.
    static func sound(_ said: Said, span: Range<Int>, start: Double = 0, seconds: Double = 4,
                      hum: Float = 0, seed: UInt64 = 1) -> [Float] {
        var noise = Noise(state: seed)
        let n = Int(seconds * Double(Hush.rate))
        return (0..<n).map { i in
            let t = start + Double(i) / Double(Hush.rate)
            var x = 0.0005 * noise.next() + hum * Float(sin(2 * .pi * 100 * t))
            let frame = Int(t * Double(Hush.fps))
            guard span.contains(frame) else { return x }
            let loud = syllable(t)
            switch said {
            case .nothing: break
            case .whisper: x += Float(0.01 * loud) * noise.next()
            case .voice:
                var v = 0.0
                for h in 1...25 { v += sin(2 * .pi * Double(h) * 140 * t) / Double(h) }
                x += Float(0.02 * loud * v)
            }
            return x
        }
    }

    /// Mouth crops: a dark mouth on a textured face, open in time with the
    /// syllables over `moving`, and nearly shut elsewhere; a little camera
    /// noise on every pixel.
    static func crops(moving: Range<Int>, seed: UInt64 = 2) -> [[UInt8]] {
        var noise = Noise(state: seed)
        let s = side
        return (0..<frames).map { k in
            let open = moving.contains(k) ? 2 + 12 * syllable(Double(k) / Double(Hush.fps)) : 2
            return (0..<(s * s)).map { i in
                let x = Double(i % s - s / 2), y = Double(i / s - s / 2)
                let inMouth = (x * x) / (20 * 20) + (y * y) / (open * open) <= 1
                let base = inMouth ? 30.0 : 100.0 + Double((i % s) * 3 + (i / s) * 5).truncatingRemainder(dividingBy: 40)
                return UInt8(max(0, min(255, base + 2 * Double(noise.next()))))
            }
        }
    }

    @Test func aWhisperInTimeWithTheLipsIsKept() throws {
        let m = try #require(Hush.measure(sound: Self.sound(.whisper, span: 30..<70), offset: 0,
                                          crops: Self.crops(moving: 30..<70)))
        #expect(Hush.verdict(m) == .whisper)
        #expect(m.frames == Self.frames - 5)
        #expect(m.lift > 15)
        #expect(m.voiced < 0.1)
        #expect(m.withMouth > 0.9)
        #expect(m.mouth > 6)
        #expect(m.sync > 0.3 && abs(m.lag) <= 2)
        #expect(m.room < -60)
    }

    @Test func nothingAboveTheRoomIsQuiet() throws {
        let m = try #require(Hush.measure(sound: Self.sound(.nothing, span: 30..<70), offset: 0,
                                          crops: Self.crops(moving: 30..<70)))
        #expect(m.lift < Hush.leastLift)
        #expect(Hush.verdict(m) == .quiet)
    }

    @Test func aVoiceIsNotAWhisper() throws {
        let m = try #require(Hush.measure(sound: Self.sound(.voice, span: 30..<70), offset: 0,
                                          crops: Self.crops(moving: 30..<70)))
        #expect(m.voiced > 0.5)
        #expect(Hush.verdict(m) == .voiced)
    }

    @Test func aSoundWhileTheLipsAreStillIsSomeoneElses() throws {
        // Heard before the lips moved.
        let before = try #require(Hush.measure(sound: Self.sound(.whisper, span: 20..<50), offset: 0,
                                               crops: Self.crops(moving: 70..<95)))
        #expect(before.withMouth < 0.3)
        #expect(Hush.verdict(before) == .apart)
        // The lips never moved.
        let still = try #require(Hush.measure(sound: Self.sound(.whisper, span: 30..<70), offset: 0,
                                              crops: Self.crops(moving: 0..<0)))
        #expect(still.withMouth < 0.3)
        #expect(Hush.verdict(still) == .apart)
    }

    @Test func aHumDoesNotMakeAWhisperAVoice() throws {
        let m = try #require(Hush.measure(sound: Self.sound(.whisper, span: 30..<70, hum: 0.004), offset: 0,
                                          crops: Self.crops(moving: 30..<70)))
        #expect(m.voiced < Hush.mostVoiced)
        #expect(Hush.verdict(m) == .whisper)
    }

    @Test func soundThatStartsLateIsMeasuredWhereItIs() throws {
        // The sound begins 0.2 s (five frames) after the first frame.
        let m = try #require(Hush.measure(sound: Self.sound(.whisper, span: 30..<70, start: 0.2, seconds: 3.8),
                                          offset: 0.2, crops: Self.crops(moving: 30..<70)))
        #expect(m.frames == Self.frames - 5 - Hush.skipEnd)
        #expect(Hush.verdict(m) == .whisper)
        #expect(m.withMouth > 0.9)
        // Taken as if it began with the first frame, the whisper falls out of
        // step with the lips by five frames (still near enough to count).
        let off = try #require(Hush.measure(sound: Self.sound(.whisper, span: 30..<70, start: 0.2, seconds: 3.8),
                                            offset: 0, crops: Self.crops(moving: 30..<70)))
        #expect(off.lag != m.lag)
    }

    @Test func tooLittleSoundIsNotMeasured() {
        #expect(Hush.measure(sound: [Float](repeating: 0, count: 5 * Hush.frameSamples), offset: 0,
                             crops: Self.crops(moving: 30..<70)) == nil)
        #expect(Hush.measure(sound: Self.sound(.whisper, span: 30..<70), offset: 0, crops: []) == nil)
    }

    @Test func theWhisperBandLeavesOutTheVoiceBand() {
        func sine(_ f: Double) -> [Float] { (0..<16_000).map { Float(sin(2 * .pi * f * Double($0) / 16_000)) } }
        func out(_ f: Double) -> Double {
            let y = Biquad.cascade([.highPass(1500), .highPass(1500)], sine(f))
            return Hush.rms(y, from: 4000, count: 8000) / Hush.rms(sine(f), from: 4000, count: 8000)
        }
        #expect(out(200) < 0.001)
        #expect(out(4000) > 0.9 && out(4000) < 1.1)
        let low = Biquad.cascade([.highPass(70), .lowPass(800), .lowPass(800)], sine(4000))
        #expect(Hush.rms(low, from: 4000, count: 8000) < 0.01)
    }

    @Test func measuresGoIntoJSONAndBack() throws {
        let m = try #require(Hush.measure(sound: Self.sound(.whisper, span: 30..<70), offset: 0,
                                          crops: Self.crops(moving: 30..<70)))
        let back = try JSONDecoder().decode(Hush.Measures.self, from: try JSONEncoder().encode(m))
        #expect(back == m)
        #expect(back.version == Hush.version)
    }
}
