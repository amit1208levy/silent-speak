import Foundation
import Testing
@testable import LipKit

/// What a transcriber heard, checked against lips that are made up here.
struct EarTests {
    static let outputs = 8

    /// The network's output for these sounds: each for two frames and a blank,
    /// as sure of them as `p` says, and of `others` at their places instead.
    static func lips(_ line: [Int], p: Double = 0.9, others: [Int: (sound: Int, p: Double)] = [:]) -> [Float] {
        var out: [Float] = []
        for (i, y) in line.enumerated() {
            for label in [y, y, 0] {
                var row = [Double](repeating: (1 - p) / Double(outputs - 1), count: outputs)
                row[label] = p
                if label != 0, let o = others[i] {
                    row[o.sound] = o.p
                    row[y] = p - o.p
                }
                let sum = row.reduce(0, +)
                out += row.map { Float(log($0 / sum)) }
            }
        }
        return out
    }

    static func check(_ text: String, _ line: [Int], _ lp: [Float], sure: String? = nil,
                      _ sentences: [(String, [Int])] = []) -> DeepReader.Heard {
        Ear.check(text, line, lp, outputs: outputs, itself: Fit.best(lp, outputs: outputs), sure: sure,
                  sentences: sentences.map { (text: $0.0, line: $0.1) })
    }

    static let said = [1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 2, 4]

    @Test func takesWhatTheLipsCanHaveSaid() {
        let r = Self.check("נשמע", Self.said, Self.lips(Self.said))
        #expect(r.fits && r.known == nil && r.said == "נשמע")
    }

    @Test func leavesOutWhatSomeoneElseSaid() {
        let r = Self.check("אחר", [7, 6, 1, 2, 7, 4, 3, 6, 1, 7, 5, 3], Self.lips(Self.said), sure: "אחר", [("אחר", [7, 6, 1, 2])])
        #expect(!r.fits && r.known == nil && r.said == nil && r.text == "אחר")
        #expect(Self.check("כלום", [], Self.lips(Self.said)).said == nil)
        #expect(Self.check("ארוך", Array(repeating: 1, count: 99), Self.lips(Self.said)).said == nil)
    }

    /// Heard with a mistake: the known sentence that the lips fit better.
    @Test func correctsAKnownSentence() {
        var heard = Self.said
        heard[4] = 1
        let r = Self.check("כמעט", heard, Self.lips(Self.said), [("אחר", [7, 6, 1]), ("ידוע", Self.said)])
        #expect(r.fits && r.known == "ידוע" && r.said == "ידוע")
    }

    /// Heard right, and a known sentence differs by one sound: the lips prefer
    /// it by too little, or not at all.
    @Test func keepsWhatWasHeardBesideANearSentence() {
        var near = Self.said
        near[4] = 1
        #expect(Self.check("נשמע", Self.said, Self.lips(Self.said), [("קרוב", near)]).said == "נשמע")
        let unsure = Self.lips(Self.said, others: [4: (sound: 1, p: 0.55)])
        #expect(Self.check("נשמע", Self.said, unsure, [("קרוב", near)]).said == "נשמע")
        // Unless the lips alone are sure of it.
        #expect(Self.check("נשמע", Self.said, unsure, sure: "קרוב", [("קרוב", near)]).said == "קרוב")
    }

    @Test func aSureSentenceFarFromWhatWasHeardDoesNotCount() {
        let far = [1, 2, 3, 4, 5, 6, 7]
        #expect(Self.check("נשמע", Self.said, Self.lips(Self.said), sure: "רחוק", [("רחוק", far)]).said == "נשמע")
    }

    @Test func knowsASentenceByItsWords() {
        let r = Self.check("אני, כאן.", Self.said, Self.lips(Self.said), [("אני כאן", Self.said)])
        #expect(r.known == "אני כאן")
    }
}
