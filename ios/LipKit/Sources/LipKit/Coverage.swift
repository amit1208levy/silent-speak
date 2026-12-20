import Foundation

/// Which pairs of letters the training recordings already show, so that the
/// next sentence to record can be the one that adds the most new ones.
///
/// The mouth's shape for a letter depends on the letters around it, so the
/// unit is a pair of letters in a row, a word's start and end included (a
/// space on that side). Final forms count as their ordinary letter (ם as מ):
/// they look the same on the lips.
public struct Coverage: Sendable {
    public private(set) var counts: [String: Int] = [:]

    public init(texts: [String] = []) {
        for t in texts { add(t) }
    }

    public mutating func add(_ text: String) {
        for p in Self.pairs(text) { counts[p, default: 0] += 1 }
    }

    static let finals: [Character: Character] = ["ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"]

    /// The letter pairs of a sentence, in order, repeats included.
    public static func pairs(_ text: String) -> [String] {
        let letters = Array(" " + TextNorm.normalize(text).map { finals[$0] ?? $0 } + " ")
        guard letters.count > 2 else { return [] }
        return (0..<letters.count - 1).map { String(letters[$0]) + String(letters[$0 + 1]) }
    }

    /// How many of these pairs the recordings show at least once.
    public func covered(_ pairs: Set<String>) -> Int {
        pairs.filter { (counts[$0] ?? 0) > 0 }.count
    }

    /// What recording this sentence would add: each different pair in it
    /// counts 1 / (1 + the times it was recorded), so a pair never recorded
    /// counts 1 and a common one almost nothing. Divided by the square root
    /// of the sentence's length, so that long sentences do not always win.
    public func value(_ text: String) -> Double {
        let ps = Self.pairs(text)
        guard !ps.isEmpty else { return 0 }
        let gain = Set(ps).reduce(0.0) { $0 + 1 / (1 + Double(counts[$1] ?? 0)) }
        return gain / Double(ps.count).squareRoot()
    }

    /// The next sentence to record: among those recorded the fewest times
    /// (so every sentence is recorded once before any is recorded twice),
    /// one of the `best` that add the most new pairs, at random so that
    /// "another sentence" gives a different one.
    public func pick<R: RandomNumberGenerator>(_ pool: [String], recorded: [String: Int], best: Int = 5,
                                               using rng: inout R) -> String? {
        guard let low = pool.map({ recorded[$0] ?? 0 }).min() else { return nil }
        let least = pool.filter { (recorded[$0] ?? 0) == low }
        let ranked = least.map { ($0, value($0)) }.sorted { $0.1 > $1.1 }
        return ranked.prefix(max(1, best)).randomElement(using: &rng)?.0
    }
}
