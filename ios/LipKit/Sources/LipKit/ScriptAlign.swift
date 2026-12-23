import Foundation

/// A text the person reads aloud (the script mode). Its words, as the model
/// learns them, and its lines, to show it as a prompter.
public struct Script: Sendable, Equatable {
    public struct Line: Sendable, Equatable {
        public let text: String
        /// Its words' places in `words`.
        public let words: Range<Int>
    }

    public let words: [String]
    public let lines: [Line]

    /// Lines end at line breaks and at the end of sentences (. ! ? :).
    public init(text: String) {
        var lines: [Line] = []
        var words: [String] = []
        var current = ""
        func endLine() {
            let ws = TextNorm.normalize(current).split(separator: " ").map(String.init)
            let shown = current.trimmingCharacters(in: .whitespacesAndNewlines)
            if !ws.isEmpty {
                lines.append(Line(text: shown, words: words.count..<(words.count + ws.count)))
                words += ws
            }
            current = ""
        }
        for ch in text {
            if ch.isNewline {
                endLine()
                continue
            }
            current.append(ch)
            if ".!?:".contains(ch) { endLine() }
        }
        endLine()
        self.words = words
        self.lines = lines
    }

    /// The line holding a word (the last line at the end).
    public func line(of word: Int) -> Int? {
        guard !lines.isEmpty else { return nil }
        return lines.firstIndex { $0.words.contains(word) || $0.words.lowerBound > word } ?? lines.count - 1
    }

    /// The words that cannot be learnt as they are (digits, letters other
    /// than Hebrew), to fix in the text.
    public var problems: [String] { problems(.hebrew) }

    /// The same, for a model of this language (digits, other letters).
    public func problems(_ language: Language) -> [String] {
        var seen = Set<String>()
        return words.filter { w in
            w.unicodeScalars.contains { !language.isLetter($0) } && seen.insert(w).inserted
        }
    }
}

/// Finds where in a script a transcribed piece was read, so that the piece is
/// saved with the script's own words (exact), not the transcription's.
public enum ScriptAlign {
    public struct Match: Equatable, Sendable {
        /// The script's words [start, end).
        public let start: Int
        public let end: Int
        /// Differences per word heard (0: the transcription is the script).
        public let cost: Double
    }

    /// Above this many differences per word, the piece is not taken to be
    /// from the script.
    public static let maxCost = 0.4

    /// The stretch of `script` that best matches `heard`, starting within
    /// `back` words before `from` and `ahead` words after it; a stretch far
    /// from `from` costs a little more (the person reads in order). nil when
    /// nothing matches well enough.
    public static func locate(_ heard: [String], in script: [String], from: Int,
                              back: Int = 30, ahead: Int = 400) -> Match? {
        guard !heard.isEmpty, !script.isEmpty else { return nil }
        let from = min(max(from, 0), script.count)
        let lo = max(0, from - back), hi = min(script.count, from + ahead + heard.count)
        let s = Array(script[lo..<hi])
        let n = heard.count, m = s.count
        // cost[k][i]: heard[0..<k] against s[start..<i], the best start free.
        var cost = [[Double]](repeating: [Double](repeating: 0, count: m + 1), count: n + 1)
        var start = [[Int]](repeating: Array(0...m), count: n + 1)
        for k in 1...n {
            cost[k][0] = Double(k)
            start[k][0] = 0
            for i in 1...m {
                // An unrelated word is rather one too many than a stretch longer.
                let w = wordCost(heard[k - 1], s[i - 1])
                let pair = cost[k - 1][i - 1] + (w == 1 ? 1.01 : w)
                let extra = cost[k - 1][i] + 1          // heard, not in the script
                let missed = cost[k][i - 1] + 1         // in the script, not heard
                if pair <= extra && pair <= missed {
                    cost[k][i] = pair
                    start[k][i] = start[k - 1][i - 1]
                } else if extra <= missed {
                    cost[k][i] = extra
                    start[k][i] = start[k - 1][i]
                } else {
                    cost[k][i] = missed
                    start[k][i] = start[k][i - 1]
                }
            }
        }
        var best: Match?
        var bestScore = Double.infinity
        for i in 1...m {
            let a = start[n][i]
            guard i > a else { continue }
            let perWord = cost[n][i] / Double(n)
            let away = min(1, Double(abs(lo + a - from)) / 200)
            let score = perWord + 0.05 * away
            if score < bestScore {
                bestScore = score
                best = Match(start: lo + a, end: lo + i, cost: perWord)
            }
        }
        guard let best, best.cost <= maxCost else { return nil }
        return best
    }

    /// 0 for the same word, up to 1 for unrelated ones: the share of letters
    /// that differ (spelling with or without vowel letters differs a little).
    public static func wordCost(_ a: String, _ b: String) -> Double {
        if a == b { return 0 }
        let x = Array(a.unicodeScalars), y = Array(b.unicodeScalars)
        return min(1, Double(TextNorm.edits(x, y)) / Double(max(x.count, y.count, 1)))
    }
}
