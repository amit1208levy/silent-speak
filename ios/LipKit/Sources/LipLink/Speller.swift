import Foundation

/// The words that the keyboard knows: what a word being typed may become, and
/// what a mistyped one was meant to be. It has the app's own word lists, with
/// how often each word is said, and looks at nothing but the word it is given.
public struct Speller: Sendable {
    public enum Script: Sendable { case hebrew, english }

    public let script: Script
    /// In order, to find those that begin alike.
    private let sorted: [String]
    /// How often, as a power of ten.
    private let often: [String: Float]
    private let near: [Character: [Character]]
    private let letters: [Character]
    /// Words that count as known beside the lists: names from the phone's
    /// contacts, and words that the person typed and kept.
    public private(set) var kept: Set<String> = []
    public mutating func keep(_ word: String) { kept.insert(Self.plain(word)) }

    /// What was seen after a word, the most often first.
    private let after: [String: [String]]

    /// The lists as the app has them: a word and a count a line, # comments;
    /// and sentences, one a line, for what follows a word.
    public init(script: Script, list: String, sentences: String = "") {
        self.script = script
        var often: [String: Float] = [:]
        for line in list.split(separator: "\n") where !line.hasPrefix("#") {
            let parts = line.split(whereSeparator: { $0 == " " || $0 == "\t" })
            guard parts.count >= 2, let n = Float(parts[1]), n > 0 else { continue }
            var word = String(parts[0])
            if script == .english { word = Self.contractions[word] ?? word }
            often[word] = max(often[word] ?? 0, log10(n))
        }
        self.often = often
        var pairs: [String: [String: Int]] = [:]
        for line in sentences.split(separator: "\n") where !line.hasPrefix("#") {
            let words = line.split { !$0.isLetter && $0 != "'" && $0 != "’" && $0 != "\"" }.map { Self.plain(String($0)) }
            for (a, b) in zip([""] + words, words) where !b.contains("\"") { pairs[a, default: [:]][b, default: 0] += 1 }
        }
        after = pairs.mapValues { next in
            Array(next.sorted { ($0.value, often[$0.key] ?? 0, $1.key) > ($1.value, often[$1.key] ?? 0, $0.key) }.prefix(3).map(\.key))
        }
        sorted = often.keys.sorted { $0.unicodeScalars.lexicographicallyPrecedes($1.unicodeScalars) }
        let rows = Keys.rows(script == .hebrew ? .hebrew : .english).map { $0.map(Character.init) }
        letters = rows.flatMap { $0 }
        // Where each key is, in key widths; the lower rows of English are shifted.
        var at: [Character: (Float, Float)] = [:]
        for (r, row) in rows.enumerated() {
            let shift: Float = script == .english ? [0, 0.5, 1.5][r] : [0.5, 0, 0.5][r]
            for (i, c) in row.enumerated() { at[c] = (Float(i) + shift, Float(r)) }
        }
        var near: [Character: [Character]] = [:]
        for (a, p) in at { near[a] = at.filter { $0.key != a && abs($0.value.0 - p.0) <= 1.01 && abs($0.value.1 - p.1) <= 1 }.map(\.key) }
        self.near = near
    }

    /// Words that are written with an apostrophe, which the list leaves out;
    /// not those that are words without it (its, were, well, ill, shell, wed, id).
    private static let contractions = Dictionary(uniqueKeysWithValues: [
        "don't", "can't", "won't", "didn't", "doesn't", "isn't", "wasn't", "aren't", "weren't", "couldn't", "wouldn't",
        "shouldn't", "haven't", "hasn't", "hadn't", "ain't", "i'm", "i've", "i'll", "i'd", "you're", "you've", "you'll",
        "you'd", "we've", "they're", "they've", "they'll", "they'd", "he's", "she's", "that's", "what's", "there's",
        "here's", "who's", "where's", "how's", "let's", "it'll", "that'll", "could've", "should've", "would've", "y'all",
    ].map { ($0.filter { $0 != "'" }, $0) })

    // MARK: what is known

    private static let prefixes: Set<Character> = ["ו", "ה", "ב", "ל", "מ", "ש", "כ"]

    /// A word of the lists or of the person's; in Hebrew also with the letters
    /// that are written onto a word (and, the, in, to, from, that, as).
    public func knows(_ word: String) -> Bool {
        let w = Self.plain(word)
        if often[w] != nil || kept.contains(w) { return true }
        guard script == .hebrew else { return false }
        var rest = Substring(w)
        for _ in 0..<3 {
            guard rest.count > 2, let first = rest.first, Self.prefixes.contains(first) else { return false }
            rest = rest.dropFirst()
            if often[String(rest)] ?? 0 >= 2 || kept.contains(String(rest)) { return true }
        }
        return false
    }

    private static func plain(_ word: String) -> String {
        word.lowercased().replacingOccurrences(of: "’", with: "'")
    }

    // MARK: what it may become

    /// The likeliest words that begin so, without the word itself.
    public func completions(_ start: String, most: Int) -> [String] {
        let w = Self.plain(start)
        guard !w.isEmpty, most > 0 else { return [] }
        var lo = 0, hi = sorted.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if sorted[mid].unicodeScalars.lexicographicallyPrecedes(w.unicodeScalars) { lo = mid + 1 } else { hi = mid }
        }
        var best: [(String, Float)] = []
        while lo < sorted.count, sorted[lo].hasPrefix(w) {
            let word = sorted[lo], n = often[word] ?? 0
            lo += 1
            guard word != w, best.count < most || n > best[best.count - 1].1 else { continue }
            best.insert((word, n), at: best.firstIndex { $0.1 < n } ?? best.count)
            if best.count > most { best.removeLast() }
        }
        return best.map { Self.cased($0.0, like: start, script) }
    }

    /// Words to offer before one is begun: those that followed the one before
    /// it in the sentences, then the commonest. `word`: "" begins a sentence.
    public func next(after word: String) -> [String] {
        let common = script == .hebrew ? ["אני", "לא", "זה", "את"] : word.isEmpty ? ["i", "the", "i'm", "you"] : ["the", "i", "to", "and"]
        var seen: Set<String> = [Self.plain(word)]
        return ((after[Self.plain(word)] ?? []) + common).filter { seen.insert($0).inserted }.prefix(3)
            .map { Self.cased($0, like: word.isEmpty ? "A" : "a", script) }
    }

    // MARK: what it was meant to be

    /// Words one slip away (or two likely ones), the likeliest first, with how
    /// likely each is.
    func meant(_ word: String) -> [(word: String, score: Float)] {
        let w = Array(Self.plain(word))
        guard (2...20).contains(w.count) else { return [] }
        var found: [String: Float] = [:]
        func look(_ c: [Character], _ cost: Float) {
            let s = String(c)
            guard let n = often[s] else { return }
            found[s] = max(found[s] ?? -.infinity, n - cost)
        }
        let once = slips(w, likely: false)
        for (c, cost) in once { look(c, cost) }
        if w.count >= 5 {
            for (c, cost) in slips(w, likely: true) {
                for (d, more) in slips(c, likely: true) { look(d, cost + more + 0.6) }
            }
        }
        found[String(w)] = nil
        return found.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }.prefix(6).map { ($0.key, $0.value) }
    }

    /// What a slip of the finger makes of a word, and what each costs, as a
    /// power of ten; `likely`: only those that fingers often do.
    private func slips(_ w: [Character], likely: Bool) -> [([Character], Float)] {
        var out: [([Character], Float)] = []
        for i in w.indices {
            // The first letter is seldom wrong.
            let first: Float = i == 0 ? 0.7 : 0
            // A letter too many: the same twice, or the key beside the last one's.
            let twice = i > 0 && w[i] == w[i - 1]
            let brushed = (i > 0 && near[w[i - 1]]?.contains(w[i]) == true) || (i + 1 < w.count && near[w[i + 1]]?.contains(w[i]) == true)
            if !likely || twice || brushed {
                var c = w
                c.remove(at: i)
                out.append((c, (twice ? 0.6 : brushed ? 1.1 : 1.9) + first))
            }
            if i + 1 < w.count, w[i] != w[i + 1] {
                var c = w
                c.swapAt(i, i + 1)
                out.append((c, 1.0 + first))
            }
            // The key beside it.
            let beside = near[w[i]] ?? []
            for l in likely ? beside : letters where l != w[i] {
                var c = w
                c[i] = l
                out.append((c, (beside.contains(l) ? 1.1 : 2.4) + first))
            }
        }
        // A letter that is missing.
        for i in 0...w.count {
            if likely {
                if i > 0 { out.append((Array(w[..<i]) + [w[i - 1]] + Array(w[i...]), 0.9)) }
            } else {
                for l in letters { out.append((Array(w[..<i]) + [l] + Array(w[i...]), (i > 0 && w[i - 1] == l ? 0.9 : 1.4) + (i == 0 ? 0.7 : 0))) }
            }
        }
        if script == .english, !likely {
            for i in 1..<max(1, w.count) { out.append((Array(w[..<i]) + ["'"] + Array(w[i...]), 0.2)) }
        }
        return out
    }

    /// What takes the word's place when a space is typed after it; nil when it
    /// is right, or nothing is clearly likelier.
    public func correction(_ word: String) -> String? {
        if script == .english, word == "i" { return "I" }
        let plain = Self.plain(word)
        guard word.count >= (script == .hebrew ? 3 : 2), word.count <= 20, word.allSatisfy({ $0.isLetter || $0 == "'" }),
              !kept.contains(plain) else { return nil }
        // The lists come from subtitles, whose slips are in them too, as rare
        // words: such a one gives way only to a word that is far likelier.
        let own = often[plain] ?? 0
        if knows(word) {
            guard own > 0, own < 2.7, let best = meant(word).first, best.score - own >= 2.2 else { return nil }
        }
        // Written in capitals on purpose.
        if script == .english, word.dropFirst().contains(where: \.isUppercase) { return nil }
        let all = meant(word)
        guard let best = all.first, best.score >= 1.2 else { return nil }
        // Short words are near too many others.
        if word.count <= 3, best.score < 3 { return nil }
        if all.count > 1, best.score - all[1].score < 0.25 { return nil }
        return Self.cased(best.word, like: word, script)
    }

    /// What stands over the keys while a word is typed.
    public struct Offers: Equatable, Sendable {
        /// The word as typed, when a space would change it.
        public var typed: String?
        /// What the space makes of it.
        public var correction: String?
        public var others: [String]

        public init(typed: String? = nil, correction: String? = nil, others: [String] = []) {
            self.typed = typed
            self.correction = correction
            self.others = others
        }
    }

    public func offers(_ word: String, corrects: Bool = true) -> Offers {
        guard !word.isEmpty else { return Offers(typed: nil, correction: nil, others: []) }
        let correction = corrects ? correction(word) : nil
        var others = completions(word, most: 3)
        if others.count < 3 || !knows(word) { others += meant(word).map { Self.cased($0.word, like: word, script) } }
        var seen: Set<String> = [word]
        if let correction { seen.insert(correction) }
        others = others.filter { seen.insert($0).inserted }
        return Offers(typed: correction == nil ? nil : word, correction: correction,
                      others: Array(others.prefix(correction == nil ? 3 : 1)))
    }

    /// A word in the capitals of the one it stands for.
    static func cased(_ word: String, like typed: String, _ script: Script) -> String {
        guard script == .english else { return word }
        let capitals = typed.filter(\.isUppercase).count
        if capitals > 1, capitals == typed.filter(\.isLetter).count { return word.uppercased() }
        if typed.first?.isUppercase == true || word == "i" || word.hasPrefix("i'") { return word.prefix(1).uppercased() + word.dropFirst() }
        return word
    }
}
