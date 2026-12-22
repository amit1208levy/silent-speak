// Free reading: any sentence made of Hebrew words, not only one from a list.
// The model's letters (or sounds) at each frame are searched (a CTC prefix
// beam search) for the word sequences that best explain them, where every
// word must be a real word (the dictionary) and each word is weighed by how
// likely it is after the one before (the person's own sentences and the bank
// first, then how often Hebrew speakers say it). Words that sound alike are
// told apart by the word before.
import Foundation

/// The words free reading may use, and how likely each is after the one before.
public final class WordModel: @unchecked Sendable {
    /// The words, normalised (TextNorm).
    public let words: [String]
    /// The letters or sounds (model outputs, 1 = space) of each word.
    let spelled: [[Int]]
    /// log P(word), corpus and own sentences mixed.
    let logUnigram: [Float]
    /// Counts of word after word in the sentences; key -1 is the sentence start.
    let follow: [Int32: [Int32: Float]]
    let followTotal: [Int32: Float]
    // The dictionary as a tree of letters or sounds.
    var children: [Int64: Int32] = [:]
    /// The likeliest word that ends at a node (-1: none).
    var wordAt: [Int32] = [-1]
    /// Every word that ends at a node, where more than one does (words that
    /// sound alike).
    var alike: [Int32: [Int32]] = [:]
    /// The best log P(word) of any word below a node (a guide while a word is
    /// still being spelled).
    var bestBelow: [Float] = [-.infinity]

    /// Dirichlet smoothing of word-after-word counts.
    static let smoothing: Float = 2
    /// How much of a word's probability comes from the person's own sentences
    /// (and the bank) when it appears in them.
    static let ownShare: Float = 0.5

    /// - corpus: (word, count) of a large body of Hebrew (he_words.txt).
    /// - sentences: the bank and the person's own sentences.
    /// - vocab: the reading model's outputs (a word with another letter or
    ///   sound is left out).
    /// - pronouncer: for a model of sounds.
    public init(corpus: [(String, Int)], sentences: [String], vocab: [String], pronouncer: Pronouncer? = nil) {
        var letter = [String: Int]()
        for (i, c) in vocab.enumerated() { letter[c] = i + 1 }
        func spell(_ w: String) -> [Int]? {
            var out = [Int]()
            for s in (pronouncer?.word(w) ?? w).unicodeScalars {
                guard let i = letter[String(s)], i != 1 else { return nil }
                out.append(i)
            }
            return out.isEmpty ? nil : out
        }
        var index = [String: Int32]()
        var words = [String](), spelled = [[Int]](), corpusCount = [Float](), ownCount = [Float]()
        func id(_ w: String) -> Int32? {
            if let i = index[w] { return i }
            guard let s = spell(w) else { return nil }
            let i = Int32(words.count)
            index[w] = i
            words.append(w); spelled.append(s); corpusCount.append(0); ownCount.append(0)
            return i
        }
        for (w, c) in corpus {
            let n = TextNorm.normalize(w)
            guard !n.isEmpty, !n.contains(" "), let i = id(n) else { continue }
            corpusCount[Int(i)] += Float(c)
        }
        var follow = [Int32: [Int32: Float]](), total = [Int32: Float]()
        for s in sentences {
            var prev: Int32 = -1
            for w in TextNorm.normalize(s).split(separator: " ") {
                guard let i = id(String(w)) else { prev = -1; continue }
                ownCount[Int(i)] += 1
                follow[prev, default: [:]][i, default: 0] += 1
                total[prev, default: 0] += 1
                prev = i
            }
        }
        let corpusTotal = max(corpusCount.reduce(0, +), 1), ownTotal = max(ownCount.reduce(0, +), 1)
        // A word never counted in the corpus is as rare as its rarest word.
        let floor = (corpusCount.filter { $0 > 0 }.min() ?? 1) / corpusTotal
        logUnigram = zip(corpusCount, ownCount).map { c, o in
            let pc = c > 0 ? c / corpusTotal : floor
            return o > 0 ? log((1 - Self.ownShare) * pc + Self.ownShare * o / ownTotal) : log((1 - Self.ownShare) * pc)
        }
        self.words = words
        self.spelled = spelled
        self.follow = follow
        followTotal = total
        for (w, s) in spelled.enumerated() { insert(s, word: Int32(w)) }
    }

    private func insert(_ letters: [Int], word: Int32) {
        var node: Int32 = 0
        let lp = logUnigram[Int(word)]
        bestBelow[0] = max(bestBelow[0], lp)
        for c in letters {
            let key = Int64(node) << 8 | Int64(c)
            if let next = children[key] {
                node = next
            } else {
                let next = Int32(wordAt.count)
                children[key] = next
                wordAt.append(-1)
                bestBelow.append(-.infinity)
                node = next
            }
            bestBelow[Int(node)] = max(bestBelow[Int(node)], lp)
        }
        let there = wordAt[Int(node)]
        if there >= 0 { alike[node, default: [there]].append(word) }
        if there < 0 || logUnigram[Int(there)] < lp { wordAt[Int(node)] = word }
    }

    /// The word that ends at a node likeliest after `prev` (-1: none ends there).
    func word(at node: Int32, after prev: Int32) -> Int32 {
        guard let all = alike[node] else { return wordAt[Int(node)] }
        return all.max { logP($0, after: prev) < logP($1, after: prev) } ?? -1
    }

    func child(_ node: Int32, _ letter: Int) -> Int32? { children[Int64(node) << 8 | Int64(letter)] }

    /// log P(word | the word before; -1 at the start of a sentence).
    func logP(_ word: Int32, after prev: Int32) -> Float {
        let uni = exp(logUnigram[Int(word)])
        guard let total = followTotal[prev] else { return logUnigram[Int(word)] }
        let c = follow[prev]?[word] ?? 0
        return log((c + Self.smoothing * uni) / (total + Self.smoothing))
    }

    /// Reads the corpus file: "word count" per line, # for comments.
    public static func corpus(text: String) -> [(String, Int)] {
        text.split(whereSeparator: \.isNewline).compactMap { line in
            guard !line.hasPrefix("#") else { return nil }
            let parts = line.split(separator: " ")
            guard parts.count == 2, let c = Int(parts[1]) else { return nil }
            return (String(parts[0]), c)
        }
    }
}

/// How much the word model counts against the letters (or sounds) the
/// reading model sees: weight multiplies log P(word), bonus is added per word
/// (without it fewer, longer words would always win).
public struct FreeReadingWeights: Sendable, Codable, Equatable {
    public var weight: Float
    public var bonus: Float
    public init(weight: Float, bonus: Float) {
        self.weight = weight
        self.bonus = bonus
    }

    public static let standard = FreeReadingWeights(weight: 0.6, bonus: 1.5)
    /// Tried on the held-back recordings after each training (see tune).
    public static let grid: [FreeReadingWeights] = [0.2, 0.4, 0.6, 0.9, 1.3].flatMap { w in
        [0, 1, 2, 3].map { FreeReadingWeights(weight: w, bonus: Float($0)) }
    }
}

public enum FreeReading {
    public static let beamWidth = 40
    /// Letters this far below the frame's best are not tried at that frame.
    static let prune: Float = 10

    /// The best sentences for these log-probabilities (frames × outputs,
    /// row by row; output 0 is the blank, 1 the space), best first.
    public static func read(_ logProbs: [Float], outputs: Int, words: WordModel,
                            weights: FreeReadingWeights = .standard, top: Int = 1) -> [String] {
        guard outputs > 1, logProbs.count >= outputs else { return [] }
        let frames = logProbs.count / outputs
        let space = 1

        // A hypothesis is a node of a tree of emitted letters (so prefixes are
        // shared); the words it was read as, a node of a tree of words.
        struct Node { let parent: Int32; let letter: Int }
        struct Said { let parent: Int32; let word: Int32 }
        var said = [Said]()
        var tree = [Node(parent: -1, letter: 0)]
        var extend = [Int64: Int32]()
        func child(_ p: Int32, _ c: Int) -> Int32 {
            let key = Int64(p) << 8 | Int64(c)
            if let n = extend[key] { return n }
            let n = Int32(tree.count)
            tree.append(Node(parent: p, letter: c))
            extend[key] = n
            return n
        }

        struct Beam {
            var blank: Float          // log P, ending in a blank
            var letter: Float         // log P, ending in a letter
            var lm: Float             // weighted word scores of the finished words
            var trie: Int32           // where the word being spelled is
            var prev: Int32           // the last finished word (-1: none)
            var history: Int32        // the finished words, in `said` (-1: none)
            var last: Int             // the last letter emitted (0: none)
            var total: Float { logAdd(blank, letter) }
        }
        func logAdd(_ a: Float, _ b: Float) -> Float {
            if a == -.infinity { return b }
            if b == -.infinity { return a }
            let m = max(a, b)
            return m + log1p(exp(-abs(a - b)))
        }
        func guide(_ b: Beam) -> Float {
            b.trie == 0 ? 0 : weights.weight * words.bestBelow[Int(b.trie)]
        }

        var beams: [Int32: Beam] = [0: Beam(blank: 0, letter: -.infinity, lm: 0, trie: 0, prev: -1, history: -1, last: 0)]
        for t in 0..<frames {
            let row = logProbs[(t * outputs)..<((t + 1) * outputs)]
            let best = row.max() ?? 0
            let letters = (1..<outputs).filter { logProbs[t * outputs + $0] > best - prune }
            let blankLP = logProbs[t * outputs]
            var next = [Int32: Beam]()
            func add(_ key: Int32, _ make: Beam, blank: Float, letter: Float) {
                if var b = next[key] {
                    b.blank = logAdd(b.blank, blank)
                    b.letter = logAdd(b.letter, letter)
                    next[key] = b
                } else {
                    var b = make
                    b.blank = blank
                    b.letter = letter
                    next[key] = b
                }
            }
            for (key, b) in beams {
                // A blank, or the last letter again (not a new one): same hypothesis.
                var stayLetter: Float = -.infinity
                if b.last != 0 { stayLetter = b.letter + logProbs[t * outputs + b.last] }
                add(key, b, blank: b.total + blankLP, letter: stayLetter)
                for c in letters {
                    let lp = logProbs[t * outputs + c]
                    // The same letter twice needs a blank between.
                    let p = (c == b.last ? b.blank : b.total) + lp
                    var nb = b
                    if c == space {
                        // A space ends a word, which must be a whole word.
                        guard b.trie != 0 else { continue }
                        let w = words.word(at: b.trie, after: b.prev)
                        guard w >= 0 else { continue }
                        // An existing hypothesis was already read as these words.
                        guard next[child(key, c)] == nil else {
                            add(child(key, c), nb, blank: -.infinity, letter: p)
                            continue
                        }
                        nb.lm += weights.weight * words.logP(w, after: b.prev) + weights.bonus
                        nb.prev = w
                        said.append(Said(parent: b.history, word: w))
                        nb.history = Int32(said.count - 1)
                        nb.trie = 0
                    } else {
                        guard let n = words.child(b.trie, c) else { continue }
                        nb.trie = n
                    }
                    nb.last = c
                    add(child(key, c), nb, blank: -.infinity, letter: p)
                }
            }
            beams = Dictionary(uniqueKeysWithValues: next.sorted {
                $0.value.total + $0.value.lm + guide($0.value) > $1.value.total + $1.value.lm + guide($1.value)
            }.prefix(beamWidth).map { ($0.key, $0.value) })
        }

        // The last word must be whole too.
        var done = [(text: String, score: Float)]()
        for (key, b) in beams {
            var score = b.total + b.lm
            var read = [String]()
            if b.trie != 0 {
                let w = words.word(at: b.trie, after: b.prev)
                guard w >= 0 else { continue }
                score += weights.weight * words.logP(w, after: b.prev) + weights.bonus
                read.append(words.words[Int(w)])
            }
            var h = b.history
            while h >= 0 { read.append(words.words[Int(said[Int(h)].word)]); h = said[Int(h)].parent }
            let text = read.reversed().joined(separator: " ")
            guard !text.isEmpty else { continue }
            done.append((text, score))
        }
        var seen = Set<String>()
        return done.sorted { $0.score > $1.score }.map(\.text).filter { seen.insert($0).inserted }.prefix(top).map { $0 }
    }

    /// The weights that read these recordings best (fewest word errors, then
    /// letter errors); for the held-back recordings after a training.
    public static func tune(_ items: [(logProbs: [Float], outputs: Int, text: String)],
                            words: WordModel) -> FreeReadingWeights? {
        guard !items.isEmpty else { return nil }
        var best: (FreeReadingWeights, Int, Int)?
        for w in FreeReadingWeights.grid {
            var we = 0, ce = 0
            for item in items {
                let hyp = read(item.logProbs, outputs: item.outputs, words: words, weights: w).first ?? ""
                we += TextNorm.errors(ref: item.text, hyp: hyp, words: true).0
                ce += TextNorm.errors(ref: item.text, hyp: hyp, words: false).0
            }
            if best == nil || (we, ce) < (best!.1, best!.2) { best = (w, we, ce) }
        }
        return best?.0
    }
}
