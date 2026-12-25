// From sounds to sentences, for the deep reader: a CTC beam search in which
// every word must be a real word, weighed by a trigram model of everyday
// Hebrew and by the person's own sentences. The same as read() in
// silentspeak/wordbeam.py (tested against it). FreeReading does this for the
// models trained on the phone, with a smaller search and word model.
import Foundation

/// The words of Hebrew and how likely each is after the two before it, from
/// the file silentspeak/phone.py makes. The file is mapped, not read: iOS
/// loads the parts a search touches, and may drop them again.
public final class Trigrams: @unchecked Sendable {
    /// How many words, with the three marks: <unk>, and a sentence's start and end.
    let count: Int
    let start, end: Int32
    /// log P(word) alone.
    let single: UnsafePointer<Float>

    private let file: NSData
    private let singleBack: UnsafePointer<Float>
    private let pairLevels, pairBackLevels, tripleLevels: UnsafePointer<Float>     // each: the lowest value, the step
    private let pairsOf, pairs, triplesOf, triples: UnsafePointer<UInt32>
    private let nameEnds, order, soundEnds: UnsafePointer<UInt32>
    private let names, sounds: UnsafePointer<UInt8>

    public init(_ url: URL) throws {
        let file = try NSData(contentsOf: url, options: .alwaysMapped)
        var at = 32
        guard file.length > at, String(decoding: Data(bytes: file.bytes, count: 4), as: UTF8.self) == "SSW1" else { throw ModelError.badFile }
        let head = (1..<8).map { Int(file.bytes.load(fromByteOffset: 4 * $0, as: UInt32.self)) }
        let count = head[0], pairCount = head[3], tripleCount = head[4]
        let size = at + 4 * (6 + 2 * count + (count + 1) + pairCount + (pairCount + 1) + tripleCount + (count + 1) + count + (count + 1))
        guard count > 3, count <= 1 << 18, head[1] < count, head[2] < count, file.length == size + head[5] + head[6] else { throw ModelError.badFile }
        func take<T>(_ n: Int, _: T.Type) -> UnsafePointer<T> {
            defer { at += n * MemoryLayout<T>.stride }
            return (file.bytes + at).bindMemory(to: T.self, capacity: n)
        }
        self.file = file
        self.count = count
        (start, end) = (Int32(head[1]), Int32(head[2]))
        (pairLevels, pairBackLevels, tripleLevels) = (take(2, Float.self), take(2, Float.self), take(2, Float.self))
        (single, singleBack) = (take(count, Float.self), take(count, Float.self))
        (pairsOf, pairs) = (take(count + 1, UInt32.self), take(pairCount, UInt32.self))
        (triplesOf, triples) = (take(pairCount + 1, UInt32.self), take(tripleCount, UInt32.self))
        (nameEnds, order, soundEnds) = (take(count + 1, UInt32.self), take(count, UInt32.self), take(count + 1, UInt32.self))
        (names, sounds) = (take(head[5], UInt8.self), take(head[6], UInt8.self))
    }

    private func name(_ w: Int) -> UnsafeBufferPointer<UInt8> {
        UnsafeBufferPointer(start: names + Int(nameEnds[w]), count: Int(nameEnds[w + 1] - nameEnds[w]))
    }

    func word(_ w: Int32) -> String { String(decoding: name(Int(w)), as: UTF8.self) }

    /// A word's number, nil when it is not one of these words.
    func number(_ word: String) -> Int32? {
        let wanted = Array(word.utf8)
        var low = 0, high = count
        while low < high {
            let middle = (low + high) / 2
            if name(Int(order[middle])).lexicographicallyPrecedes(wanted) { low = middle + 1 } else { high = middle }
        }
        return low < count && name(Int(order[low])).elementsEqual(wanted) ? Int32(order[low]) : nil
    }

    /// A word's sounds by the dictionary's rules, as model outputs.
    func sounds(_ w: Int) -> UnsafeBufferPointer<UInt8> {
        UnsafeBufferPointer(start: sounds + Int(soundEnds[w]), count: Int(soundEnds[w + 1] - soundEnds[w]))
    }

    /// Where a word is in a sorted run of a list, or -1.
    private static func find(_ list: UnsafePointer<UInt32>, _ from: UInt32, _ to: UInt32, _ word: Int32) -> Int {
        var low = Int(from), high = Int(to)
        while low < high {
            let middle = (low + high) >> 1
            if list[middle] & 0x3FFFF < UInt32(word) { low = middle + 1 } else { high = middle }
        }
        return low < Int(to) && list[low] & 0x3FFFF == UInt32(word) ? low : -1
    }

    /// log P(w | a b): b is the word just before, a the one before it (-1: none).
    func logP(_ w: Int32, after a: Int32, _ b: Int32) -> Double {
        var back = 0.0
        if a >= 0 {
            let ab = Self.find(pairs, pairsOf[Int(a)], pairsOf[Int(a) + 1], b)
            if ab >= 0 {
                let i = Self.find(triples, triplesOf[ab], triplesOf[ab + 1], w)
                if i >= 0 { return Double(tripleLevels[0] + tripleLevels[1] * Float(triples[i] >> 18)) }
                back = Double(pairBackLevels[0] + pairBackLevels[1] * Float(pairs[ab] >> 25))
            }
        }
        let i = Self.find(pairs, pairsOf[Int(b)], pairsOf[Int(b) + 1], w)
        if i >= 0 { return back + Double(pairLevels[0] + pairLevels[1] * Float(pairs[i] >> 18 & 0x7F)) }
        return back + Double(singleBack[Int(b)] + single[Int(w)])
    }
}

/// Which word follows which in the person's own sentences.
struct OwnPairs {
    private var pairs: [Int64: Double] = [:]
    private var before: [Int32: Double] = [:]

    init(_ sentences: [String], _ words: Trigrams) {
        for s in sentences {
            var last: Int32? = words.start
            for w in s.split(separator: " ") {
                let i = words.number(String(w))
                if let i, let last {
                    pairs[Int64(last) << 32 | Int64(i), default: 0] += 1
                    before[last, default: 0] += 1
                }
                last = i
            }
        }
    }

    /// P(w | b) with a share for these sentences, from the word model's log P.
    func mixed(_ logP: Double, _ w: Int32, after b: Int32, share: Double) -> Double {
        guard let total = before[b] else { return logP }
        let mine = share * total / (total + 2)
        return log((1 - mine) * exp(logP) + mine * (pairs[Int64(b) << 32 | Int64(w)] ?? 0) / total + 1e-30)
    }
}

/// A tree of the ways to say each word: as the person says it, and by the
/// dictionary's rules.
struct SoundTree {
    /// For each place in the tree and each output, the place it leads to (-1: none).
    private(set) var next: [Int32]
    /// The words said by the sounds up to a place are first[place] ..< first[place + 1], the likeliest first.
    let first: [Int32]
    let word: [Int32]
    /// How often the word is said so, as a log.
    let logP: [Double]
    /// The best word still possible below a place: a guide inside a word.
    let best: [Double]
    let outputs: Int

    /// - said: word -> its sounds (as model outputs) -> how often the person said it so.
    init(_ words: Trigrams, said: [String: [[UInt8]: Double]], outputs: Int, ways: Int = 4, share: Double = 0.08) {
        var own: [Int: [[UInt8]: Double]] = [:]
        for (w, s) in said { if let i = words.number(w) { own[Int(i)] = s } }
        var next = [Int32](repeating: -1, count: outputs)
        next.reserveCapacity(outputs * 340_000)
        var entries: [(place: Int32, word: Int32, logP: Double)] = []
        func add(_ line: some Sequence<UInt8>, _ w: Int, _ logP: Double) {
            var place = 0
            for s in line {
                let i = place * outputs + Int(s)
                if next[i] < 0 {
                    next[i] = Int32(next.count / outputs)
                    next.append(contentsOf: repeatElement(-1, count: outputs))
                }
                place = Int(next[i])
            }
            entries.append((Int32(place), Int32(w), logP))
        }
        for w in 0..<words.count {
            let listed = words.sounds(w)
            guard let mine = own[w] else {
                if !listed.isEmpty { add(listed, w, 0) }
                continue
            }
            var counts = mine.mapValues { 3 * $0 }
            if !listed.isEmpty { counts[Array(listed), default: 0] += 1 }
            let total = counts.values.reduce(0, +)
            let sorted = counts.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key.lexicographicallyPrecedes($1.key) }
            for (line, n) in sorted.prefix(ways) where n / total >= share && line.allSatisfy({ (2..<outputs).contains(Int($0)) }) {
                add(line, w, log(n / total))
            }
        }
        let places = next.count / outputs
        let score = entries.map { Double(words.single[Int($0.word)]) + $0.logP }
        let sorted = entries.indices.sorted { (entries[$0].place, score[$1], $0) < (entries[$1].place, score[$0], $1) }
        var first = [Int32](repeating: 0, count: places + 1)
        for e in entries { first[Int(e.place) + 1] += 1 }
        for i in 0..<places { first[i + 1] += first[i] }
        var best = [Double](repeating: -1e9, count: places)
        for (e, s) in zip(entries, score) { best[Int(e.place)] = max(best[Int(e.place)], s) }
        for place in stride(from: places - 1, through: 0, by: -1) {     // children come after their parents
            for c in place * outputs ..< (place + 1) * outputs where next[c] >= 0 { best[place] = max(best[place], best[Int(next[c])]) }
        }
        self.next = next
        self.first = first
        self.best = best
        word = sorted.map { entries[$0].word }
        logP = sorted.map { entries[$0].logP }
        self.outputs = outputs
    }
}

/// How much words count against sounds (chosen on held-out recordings).
struct SearchWeights {
    var language = 1.3      // multiplies log P(word)
    var word = 1.0          // added per word: without it fewer, longer words always win
    var own = 0.2           // share of the person's own sentences in P(word | the word before)
    var blank = 1.5         // taken off the blank's log-probability: the network writes too few sounds
}

enum WordSearch {
    private static let space = 1, never = -1e30

    /// One start of a sentence: log P of its sounds so far, ending in a
    /// blank and in a sound; its words' score; its place in the tree and last
    /// output; its words (a hash, and an entry of `told`), and the last two.
    private struct Start {
        var blank = never, sound = never
        var words = 0.0
        var place: Int32 = 0, last: Int32 = 0
        var hash: Int64 = 0
        var told: Int32 = -1
        var before2: Int32 = -1, before: Int32
        var total: Double { add(blank, sound) }
    }

    /// log(exp(a) + exp(b))
    @inline(__always) private static func add(_ a: Double, _ b: Double) -> Double {
        let high = max(a, b), low = min(a, b)
        return low < -1e20 ? high : high + log1p(exp(low - high))
    }

    /// The best sentences for a clip's log-probabilities (steps x outputs).
    ///
    /// - width: starts kept at each step; prune: outputs this far below the
    ///   step's best are not tried; alike: words that sound the same to try.
    static func read(_ logProbs: [Float], tree: SoundTree, words: Trigrams, own: OwnPairs, weights: SearchWeights = .init(),
                     top: Int = 1, width: Int = 400, prune: Double = 11, alike: Int = 6) -> [String] {
        let outputs = tree.outputs, steps = logProbs.count / outputs
        guard steps > 0, logProbs.allSatisfy(\.isFinite) else { return [] }
        let language = weights.language
        func ofWord(_ w: Int32, _ s: Start) -> Double {
            language * own.mixed(words.logP(w, after: s.before2, s.before), w, after: s.before, share: weights.own)
        }
        /// The words that end at a place in the tree, the likeliest first.
        func ending(at place: Int32) -> Range<Int> {
            let from = Int(tree.first[Int(place)])
            return from ..< min(Int(tree.first[Int(place) + 1]), from + alike)
        }

        var starts = [Start(blank: 0, before: words.start)], new: [Start] = []
        var told: [(word: Int32, before: Int32)] = []         // each word and the entry before it
        // Which start has these words, this place and this last output.
        var size = 1
        while size < 2 * width * (outputs + alike + 2) { size *= 2 }
        var table = [Int32](repeating: -1, count: size)
        func slot(_ hash: Int64, _ place: Int32, _ last: Int32) -> Int {
            let key = ((hash &* 1_000_003 &+ Int64(place)) &* 31 &+ Int64(last)) &* -7_046_029_254_386_353_131
            var h = Int(key ^ (key >> 32)) & (size - 1)
            while table[h] >= 0 {
                let s = new[Int(table[h])]
                if s.hash == hash && s.place == place && s.last == last { break }
                h = (h + 1) & (size - 1)
            }
            return h
        }

        var row = [Double](repeating: 0, count: outputs)
        for t in 0..<steps {
            for c in 0..<outputs { row[c] = Double(logProbs[t * outputs + c]) }
            row[0] -= weights.blank
            let floor = row.max()! - prune
            new.removeAll(keepingCapacity: true)
            for h in 0..<size { table[h] = -1 }
            for s in starts {
                let total = s.total
                // A blank, or the last output held: the same start.
                var h = slot(s.hash, s.place, s.last)
                if table[h] < 0 {
                    table[h] = Int32(new.count)
                    var same = s
                    (same.blank, same.sound) = (never, never)
                    new.append(same)
                }
                var q = Int(table[h])
                new[q].blank = add(new[q].blank, total + row[0])
                if s.last > 0 { new[q].sound = add(new[q].sound, s.sound + row[Int(s.last)]) }
                if row[space] >= floor, s.place != 0 {                       // the word must be whole
                    let p = (Int(s.last) == space ? s.blank : total) + row[space]
                    for j in ending(at: s.place) {
                        let w = tree.word[j]
                        let hash = (s.hash &* 1_000_003 &+ Int64(w) &+ 1) &* 6_364_136_223_846_793_005
                        let score = s.words + tree.logP[j] + ofWord(w, s) + weights.word
                        h = slot(hash, 0, Int32(space))
                        if table[h] < 0 {
                            table[h] = Int32(new.count)
                            told.append((w, s.told))
                            new.append(Start(words: score, last: Int32(space), hash: hash, told: Int32(told.count - 1),
                                             before2: s.before, before: w))
                        }
                        q = Int(table[h])
                        new[q].words = max(new[q].words, score)
                        new[q].sound = add(new[q].sound, p)
                    }
                }
                for c in 2..<outputs where row[c] >= floor {
                    let place = tree.next[Int(s.place) * outputs + c]
                    guard place >= 0 else { continue }
                    h = slot(s.hash, place, Int32(c))
                    if table[h] < 0 {
                        table[h] = Int32(new.count)
                        var longer = s
                        (longer.blank, longer.sound, longer.place, longer.last) = (never, never, place, Int32(c))
                        new.append(longer)
                    }
                    q = Int(table[h])
                    // The same sound twice needs a blank between.
                    new[q].sound = add(new[q].sound, (c == Int(s.last) ? s.blank : total) + row[c])
                }
            }
            let score = new.map { $0.total + $0.words + ($0.place > 0 ? language * tree.best[Int($0.place)] : 0) }
            // The best first: where two starts meet, the better one's words count.
            starts = new.indices.sorted { score[$0] > score[$1] }.prefix(width).map { new[$0] }
        }

        // The last word must be whole too.
        var found: [(score: Double, told: Int32, last: Int32)] = []
        for s in starts {
            if s.place == 0 {
                guard s.told >= 0 else { continue }
                found.append((s.total + s.words + language * words.logP(words.end, after: s.before2, s.before), s.told, -1))
            } else {
                for j in ending(at: s.place) {
                    let w = tree.word[j]
                    found.append((s.total + s.words + tree.logP[j] + ofWord(w, s) + weights.word
                                  + language * words.logP(words.end, after: s.before, w), s.told, w))
                }
            }
        }
        var out: [String] = []
        for f in found.sorted(by: { $0.score > $1.score }) where out.count < top {
            var line = f.last < 0 ? [] : [words.word(f.last)], at = f.told
            while at >= 0 {
                line.append(words.word(told[Int(at)].word))
                at = told[Int(at)].before
            }
            let text = line.reversed().joined(separator: " ")
            if !out.contains(text) { out.append(text) }
        }
        return out
    }
}
