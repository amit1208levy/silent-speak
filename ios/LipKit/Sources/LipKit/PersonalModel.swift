// A trained personal model: the network, its alphabet, and how to read with
// it. Mirrors PersonalModel in silentspeak/personal.py.
import Foundation
import MLX
import MLXNN

/// One recording's encoder features: frames x 768 numbers, row by row.
public struct Features: Sendable {
    public let frames: Int
    public let width: Int
    public var values: [Float]

    public init(frames: Int, width: Int = 768, values: [Float]) {
        precondition(values.count == frames * width, "features do not match their shape")
        self.frames = frames
        self.width = width
        self.values = values
    }
}

public struct Sample: Sendable {
    public let features: Features
    public let text: String

    public init(features: Features, text: String) {
        self.features = features
        self.text = text
    }
}

public struct Ranked: Sendable, Equatable {
    public let text: String
    public let nll: Float
    public var p: Float
}

/// How long a sentence of a given length takes this person to say, from
/// their own training recordings: the log of letters per frame, its mean and
/// spread. Reading uses it to set aside sentences far too short or too long
/// for the clip. Without it a model that is still learning favours the
/// shortest sentences (a short sentence needs the fewest confident letters),
/// and reads almost everything as one of them.
public struct LengthPrior: Codable, Sendable, Equatable {
    public let mean: Double
    public let spread: Double

    public init(mean: Double, spread: Double) {
        self.mean = mean
        self.spread = spread
    }

    /// From (letters, frames) of recordings; nil with fewer than 5.
    public init?(_ items: [(letters: Int, frames: Int)]) {
        let r = items.filter { $0.letters > 0 && $0.frames > 0 }.map { log(Double($0.letters) / Double($0.frames)) }
        guard r.count >= 5 else { return nil }
        let m = r.reduce(0, +) / Double(r.count)
        let v = r.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(r.count - 1)
        // Never narrower than this: a person does not always speak at one pace.
        self.init(mean: m, spread: max(0.15, v.squareRoot()))
    }

    /// Added to a candidate's score (in the same units, nats): 0 at this
    /// person's usual pace, growing with the square of the distance from it.
    public func penalty(letters: Int, frames: Int) -> Float {
        guard letters > 0, frames > 0 else { return 0 }
        let z = (log(Double(letters) / Double(frames)) - mean) / spread
        return Float(0.5 * z * z)
    }
}

public enum ModelError: Error {
    case badFile
}

public final class PersonalModel {
    public let vocab: [String]            // vocab[i] is output i + 1; output 0 is blank
    public let head: Head
    /// Set when the model reads sounds (the pronouncer's vocab), not letters.
    public let pronouncer: Pronouncer?
    public var version: Int
    /// This person's pace, for reading; nil until known.
    public var lengthPrior: LengthPrior?
    /// How free reading weighs words against letters, tuned on the
    /// held-back recordings; nil until tuned (then the standard weights).
    public var freeWeights: FreeReadingWeights?

    public init(vocab: [String], head: Head, version: Int = 0, lengthPrior: LengthPrior? = nil,
                pronouncer: Pronouncer? = nil) {
        self.vocab = vocab
        self.head = head
        self.pronouncer = pronouncer
        self.version = version
        self.lengthPrior = lengthPrior
        head.train(false)
    }

    /// Every character of the texts, space first, so letters start at index 1.
    public static func buildVocab<S: Sequence>(_ texts: S) -> [String] where S.Element == String {
        var chars = Set<String>()
        for t in texts { for s in TextNorm.normalize(t).unicodeScalars { chars.insert(String(s)) } }
        chars.remove(" ")
        return [" "] + chars.sorted { Array($0.unicodeScalars)[0].value < Array($1.unicodeScalars)[0].value }
    }

    /// What the model learns to see in a text: its letters, or its sounds.
    public func spelled(_ text: String) -> String {
        pronouncer?.sounds(of: text) ?? TextNorm.normalize(text)
    }

    public func encode(_ text: String) -> [Int] {
        var idx = [String: Int]()
        for (i, c) in vocab.enumerated() { idx[c] = i + 1 }
        return spelled(text).unicodeScalars.compactMap { idx[String($0)] }
    }

    /// Log-probabilities of every output at every frame: (T, outputs).
    public func logProbs(_ f: Features) -> MLXArray {
        Compute.run {
            let x = MLXArray(f.values, [1, f.frames, f.width])
            let lp = head(x, lengths: [f.frames])[0]
            eval(lp)
            return lp
        }
    }

    /// Greedy CTC: the best output at each frame, repeats merged, blanks dropped.
    public func decode(_ lp: MLXArray) -> String {
        let best = Compute.run { argMax(lp, axis: -1).asArray(Int32.self) }
        var out = "", prev: Int32 = 0
        for b in best {
            if b != prev && b != 0 { out += vocab[Int(b) - 1] }
            prev = b
        }
        return out.trimmingCharacters(in: .whitespaces)
    }

    public func read(_ f: Features) -> String { decode(logProbs(f)) }

    /// Free reading: the best sentences of real words (see FreeReading).
    /// `words` must have been made with this model's vocab.
    public func freeRead(_ lp: MLXArray, words: WordModel, top: Int = 1, weights: FreeReadingWeights? = nil) -> [String] {
        let flat = Compute.run { lp.asArray(Float.self) }
        return FreeReading.read(flat, outputs: lp.dim(1), words: words,
                                weights: weights ?? freeWeights ?? .standard, top: top)
    }

    /// Picks the free-reading weights that read these recordings best.
    public func tuneFreeReading(_ items: [Sample], words: WordModel) {
        let prepared = items.map { s -> (logProbs: [Float], outputs: Int, text: String) in
            let lp = logProbs(s.features)
            return (Compute.run { lp.asArray(Float.self) }, lp.dim(1), s.text)
        }
        if let w = FreeReading.tune(prepared, words: words) { freeWeights = w }
    }

    /// The pace of these recordings, for `lengthPrior`.
    public func lengthPrior(of samples: [(text: String, frames: Int)]) -> LengthPrior? {
        LengthPrior(samples.map { (encode($0.text).count, $0.frames) })
    }

    /// Score each candidate sentence by how likely the model finds it, with
    /// sentences far too short or too long for the clip set back (see
    /// LengthPrior); the best first, with its probability among the candidates.
    public func rank(_ f: Features, candidates: [String], top: Int = 3, logProbs given: MLXArray? = nil) -> [Ranked] {
        let lp = given ?? logProbs(f)
        let frames = lp.dim(0)
        var seen = Set<String>()
        let cands = candidates.filter { seen.insert($0).inserted }
            .map { ($0, encode($0)) }
            .filter { !$0.1.isEmpty && $0.1.count <= frames }
        var out = [Ranked]()
        for start in stride(from: 0, to: cands.count, by: 256) {
            let chunk = Array(cands[start..<min(start + 256, cands.count)])
            let tg = CTCTargets(targets: chunk.map(\.1), inputLengths: Array(repeating: frames, count: chunk.count), frames: frames)
            let nll = Compute.run {
                let batch = broadcast(expandedDimensions(lp, axis: 0), to: [chunk.count, frames, lp.dim(1)])
                return CTC.nll(batch, tg).asArray(Float.self)
            }
            for (c, v) in zip(chunk, nll) where v.isFinite && v < 1e8 {
                let score = v + (lengthPrior?.penalty(letters: c.1.count, frames: frames) ?? 0)
                out.append(Ranked(text: c.0, nll: score, p: 0))
            }
        }
        out.sort { $0.nll < $1.nll }
        if let best = out.first?.nll {
            let w = out.map { exp(Double(best - $0.nll)) }
            let total = w.reduce(0, +)
            for i in out.indices { out[i].p = Float((w[i] / total * 1000).rounded() / 1000) }
        }
        return Array(out.prefix(top))
    }

    // MARK: saving

    public func toData() throws -> Data {
        let arrays = Dictionary(uniqueKeysWithValues: head.parameters().flattened())
        let vocabJSON = String(decoding: try JSONEncoder().encode(vocab), as: UTF8.self)
        var meta = [
            "vocab": vocabJSON, "version": String(version),
            "input": String(head.inputSize), "hidden": String(head.hiddenSize),
        ]
        if let p = pronouncer {
            meta["units"] = "sounds"
            meta["language"] = p.language.rawValue
        }
        if let p = lengthPrior {
            meta["lengthMean"] = String(p.mean)
            meta["lengthSpread"] = String(p.spread)
        }
        if let w = freeWeights {
            meta["freeWeight"] = String(w.weight)
            meta["freeBonus"] = String(w.bonus)
        }
        return try saveToData(arrays: arrays, metadata: meta)
    }

    /// A model of sounds needs the pronouncer it was trained with.
    public static func from(data: Data, pronouncer: Pronouncer? = nil) throws -> PersonalModel {
        let (arrays, meta) = try loadArraysAndMetadata(data: data)
        guard let v = meta["vocab"], let vocab = try? JSONDecoder().decode([String].self, from: Data(v.utf8)),
              let input = Int(meta["input"] ?? ""), let hidden = Int(meta["hidden"] ?? "")
        else { throw ModelError.badFile }
        let sounds = meta["units"] == "sounds"
        if sounds && pronouncer == nil { throw ModelError.badFile }
        // A model of another language's sounds (models before English: Hebrew).
        if sounds, let p = pronouncer, (meta["language"] ?? Language.hebrew.rawValue) != p.language.rawValue {
            throw ModelError.badFile
        }
        let head = Head(outputs: vocab.count + 1, inputSize: input, hiddenSize: hidden)
        try head.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
        Compute.run { eval(head) }
        let prior = Double(meta["lengthMean"] ?? "").flatMap { m in
            Double(meta["lengthSpread"] ?? "").map { LengthPrior(mean: m, spread: $0) }
        }
        let model = PersonalModel(vocab: vocab, head: head, version: Int(meta["version"] ?? "") ?? 0, lengthPrior: prior,
                                  pronouncer: sounds ? pronouncer : nil)
        if let w = Float(meta["freeWeight"] ?? ""), let b = Float(meta["freeBonus"] ?? "") {
            model.freeWeights = FreeReadingWeights(weight: w, bonus: b)
        }
        return model
    }
}

public struct Evaluation: Sendable, Codable, Equatable {
    public var n: Int
    public var cer: Double
    public var wer: Double
    public var sentenceAccuracy: Double?
    /// Error rates of free reading (real words, any sentence); nil when not measured.
    public var freeWER: Double? = nil
    public var freeCER: Double? = nil
}

extension PersonalModel {
    /// Corpus error rates of what the model sees (letters or sounds, and
    /// words of them), of free reading, and how often the right sentence is
    /// picked from the candidates.
    public func evaluate(_ items: [Sample], candidates: [String]? = nil, words: WordModel? = nil) -> Evaluation? {
        guard !items.isEmpty else { return nil }
        var ce = 0, cn = 0, we = 0, wn = 0, hit = 0, fwe = 0, fwn = 0, fce = 0, fcn = 0
        for s in items {
            let lp = logProbs(s.features)
            let hyp = decode(lp), ref = spelled(s.text)
            var (e, n) = TextNorm.errors(ref: ref, hyp: hyp, words: false); ce += e; cn += n
            (e, n) = TextNorm.errors(ref: ref, hyp: hyp, words: true); we += e; wn += n
            if let candidates, let r = rank(s.features, candidates: candidates, top: 1, logProbs: lp).first,
               TextNorm.normalize(r.text) == TextNorm.normalize(s.text) {
                hit += 1
            }
            if let words {
                let free = freeRead(lp, words: words).first ?? ""
                // Words and letters of the text, whatever the model sees.
                (e, n) = TextNorm.errors(ref: s.text, hyp: free, words: true); fwe += e; fwn += n
                (e, n) = TextNorm.errors(ref: s.text, hyp: free, words: false); fce += e; fcn += n
            }
        }
        return Evaluation(n: items.count, cer: Double(ce) / Double(cn), wer: Double(we) / Double(wn),
                          sentenceAccuracy: candidates == nil ? nil : Double(hit) / Double(items.count),
                          freeWER: words == nil ? nil : Double(fwe) / Double(fwn),
                          freeCER: words == nil ? nil : Double(fce) / Double(fcn))
    }
}
