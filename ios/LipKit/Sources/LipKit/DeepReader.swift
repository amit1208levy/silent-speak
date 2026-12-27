// One person's deep model, ready to read on the phone: the network
// (DeepNetwork), the search for sentences of any words (WordSearch), and the
// choice from known sentences. The same as DeepReader in silentspeak/deep.py.
import Foundation
import MLX

/// What a person's model file says about itself, and the sentences it
/// learned from. The file comes from outside the app: it is checked here
/// before anything else reads it.
public struct DeepCard: Sendable {
    public let name: String
    /// The recordings it learned from, and when.
    public let clips: Int
    public let minutes: Double
    public let trained: String
    public let sentences: [String]
    /// How the person says words: word -> its sounds -> how often.
    let said: [String: [String: Double]]
    let encoder: String

    static let kind = "silent speak deep reader for the phone"

    public init(_ file: Data) throws { try self.init(Tensors(file)) }

    init(_ file: Tensors) throws {
        struct About: Decodable { let clips: Int, minutes: Double, trained: String }
        func read<T: Decodable>(_ key: String) throws -> T {
            guard let text = file.notes[key], let value = try? JSONDecoder().decode(T.self, from: Data(text.utf8))
            else { throw ModelError.badFile }
            return value
        }
        guard file.notes["kind"] == Self.kind, file.notes["format"] == "1", file.notes["language"] == Language.hebrew.rawValue,
              file.notes["sounds"] == Pronouncer.sounds.joined(), let encoder = file.notes["encoder"]
        else { throw ModelError.badFile }
        let about: About = try read("about")
        let plain = { (s: String) in String(String.UnicodeScalarView(s.unicodeScalars.filter { !CharacterSet.controlCharacters.contains($0) })) }
        name = String(plain(file.notes["name"] ?? "").prefix(60))
        (clips, minutes, trained) = (about.clips, about.minutes, String(plain(about.trained).prefix(20)))
        sentences = try read("sentences")
        said = try read("said")
        self.encoder = encoder
    }
}

public final class DeepReader: @unchecked Sendable {
    public struct Reading: Sendable {
        /// The sounds the network writes by itself.
        public let sounds: String
        /// The best sentence of any words.
        public let free: String?
        /// The known sentences that fit best.
        public let closest: [Ranked]
        /// Whether the first of them is surely what was said.
        public let sure: Bool
        /// When a whisper was heard too: whether it was theirs (see Ear).
        public var heard: Heard? = nil
    }

    /// What a transcriber wrote of the sound under a clip, checked against the lips.
    public struct Heard: Equatable, Sendable {
        /// As the transcriber wrote it.
        public let text: String
        /// The lips can have said it. If not, it was someone else, or noise,
        /// and only the lips count.
        public let fits: Bool
        /// The known sentence that it was, if it was one.
        public let known: String?
        /// What was said, by the sound and the lips together; nil when the
        /// sound does not count.
        public var said: String? { fits ? known ?? text : nil }
    }

    public let card: DeepCard
    private let network: DeepNetwork
    private let words: Trigrams
    private let tree: SoundTree
    private let own: OwnPairs
    private let pronouncer: Pronouncer
    /// False on a device whose GPU did not pass the file's check.
    let gpu: Bool

    /// - person: the file `python -m silentspeak.deep phone` makes.
    /// - encoder, words: the files of the app's build (silentspeak/phone.py).
    ///
    /// Throws when the file is not a model this app can read, when neither
    /// the GPU nor the CPU computes with it what the computer that made it
    /// did, or when iOS refuses the work (the app left the screen).
    public init(person: Data, encoder: URL, words: URL, pronouncer: Pronouncer, type: DType = .float16) throws {
        let file = try Tensors(person), card = try DeepCard(file)
        let published = try Tensors(Data(contentsOf: encoder, options: .alwaysMapped))
        guard published.notes["encoder"] == card.encoder else { throw ModelError.badFile }
        let network = try DeepNetwork(person: file, encoder: published, type: type)
        guard network.outputs == Pronouncer.vocab.count + 1 else { throw ModelError.badFile }
        gpu = try Compute.check { try Self.works(network, file) }
        self.card = card
        self.network = network
        self.words = try Trigrams(words)
        self.pronouncer = pronouncer
        tree = SoundTree(self.words, said: card.said.mapValues { said in
            Dictionary(said.map { (Self.line($0.key).map(UInt8.init), $0.value) }, uniquingKeysWith: +)
        }, outputs: network.outputs)
        own = OwnPairs(card.sentences, self.words)
    }

    /// The largest difference allowed in the check, in any probability.
    static let tolerance: Float = 0.1

    /// Whether this device computes for the file's drawing of a mouth what
    /// the computer that made the file did.
    private static func works(_ network: DeepNetwork, _ file: Tensors) throws -> Bool {
        let side = MouthCrop.size * MouthCrop.size
        guard let shape = file.shape("check.mouth"), shape.count == 3, shape[0] <= 100, shape[1] * shape[2] == side
        else { throw ModelError.badFile }
        let mouth = try file.bytes("check.mouth")
        let reads = try file.array("check.reads", [shape[0] * network.steps, network.outputs]).asArray(Float.self)
        let mine = try network.logProbs((0..<shape[0]).map { [UInt8](mouth[$0 * side ..< ($0 + 1) * side]) })
        return zip(mine, reads).allSatisfy { abs(exp($0) - exp($1)) < tolerance }      // false for not-a-number too
    }

    /// The log-probability of every sound at every step, row by row. Throws
    /// when the device refuses the work (the app left the screen).
    public func logProbs(_ crops: [[UInt8]]) throws -> [Float] {
        try Compute.run(gpu: gpu) { try network.logProbs(crops) }
    }

    /// - known: sentences to choose from, beside the ones the model learned from.
    /// - heard: what a transcriber wrote of a whisper's sound, if there was one.
    public func read(_ crops: [[UInt8]], known: [String], heard: String? = nil, top: Int = 3) throws -> Reading {
        read(try logProbs(crops), known: known, heard: heard, top: top)
    }

    func read(_ logProbs: [Float], known: [String], heard: String? = nil, top: Int = 3) -> Reading {
        let itself = Fit.best(logProbs, outputs: network.outputs)
        let sentences = (known + card.sentences).map { ($0, Self.line(pronouncer.sounds(of: $0))) }
        let (closest, sure) = Fit.closest(logProbs, outputs: network.outputs, itself: itself, to: sentences, top: top)
        let checked = heard.flatMap { text in
            TextNorm.normalize(text).isEmpty ? nil
                : Ear.check(text, Self.line(pronouncer.sounds(of: text)), logProbs, outputs: network.outputs, itself: itself,
                            sure: sure ? closest.first?.text : nil, sentences: sentences)
        }
        return Reading(sounds: itself.map { Pronouncer.vocab[$0 - 1] }.joined().trimmingCharacters(in: .whitespaces),
                       free: WordSearch.read(logProbs, tree: tree, words: words, own: own).first, closest: closest, sure: sure, heard: checked)
    }

    private static let numbers = Dictionary(uniqueKeysWithValues: Pronouncer.vocab.enumerated().map { (Character($1), $0 + 1) })

    /// Sounds as the network's outputs.
    private static func line(_ sounds: String) -> [Int] { sounds.compactMap { numbers[$0] } }
}

/// How well whole sentences fit a clip.
enum Fit {
    /// How well a known sentence must fit to be surely the one said.
    static let sure = -0.75

    /// The outputs the network writes by itself: the best at each step.
    static func best(_ logProbs: [Float], outputs: Int) -> [Int] {
        var out: [Int] = [], last = 0
        for t in 0..<logProbs.count / outputs {
            let row = logProbs[t * outputs ..< (t + 1) * outputs]
            let c = row.indices.max { row[$0] < row[$1] }! - row.startIndex
            if c != last && c != 0 { out.append(c) }
            last = c
        }
        return out
    }

    /// Of these sentences, the ones the lips fit best, far surer than free
    /// reading when one of them was said. Whether it is shows in log P of its
    /// sounds, a sound: how far it is below the ones the network writes by
    /// itself, and how far above the second best sentence.
    static func closest(_ logProbs: [Float], outputs: Int, itself: [Int], to sentences: [(text: String, line: [Int])],
                        top: Int) -> (closest: [Ranked], sure: Bool) {
        let p = logProbs.map { exp(Double($0)) }, steps = p.count / outputs
        var seen = Set<String>()
        var fits: [(text: String, sounds: Int, against: Double)] = []
        for (text, line) in sentences where !line.isEmpty && line.count < steps && seen.insert(TextNorm.normalize(text)).inserted {
            let against = unlikely(p, outputs: outputs, line)
            if against.isFinite { fits.append((text, line.count, against)) }
        }
        fits.sort { $0.against < $1.against }
        guard let first = fits.first, !itself.isEmpty else { return ([], false) }
        let size = Double(first.sounds)
        let ahead = fits.count > 1 ? (fits[1].against - first.against) / size : 0
        let total = fits.reduce(0) { $0 + exp(first.against - $1.against) }
        return (fits.prefix(top).map { Ranked(text: $0.text, nll: Float($0.against), p: Float(exp(first.against - $0.against) / total)) },
                (unlikely(p, outputs: outputs, itself) - first.against) / size + 1.5 * min(1, ahead) > sure)
    }

    /// -log P of a line of outputs, by CTC, from every output's probability
    /// at every step.
    static func unlikely(_ p: [Double], outputs: Int, _ line: [Int]) -> Double {
        // Where the line can be: before, on or after each of its outputs
        // (0: before all, 1: on the first, 2: after it…). Two empty places in
        // front, so that the first ones need no special case.
        let count = 2 * line.count + 1
        var at = [Double](repeating: 0, count: count + 2)
        at[1] = 1                                             // as if a blank came before the clip
        var log_ = 0.0
        return at.withUnsafeMutableBufferPointer { at in
            p.withUnsafeBufferPointer { p in
                for t in 0..<p.count / outputs {
                    let row = t * outputs, blank = p[row]
                    var total = 0.0
                    for k in stride(from: count + 1, through: 2, by: -1) {
                        let on = k % 2 == 1                   // on an output, not between two
                        var v = at[k] + at[k - 1]
                        if on, k == 3 || line[(k - 3) / 2] != line[(k - 5) / 2] { v += at[k - 2] }
                        v *= on ? p[row + line[(k - 3) / 2]] : blank
                        at[k] = v
                        total += v
                    }
                    at[1] = 0
                    guard total > 0 else { return Double.infinity }
                    log_ += log(total)
                    for k in 2..<count + 2 { at[k] /= total }
                }
                return -(log(at[count] + at[count + 1]) + log_)
            }
        }
    }
}
