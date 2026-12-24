import Foundation

/// The visual model's own English reader (Auto-AVSR, trained on English
/// talks), after the encoder: it reads English with no recordings of the
/// person at all. The app runs its two parts with Core ML
/// (ios/tools/convert_reader.py); this is the decoding around them, without
/// Core ML, so that it can be tested anywhere.
///
/// The attention decoder writes the sentence one token at a time (the most
/// likely each time); the CTC head's best path is the check: when the
/// decoder repeats itself or does not stop, the CTC head's reading is used.
public struct StockReader: Sendable {
    /// 0 is <blank>, the last is <sos>/<eos>; the rest are SentencePiece
    /// pieces ("▁" starts a word).
    public let tokens: [String]
    public var eos: Int { tokens.count - 1 }
    /// The decoder takes at most this many tokens (convert_reader.py).
    public static let maxTokens = 128

    /// `units`: the authors' unigram5000_units.txt (a piece and its number
    /// on each line, from 1).
    public init(units: String) {
        let pieces = units.split(whereSeparator: \.isNewline)
            .compactMap { $0.split(separator: " ").first.map(String.init) }
        tokens = ["<blank>"] + pieces + ["<eos>"]
    }

    public var isEmpty: Bool { tokens.count <= 2 }

    /// Tokens to words, in small letters.
    public func text(_ ids: [Int]) -> String {
        let joined = ids.compactMap { i -> String? in
            guard i > 0, i < eos, tokens[i] != "<unk>" else { return nil }
            return tokens[i]
        }.joined()
        return joined.replacingOccurrences(of: "\u{2581}", with: " ")
            .split(separator: " ").joined(separator: " ").lowercased()
    }

    /// The CTC best path (one token per frame) to tokens: repeats merged,
    /// blanks dropped.
    public static func collapse(_ best: [Int]) -> [Int] {
        var out: [Int] = []
        var previous = -1
        for b in best {
            if b != previous, b != 0 { out.append(b) }
            previous = b
        }
        return out
    }

    /// Reads a clip. `best`: the CTC head's best token per frame. `step`:
    /// the decoder, the tokens so far (starting with <sos>) to the
    /// log-probabilities of the next.
    public func read(ctc best: [Int], step: ([Int]) throws -> [Float]) rethrows -> String {
        let fromCTC = Self.collapse(best).filter { $0 < eos }
        let limit = min(Self.maxTokens - 1, max(8, fromCTC.count * 2 + 4))
        var ys = [eos]
        var ended = false
        for _ in 0..<limit {
            let logp = try step(ys)
            var next = 0
            var top = -Float.infinity
            for (i, v) in logp.enumerated() where v > top {
                top = v
                next = i
            }
            if next == eos {
                ended = true
                break
            }
            ys.append(next)
            if Self.looping(Array(ys.dropFirst())) { break }
        }
        let fromDecoder = Array(ys.dropFirst())
        if !ended || (fromDecoder.isEmpty && !fromCTC.isEmpty) { return text(fromCTC) }
        return text(fromDecoder)
    }

    /// The last one to four tokens said three times in a row: the decoder
    /// is stuck.
    static func looping(_ ys: [Int]) -> Bool {
        let c = ys.count
        for n in 1...4 where c >= 3 * n {
            let a = ys[(c - n)..<c], b = ys[(c - 2 * n)..<(c - n)], d = ys[(c - 3 * n)..<(c - 2 * n)]
            if a.elementsEqual(b), b.elementsEqual(d) { return true }
        }
        return false
    }
}
