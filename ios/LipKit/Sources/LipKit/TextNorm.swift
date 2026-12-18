// Text normalisation and accuracy metrics: the same rules as
// silentspeak/textnorm.py, so the phone and the computer agree on what
// counts as an error.
import Foundation

public enum TextNorm {
    /// Letters, digits and single spaces; Hebrew niqqud, cantillation and
    /// geresh removed; lower case. Final letter forms are kept.
    public static func normalize(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        for s in text.precomposedStringWithCanonicalMapping.lowercased().unicodeScalars {
            let v = s.value
            if (0x0591...0x05C7).contains(v) { continue }                 // niqqud and cantillation
            if [0x05F3, 0x05F4, 0x27, 0x22].contains(v) { continue }        // geresh, gershayim, quotes
            out.append(isAlnum(s) || s.properties.isWhitespace ? s : " ")
        }
        return String(out).split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }

    /// Python's str.isalnum for one code point: a letter or a number.
    static func isAlnum(_ s: Unicode.Scalar) -> Bool {
        switch s.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter,
             .decimalNumber, .letterNumber, .otherNumber:
            return true
        default:
            return false
        }
    }

    public static func isRTL(_ text: String) -> Bool {
        text.unicodeScalars.contains { (0x0590...0x05FF).contains($0.value) }
    }

    static func edits<T: Equatable>(_ a: [T], _ b: [T]) -> Int {
        var prev = Array(0...b.count)
        for (i, x) in a.enumerated() {
            var cur = [i + 1] + Array(repeating: 0, count: b.count)
            for (j, y) in b.enumerated() {
                cur[j + 1] = min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (x == y ? 0 : 1))
            }
            prev = cur
        }
        return prev[b.count]
    }

    /// (edit count, reference length), for corpus-level error rates.
    public static func errors(ref: String, hyp: String, words: Bool) -> (Int, Int) {
        let r = normalize(ref), h = normalize(hyp)
        if words {
            let a = r.split(separator: " ").map(String.init), b = h.split(separator: " ").map(String.init)
            return (edits(a, b), max(a.count, 1))
        }
        let a = Array(r.unicodeScalars), b = Array(h.unicodeScalars)
        return (edits(a, b), max(a.count, 1))
    }

    public static func cer(ref: String, hyp: String) -> Double {
        let (e, n) = errors(ref: ref, hyp: hyp, words: false)
        return Double(e) / Double(n)
    }

    public static func wer(ref: String, hyp: String) -> Double {
        let (e, n) = errors(ref: ref, hyp: hyp, words: true)
        return Double(e) / Double(n)
    }
}

/// zlib's CRC-32, used to split sentences and recordings the same way on
/// every device.
public enum CRC32 {
    static let table: [UInt32] = (0..<256).map { i -> UInt32 in
        var c = UInt32(i)
        for _ in 0..<8 { c = (c & 1) != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
        return c
    }

    public static func of(_ text: String) -> UInt32 {
        var c: UInt32 = 0xFFFF_FFFF
        for b in Array(text.utf8) { c = table[Int((c ^ UInt32(b)) & 0xFF)] ^ (c >> 8) }
        return c ^ 0xFFFF_FFFF
    }
}

public enum Split {
    /// Percent of the sentence bank kept for testing only.
    public static let testShare: UInt32 = 15

    /// Sentences used only to measure accuracy, never to train.
    public static func isTestSentence(_ text: String) -> Bool {
        CRC32.of(TextNorm.normalize(text)) % 100 < testShare
    }

    /// A fixed tenth of training recordings is held back to pick the best model.
    public static func isDev(_ recordingID: String) -> Bool {
        CRC32.of(recordingID) % 10 == 0
    }
}
