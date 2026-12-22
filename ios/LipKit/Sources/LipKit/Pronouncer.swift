// How Hebrew text sounds. Lips show sounds, not spelling: Hebrew is written
// without most of its vowels, though they are the most visible part of
// speech, and several letters sound alike (כ and ח, ט and ת, ס and שׂ). A
// reading model that learns sounds learns what the lips show; free reading
// turns the sounds back into words with the dictionary.
import Foundation

public final class Pronouncer: @unchecked Sendable {
    /// The sounds, one character each (the same list as ios/tools/make_sounds.py).
    public static let sounds: [String] = "aeioubvgdhzχtjklmnspfʦrʃʤʧʒw".map(String.init)
    /// A reading model's outputs: a space between words, then the sounds.
    public static let vocab: [String] = [" "] + sounds

    /// Normalised word (TextNorm) to its sounds.
    let lexicon: [String: String]

    /// - text: he_sounds.txt, "word sounds" per line, # for comments.
    public init(text: String) {
        var lexicon = [String: String]()
        for line in text.split(whereSeparator: \.isNewline) where !line.hasPrefix("#") {
            let parts = line.split(separator: " ")
            guard parts.count == 2 else { continue }
            lexicon[String(parts[0])] = String(parts[1])
        }
        self.lexicon = lexicon
    }

    public var isEmpty: Bool { lexicon.isEmpty }

    /// The sounds of a text: its words' sounds with a space between.
    public func sounds(of text: String) -> String {
        TextNorm.normalize(text).split(separator: " ").map { word(String($0)) }
            .filter { !$0.isEmpty }.joined(separator: " ")
    }

    /// The sounds of one normalised word: from the dictionary, else as a
    /// prefix (ו, ה, ב, ל…) and a word of the dictionary, else guessed
    /// from its letters.
    public func word(_ w: String) -> String {
        if let s = lexicon[w] { return s }
        let letters = Array(w)
        for k in 1...3 where letters.count - k >= 2 {
            let head = letters[..<k]
            guard head.allSatisfy({ Self.prefix[$0] != nil }) else { break }
            if let rest = lexicon[String(letters[k...])] {
                return head.map { Self.prefix[$0]! }.joined() + rest
            }
        }
        return Self.guess(letters)
    }

    /// Sounds in Latin letters, for showing them: shalom, not ʃalom.
    public static func romanized(_ sounds: String) -> String {
        let latin: [Character: String] = ["χ": "ch", "ʃ": "sh", "ʦ": "ts", "ʤ": "dj", "ʧ": "tsh", "ʒ": "zh", "j": "y"]
        return sounds.map { latin[$0] ?? String($0) }.joined()
    }

    /// How a one-letter prefix is most often said.
    static let prefix: [Character: String] = ["ו": "ve", "ה": "ha", "ב": "be", "ל": "le", "מ": "mi", "ש": "ʃe", "כ": "ke"]

    static let plain: [Character: String] = [
        "ג": "g", "ד": "d", "ז": "z", "ח": "χ", "ט": "t", "ל": "l", "מ": "m", "ם": "m", "נ": "n", "ן": "n",
        "ס": "s", "צ": "ʦ", "ץ": "ʦ", "ק": "k", "ר": "r", "ש": "ʃ", "ת": "t", "ך": "χ", "ף": "f",
    ]
    static let latin: [Character: String] = [
        "a": "a", "b": "b", "c": "k", "d": "d", "e": "e", "f": "f", "g": "g", "h": "h", "i": "i", "j": "ʤ",
        "k": "k", "l": "l", "m": "m", "n": "n", "o": "o", "p": "p", "q": "k", "r": "r", "s": "s", "t": "t",
        "u": "u", "v": "v", "w": "w", "x": "ks", "y": "j", "z": "z",
    ]

    /// A word not in the dictionary, from its letters alone: ו and י as
    /// vowels between letters, an a between two consonants, א and ע silent
    /// but at the start. Digits are not said.
    static func guess(_ letters: [Character]) -> String {
        var out = "", lastWasConsonant = false
        func consonant(_ s: String) {
            if lastWasConsonant { out += "a" }
            out += s
            lastWasConsonant = true
        }
        func vowel(_ s: String) {
            out += s
            lastWasConsonant = false
        }
        for (i, c) in letters.enumerated() {
            let first = i == 0, last = i == letters.count - 1
            switch c {
            case "א", "ע":
                if first { vowel("a") }
            case "ב": consonant(first ? "b" : "v")
            case "כ": consonant(first ? "k" : "χ")
            case "פ": consonant(first ? "p" : "f")
            case "ה":
                if last { if lastWasConsonant { vowel("a") } } else { consonant("h") }
            case "ו":
                if first || (i > 0 && letters[i - 1] == "ו") { consonant("v") }
                else if !(i + 1 < letters.count && letters[i + 1] == "ו") { vowel("o") }
            case "י":
                if first || (i > 0 && letters[i - 1] == "י") { consonant("j") }
                else if !(i + 1 < letters.count && letters[i + 1] == "י") { vowel("i") }
            default:
                if let s = plain[c] { consonant(s) }
                else if let s = latin[c] {
                    // Latin letters spell their vowels: none is added.
                    out += s
                    lastWasConsonant = false
                }
            }
        }
        return out
    }
}
