// How text sounds, in Hebrew or English. Lips show sounds, not spelling:
// Hebrew is written without most of its vowels, though they are the most
// visible part of speech, and several letters sound alike (כ and ח, ט and ת,
// ס and שׂ); English spelling is far from its sounds. A reading model that
// learns sounds learns what the lips show; free reading turns the sounds
// back into words with the dictionary.
import Foundation

/// The language a personal model reads. Each has its own recordings,
/// sentences, dictionary and model.
public enum Language: String, Codable, CaseIterable, Sendable {
    case hebrew = "he"
    case english = "en"

    /// Whether a normalised (TextNorm) character is a letter of the language.
    public func isLetter(_ s: Unicode.Scalar) -> Bool {
        switch self {
        case .hebrew: return (0x05D0...0x05EA).contains(s.value)
        case .english: return ("a"..."z").contains(s)
        }
    }

    public var isRTL: Bool { self == .hebrew }
}

public final class Pronouncer: @unchecked Sendable {
    /// The Hebrew sounds, one character each (the same list as ios/tools/make_sounds.py).
    public static let sounds: [String] = "aeioubvgdhzχtjklmnspfʦrʃʤʧʒw".map(String.init)
    /// A Hebrew reading model's outputs: a space between words, then the sounds.
    public static let vocab: [String] = [" "] + sounds
    /// The English sounds: the CMU dictionary's phonemes, one character each,
    /// diphthongs too (the same list as ios/tools/make_en_sounds.py).
    public static let englishSounds: [String] = "ɑæʌəɔɷɐɛɝɘɪiɵɞʊubʧdðfghʤklmnŋprsʃtθvwjzʒ".map(String.init)
    public static let englishVocab: [String] = [" "] + englishSounds

    public let language: Language
    /// This language's reading model outputs.
    public var vocab: [String] { language == .english ? Self.englishVocab : Self.vocab }

    /// Normalised word (TextNorm) to its sounds.
    let lexicon: [String: String]

    /// - text: he_sounds.txt (en_sounds.txt), "word sounds" per line, # for comments.
    public init(text: String, language: Language = .hebrew) {
        self.language = language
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

    /// The sounds of one normalised word: from the dictionary, else (Hebrew)
    /// as a prefix (ו, ה, ב, ל…) and a word of the dictionary, else guessed
    /// from its letters.
    public func word(_ w: String) -> String {
        if let s = lexicon[w] { return s }
        if language == .english { return Self.guessEnglish(Array(w)) }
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

    /// Sounds as shown to the person: Hebrew in Latin letters (shalom), English
    /// in IPA with its diphthongs written out.
    public func shown(_ sounds: String) -> String {
        language == .english ? Self.englishShown(sounds) : Self.romanized(sounds)
    }

    public static func englishShown(_ sounds: String) -> String {
        let two: [Character: String] = ["ɷ": "aʊ", "ɐ": "aɪ", "ɘ": "eɪ", "ɵ": "oʊ", "ɞ": "ɔɪ"]
        return sounds.map { two[$0] ?? String($0) }.joined()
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

    /// An English word not in the dictionary, from its spelling: a rough
    /// guess (letter pairs first, a silent final e, c and g soft before e,
    /// i and y). Digits are not said.
    static func guessEnglish(_ letters: [Character]) -> String {
        let pairs: [String: String] = [
            "sh": "ʃ", "ch": "ʧ", "th": "θ", "ph": "f", "ng": "ŋ", "ck": "k", "wh": "w", "qu": "kw",
            "ee": "i", "ea": "i", "oo": "u", "ou": "ɷ", "ow": "ɵ", "ai": "ɘ", "ay": "ɘ", "oa": "ɵ",
            "oi": "ɞ", "oy": "ɞ", "au": "ɔ", "aw": "ɔ", "er": "ɝ", "ir": "ɝ", "ur": "ɝ", "ar": "ɑr", "or": "ɔr",
        ]
        let single: [Character: String] = [
            "a": "æ", "b": "b", "d": "d", "e": "ɛ", "f": "f", "h": "h", "i": "ɪ", "j": "ʤ", "k": "k", "l": "l",
            "m": "m", "n": "n", "o": "ɑ", "p": "p", "q": "k", "r": "r", "s": "s", "t": "t", "u": "ʌ", "v": "v",
            "w": "w", "x": "ks", "z": "z",
        ]
        var out = "", i = 0
        while i < letters.count {
            let c = letters[i], next: Character? = i + 1 < letters.count ? letters[i + 1] : nil
            if let n = next, let s = pairs[String([c, n])] {
                out += s
                i += 2
                continue
            }
            let last = i == letters.count - 1
            switch c {
            case "e" where last && letters.count > 2: break                        // silent final e
            case "c": out += next.map { "eiy".contains($0) } == true ? "s" : "k"
            case "g": out += next.map { "eiy".contains($0) } == true ? "ʤ" : "g"
            case "y": out += i == 0 ? "j" : (last ? "i" : "ɪ")
            default: if let s = single[c] { out += s }
            }
            i += 1
        }
        return out
    }
}
