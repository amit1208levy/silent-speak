import Foundation

/// What the keys do to the text beside putting letters into it, as the
/// iPhone's own keyboard does: a word is corrected when it ends, two spaces
/// make a full stop, a sentence begins with a capital. It is told what stands
/// before the cursor and answers with what to change there; it keeps nothing
/// but the last word it changed.
public struct Typist: Sendable {
    /// Delete so many characters, then write.
    public struct Edit: Equatable, Sendable {
        public var delete = 0
        public var insert = ""
        public init(delete: Int = 0, insert: String = "") {
            self.delete = delete
            self.insert = insert
        }
    }

    /// What the text box asks for.
    public enum Capitals: Sendable { case none, words, sentences, all }

    /// The correction just made, to take back.
    private var changed: (from: String, to: String)?
    /// The last thing typed was a space, and when; or one that came with a
    /// word from the bar, which a comma takes the place of.
    private var space: (at: Date, own: Bool)?

    public init() {}

    private static let ends: Set<Character> = [".", ",", "?", "!", ":", ";", ")"]
    private static let opens = CharacterSet(charactersIn: "([{\"“„'‘")

    /// The word that the cursor stands at the end of; empty when it is not at
    /// one, or it is no plain word (a link, a number, an abbreviation with quotes).
    public static func word(before text: String?) -> String {
        guard let text, let last = text.last, !last.isWhitespace else { return "" }
        let token = text.split(omittingEmptySubsequences: false) { $0.isWhitespace || $0 == "-" || $0 == "־" }.last ?? ""
        let word = String(token).trimmingPrefix { opens.contains($0) }
        return word.allSatisfy { $0.isLetter || $0 == "'" || $0 == "’" } ? word : ""
    }

    /// The word that a space ended just before the cursor; "" where a sentence
    /// begins, and nil inside a word or after a mark that ends none.
    public static func last(before text: String?) -> String? {
        guard let text, let end = text.last else { return "" }
        guard end.isWhitespace else { return nil }
        if end.isNewline { return "" }
        let said = String(text.reversed().drop { $0.isWhitespace }.reversed())
        guard let c = said.last else { return "" }
        if ".?!".contains(c) { return "" }
        let word = word(before: said)
        return word.isEmpty ? nil : word
    }

    /// A letter or a mark. `corrected`: what the word before is changed to
    /// when a mark ends it.
    public mutating func press(_ key: String, before: String?, corrected: (String) -> String?) -> Edit {
        defer { space = nil }
        guard let c = key.first, Self.ends.contains(c) else {
            changed = nil
            return Edit(insert: key)
        }
        // "word ," is "word,"
        if space?.own == true, before?.last == " " { return Edit(delete: 1, insert: key) }
        return end(before, with: key, corrected)
    }

    public mutating func space(before: String?, now: Date, corrected: (String) -> String?) -> Edit {
        let last = space
        space = (now, false)
        if let last, before?.last == " " {
            // The one that came with the word is the one that was meant.
            if last.own { return Edit() }
            // Two quick ones end the sentence.
            if now.timeIntervalSince(last.at) < 0.8, let c = before?.dropLast().last, c.isLetter || c.isNumber || c == "\"" || c == ")" || c == "'" {
                space = nil
                return Edit(delete: 1, insert: ". ")
            }
        }
        return end(before, with: " ", corrected)
    }

    public mutating func newline(before: String?, corrected: (String) -> String?) -> Edit {
        space = nil
        return end(before, with: "\n", corrected)
    }

    private mutating func end(_ before: String?, with key: String, _ corrected: (String) -> String?) -> Edit {
        changed = nil
        let word = Self.word(before: before)
        guard !word.isEmpty, let to = corrected(word), to != word else { return Edit(insert: key) }
        changed = (word, to)
        return Edit(delete: word.count, insert: to + key)
    }

    /// A word from the bar, in place of the one being typed.
    public mutating func take(_ word: String, before: String?, now: Date) -> Edit {
        // The word as it was typed, before it was corrected.
        if let changed, word == changed.from, let after = back(before) {
            self.changed = nil
            space = nil
            return Edit(delete: changed.to.count + after.count, insert: changed.from + after)
        }
        changed = nil
        space = (now, true)
        return Edit(delete: Self.word(before: before).count, insert: word + " ")
    }

    /// The word that was corrected, while the cursor is still at its end.
    public func undoes(before: String?) -> String? { back(before) == nil ? nil : changed?.from }

    /// What was typed after the corrected word, when that is all there is.
    private func back(_ before: String?) -> String? {
        guard let changed, let before else { return nil }
        for after in ["", " "] + Self.ends.map(String.init) where before.hasSuffix(changed.to + after) { return after }
        return nil
    }

    public mutating func delete() { space = nil }

    /// The cursor was moved, or the text is another one.
    public mutating func forget() {
        space = nil
        changed = nil
    }

    /// How much one step of a long press on the delete key takes: a letter, and
    /// after a while whole words.
    public static func deletes(before: String?, words: Bool) -> Int {
        guard words, let before, !before.isEmpty else { return 1 }
        let spaces = before.reversed().prefix { $0.isWhitespace }.count
        return max(1, spaces + before.dropLast(spaces).reversed().prefix { !$0.isWhitespace }.count)
    }

    /// Whether the next letter is a capital by itself.
    public static func capital(before: String?, _ rule: Capitals) -> Bool {
        let text = before ?? ""
        switch rule {
        case .none: return false
        case .all: return true
        case .words: return text.last?.isWhitespace ?? true
        case .sentences:
            guard let last = text.last else { return true }
            guard last.isWhitespace else { return false }
            if last.isNewline { return true }
            guard let end = text.last(where: { !$0.isWhitespace && !"\"')”’".contains($0) }) else { return true }
            return ".?!".contains(end) || text.reversed().prefix { $0.isWhitespace }.contains { $0.isNewline }
        }
    }
}

private extension String {
    func trimmingPrefix(_ drop: (Unicode.Scalar) -> Bool) -> String { String(String.UnicodeScalarView(unicodeScalars.drop(while: drop))) }
}
