#if canImport(CoreGraphics)
import CoreGraphics
#endif
import Foundation
import Testing
@testable import LipLink

/// Typing with the keyboard, on a text that is only a string.
struct TypistTests {
    static func list(_ name: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath).resolvingSymlinksInPath()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        return try String(contentsOf: root.appendingPathComponent("sentences/\(name)_words.txt"), encoding: .utf8)
    }

    struct Box {
        var text = "", typist = Typist(), now = Date(timeIntervalSince1970: 1_000)
        let speller: Speller

        mutating func apply(_ e: Typist.Edit) { text = String(text.dropLast(e.delete)) + e.insert }
        mutating func type(_ keys: String, slowly: Bool = true) {
            for k in keys {
                now += slowly ? 1 : 0.2
                switch k {
                case " ": apply(typist.space(before: text, now: now, corrected: speller.correction))
                case "\n": apply(typist.newline(before: text, corrected: speller.correction))
                case "<": typist.delete(); text = String(text.dropLast())
                default: apply(typist.press(String(k), before: text, corrected: speller.correction))
                }
            }
        }
        mutating func take(_ word: String) { apply(typist.take(word, before: text, now: now)) }
    }

    @Test func hebrewIsCorrectedAsAWordEnds() throws {
        var b = Box(speller: Speller(script: .hebrew, list: try Self.list("he")))
        b.type("שלןם ")
        #expect(b.text == "שלום ")
        // Taken back, and then left alone by the bar's rules.
        #expect(b.typist.undoes(before: b.text) == "שלןם")
        b.take("שלןם")
        #expect(b.text == "שלןם " && b.typist.undoes(before: b.text) == nil)
        b.text = ""
        b.type("אני רוצב, תודב")
        #expect(b.text == "אני רוצה, תודב")
        b.type("\n")
        #expect(b.text == "אני רוצה, תודה\n")
        // What is right stays: with letters written onto it, and names of things on the web.
        for right in ["ואני", "בבית", "שלום", "כשהלכתי", "מהבית", "אבא", "כן", "לא"] { #expect(b.speller.correction(right) == nil, "\(right)") }
        b.text = ""
        b.type("https://a.co/teh ")
        #expect(b.text == "https://a.co/teh ")
    }

    @Test func englishIsCorrectedAsAWordEnds() throws {
        var b = Box(speller: Speller(script: .english, list: try Self.list("en")))
        b.type("Teh wprld dont i ")
        #expect(b.text == "The world don't I ")
        for right in ["well", "its", "NASA", "iPhone", "ok", "hap"] { #expect(b.speller.correction(right) == nil, "\(right)") }
        var kept = b.speller
        kept.keep("Teh")
        #expect(kept.correction("teh") == nil && b.speller.correction("teh") == "the")
    }

    @Test func theBarOffersWhatTheWordMayBecome() throws {
        let he = Speller(script: .hebrew, list: try Self.list("he")), en = Speller(script: .english, list: try Self.list("en"))
        #expect(he.offers("שלןם").correction == "שלום" && he.offers("שלןם").typed == "שלןם")
        #expect(he.offers("להתרא").others.first == "להתראות" && he.offers("להתרא").correction == nil)
        #expect(en.offers("Hap").others.allSatisfy { $0.hasPrefix("Hap") } && en.offers("hap").others.count == 3)
        #expect(he.offers("").others.isEmpty && he.offers("שלןם", corrects: false).correction == nil)
        var b = Box(speller: he)
        b.type("אז להתרא")
        b.take("להתראות")
        #expect(b.text == "אז להתראות ")
        // The space that came with it gives way to a mark, and is the space typed after it.
        b.type(" ")
        #expect(b.text == "אז להתראות ")
        b.text = "אז להתרא"
        b.take("להתראות")
        b.type("!")
        #expect(b.text == "אז להתראות!")
    }

    @Test func twoQuickSpacesEndTheSentence() throws {
        var b = Box(speller: Speller(script: .hebrew, list: "שלום 10"))
        b.type("שלום  ", slowly: false)
        #expect(b.text == "שלום. ")
        b.type(" ", slowly: false)
        #expect(b.text == "שלום.  ")
        b.text = "שלום"
        b.type("  ")
        #expect(b.text == "שלום  ")
    }

    @Test func aWordIsWhatStandsBeforeTheCursor() {
        #expect(Typist.word(before: "אז של") == "של" && Typist.word(before: "אז ") == "" && Typist.word(before: nil) == "")
        #expect(Typist.word(before: "(\"hel") == "hel" && Typist.word(before: "a@b") == "" && Typist.word(before: "בית-ספ") == "ספ")
        #expect(Typist.word(before: "don't") == "don't" && Typist.word(before: "חו\"ל") == "")
        #expect(Typist.deletes(before: "אז שלום ", words: true) == 5 && Typist.deletes(before: "אז שלום", words: false) == 1)
        #expect(Typist.deletes(before: "", words: true) == 1)
        #expect(Typist.last(before: "אז של ") == "של" && Typist.last(before: "אז של") == nil && Typist.last(before: nil) == "")
        #expect(Typist.last(before: "כן. ") == "" && Typist.last(before: "כן\n") == "" && Typist.last(before: "12 ") == nil && Typist.last(before: " ") == "")
    }

    @Test func wordsAreOfferedBeforeOneIsBegun() {
        let he = Speller(script: .hebrew, list: "מה 9\nנשמע 5\nקורה 6\n", sentences: "# הערה\nמה נשמע?\nמה קורה, מה נשמע\n")
        #expect(he.next(after: "מה") == ["נשמע", "קורה", "אני"] && he.next(after: "").first == "מה")
        #expect(he.next(after: "אני") == ["לא", "זה", "את"])
        let en = Speller(script: .english, list: "you 9\n")
        #expect(en.next(after: "") == ["I", "The", "I'm"] && en.next(after: "And") == ["the", "I", "to"])
    }

    @Test func aSentenceBeginsWithACapital() {
        for yes in [nil, "", "Hi. ", "Hi!  ", "Hi\n", "He said \"no.\" "] { #expect(Typist.capital(before: yes, .sentences), "\(yes ?? "nil")") }
        for no in ["Hi", "Hi ", "Hi.", "Hi, "] { #expect(!Typist.capital(before: no, .sentences), "\(no)") }
        #expect(Typist.capital(before: "Hi ", .words) && !Typist.capital(before: "Hi", .words) && Typist.capital(before: "Hi", .all) && !Typist.capital(before: "", .none))
    }

    @Test func theKeysStandWhereApplesDo() {
        // Measured on an iPhone 18 Pro with iOS 27: the key's left edge and width.
        let keys = Dictionary(uniqueKeysWithValues: Board.places(.hebrew, width: 402, low: false, globe: false).map { ($0.key, $0.frame) })
        for (key, x, w) in [(.letter("ק"), 26.33, 33.33), (.letter("פ"), 302.67, 33.67), (.delete, 352, 43.33), (.letter("ש"), 6.67, 33.33),
                            (.letter("ז"), 26.33, 33.33), (.numbers, 6.67, 43.33), (.space, 105.33, 191.33), (.enter, 302.67, 93)] as [(Board.Key, CGFloat, CGFloat)] {
            #expect(abs(keys[key]!.minX - x) < 0.6 && abs(keys[key]!.width - w) < 0.6, "\(key) \(keys[key]!)")
        }
        #expect(keys[.enter]!.maxY == 8 + 4 * 43 + 3 * 11 && Board.height(width: 402, low: false) == 226)
    }

    @Test func theKeysFillTheKeyboardAndAreEven() {
        for width in [320, 375, 393, 402, 430, 440, 932] as [CGFloat] {
            for low in [false, true] { for globe in [false, true] {
                var letters: Set<Int> = []
                for page in [Keys.Page.hebrew, .english, .numbers, .symbols] {
                    let keys = Board.places(page, width: width, low: low, globe: globe)
                    let tall = Board.height(width: width, low: low)
                    #expect(Set(keys.map(\.key)).count == keys.count)
                    #expect(Set(keys.map(\.key)).isSuperset(of: Keys.rows(page).joined().map { .letter($0) } + [.delete, .space, .enter, .numbers, .language]))
                    #expect(keys.contains { $0.key == .globe } == globe)
                    for (i, a) in keys.enumerated() {
                        #expect(a.frame.minX >= 0 && a.frame.maxX <= width && a.frame.minY >= 0 && a.frame.maxY <= tall && a.frame.width > 20)
                        for b in keys[(i + 1)...] { #expect(!a.frame.intersects(b.frame), "\(a.key) \(b.key) \(width)") }
                        // Every letter is as large as the others, on all pages; only the row of five marks is wider.
                        if case let .letter(l) = a.key, ![".", ",", "?", "!", "'", "׳"].contains(l) { letters.insert(Int((a.frame.width * 100).rounded())) }
                    }
                }
                #expect(letters.count == 1)
            } }
        }
    }
}
