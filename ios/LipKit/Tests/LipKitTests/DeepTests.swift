import Foundation
import MLX
import Testing
@testable import LipKit

/// The deep reader against silentspeak/deep.py, with the tiny model that
/// tools/make_fixtures.py makes in the phone's own files.
@Suite struct DeepTests {
    static func url(_ name: String) -> URL {
        Bundle.module.url(forResource: name, withExtension: nil, subdirectory: "Fixtures")!
    }
    static let person = try! Data(contentsOf: url("deep_person.safetensors"))
    static let pronouncer = try! Pronouncer(text: String(contentsOf: URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().appendingPathComponent("../../../../sentences/he_sounds.txt"), encoding: .utf8))

    static func reader(_ person: Data = person, type: DType = .float32) throws -> DeepReader {
        try DeepReader(person: person, encoder: url("deep_encoder.safetensors"), words: url("deep_words.bin"), pronouncer: pronouncer, type: type)
    }

    /// Frames of the drawing in the file.
    static func crops(_ order: [Int]) throws -> [[UInt8]] {
        let mouth = try Tensors(person).bytes("check.mouth"), side = 96 * 96
        return order.map { [UInt8](mouth[$0 * side ..< ($0 + 1) * side]) }
    }

    static func difference(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).map { abs(exp($0) - exp($1)) }.max() ?? .infinity }

    struct Clip: Decodable {
        let said: String, itself: String, free: [String], closest: [String], sure: Bool, against: Double
    }

    @Test(arguments: [DType.float32, .float16]) func theNetworkMatchesPyTorch(type: DType) throws {
        let (a, _) = try fixture("deep")
        let order = a["order"]!.asArray(Int32.self).map(Int.init), reads = a["reads"]!.asArray(Float.self)
        let mine = try Self.reader(type: type).logProbs(Self.crops(order))
        #expect(mine.count == reads.count && order.count > 64)            // the image layers work in runs of 32 frames
        #expect(Self.difference(mine, reads) < (type == .float32 ? 0.001 : 0.15))
    }

    @Test func readsAsPythonDoes() throws {
        let (a, m) = try fixture("deep"), reader = try Self.reader()
        let known = try json(m["known"], [String].self), clips = try json(m["clips"], [Clip].self)
        let card = reader.card, words = try Trigrams(Self.url("deep_words.bin")), outputs = Pronouncer.vocab.count + 1
        #expect(card.name == "מודל לבדיקה" && card.clips == 3 && card.minutes == 0.5 && card.trained == "2026-01-01")
        #expect(card.sentences.count == 3)
        let line = { (s: String) in Self.pronouncer.sounds(of: s).map { Pronouncer.vocab.firstIndex(of: String($0))! + 1 } }
        let tree = SoundTree(words, said: card.said.mapValues { Dictionary(uniqueKeysWithValues: $0.map { s, n in
            (s.map { UInt8(Pronouncer.vocab.firstIndex(of: String($0))! + 1) }, n) }) }, outputs: outputs)
        for (i, clip) in clips.enumerated() {
            let lp = a["clip\(i)"]!.asArray(Float.self), reading = reader.read(lp, known: known)
            #expect(reading.sounds == clip.itself.trimmingCharacters(in: .whitespaces))
            #expect(reading.free == clip.free[0])
            #expect(reading.closest.map(\.text) == clip.closest && reading.sure == clip.sure)
            #expect(WordSearch.read(lp, tree: tree, words: words, own: OwnPairs(card.sentences, words), top: 5) == clip.free)
            #expect(abs(Fit.unlikely(lp.map { exp(Double($0)) }, outputs: outputs, line(clip.said)) - clip.against) < 0.01)
        }
        let nothing = reader.read([Float](), known: known)
        #expect(nothing.free == nil && nothing.closest.isEmpty && !nothing.sure)
    }

    /// Where CI puts the files it makes for the app, and a model of nobody's
    /// lips at its real size (tools/make_fixtures.py): only its gpu job does.
    static let whole = ProcessInfo.processInfo.environment["LIPKIT_DEEP"].map { URL(fileURLWithPath: $0) }

    @Test(.enabled(if: whole != nil)) func theAppsFilesWorkOnThisGPU() throws {
        let at = { (name: String) in Self.whole!.appendingPathComponent(name) }
        func open(_ type: DType) throws -> DeepReader {
            try DeepReader(person: Data(contentsOf: at("nobody.lips")), encoder: at("Deep/deep_encoder.safetensors"),
                           words: at("Deep/he_trigrams.bin"), pronouncer: Self.pronouncer, type: type)
        }
        func seconds(_ work: () throws -> Void) rethrows -> Double {
            let start = Date()
            try work()
            return Date().timeIntervalSince(start)
        }
        var reader: DeepReader!, reads: [Float] = []
        let clip = try Self.crops((0..<200).map { $0 * 7 % 24 })                       // eight seconds
        let loading = try seconds { reader = try open(.float16) }
        #expect(reader.gpu)
        let first = try seconds { reads = try reader.logProbs(clip) }, again = try seconds { _ = try reader.read(clip, known: []) }
        let most = Memory.peakMemory >> 20
        let exact = try Device.withDefaultDevice(.cpu) { try open(.float32).logProbs(clip) }
        let off = Self.difference(reads, exact)
        print("whole size: loaded in \(loading) s, 8 s of lips read in \(first) s and then \(again) s, largest difference \(off),",
              "memory at most \(most) MB")
        #expect(off < 0.05)
    }

    @Test func howLikelyALineIsMatchesPyTorch() throws {
        let (a, m) = try fixture("ctc")
        let targets = try json(m["targets"], [[Int]].self), lengths = try json(m["lengths"], [Int].self)
        for (i, e) in try json(m["nll"], [Double?].self).enumerated() {
            let p = a["lp"]![i, 0..<lengths[i]].asArray(Float.self).map { exp(Double($0)) }
            let got = Fit.unlikely(p, outputs: a["lp"]!.dim(2), targets[i])
            if let e { #expect(abs(got - e) < 1e-4) } else { #expect(got == .infinity) }
        }
    }

    @Test func wordsAreFound() throws {
        let words = try Trigrams(Self.url("deep_words.bin"))
        for w in 0..<Int32(words.count) { #expect(words.number(words.word(w)) == w) }
        #expect(words.number("אבא") != nil && words.number("אבאא") == nil && words.number("") == nil)
    }

    // MARK: files from outside the app

    /// The file with its header changed.
    static func edited(_ change: (inout [String: Any]) -> Void) throws -> Data {
        let length = Int(person[0]) | Int(person[1]) << 8 | Int(person[2]) << 16
        var header = try JSONSerialization.jsonObject(with: person[8 ..< 8 + length]) as! [String: Any]
        change(&header)
        let text = try JSONSerialization.data(withJSONObject: header)
        return Data((0..<8).map { UInt8(text.count >> (8 * $0) & 255) }) + text + person[(8 + length)...]
    }

    @Test func otherFilesAreRefused() throws {
        #expect(throws: Never.self) { try Self.reader(Self.edited { _ in }) }
        for bad in [Data(), Data("PK".utf8), Data(repeating: 255, count: 100), Self.person.prefix(1000), Self.person.dropLast(),
                    try Data(contentsOf: Self.url("deep_encoder.safetensors")), try Data(contentsOf: Self.url("head.safetensors"))] {
            #expect(throws: ModelError.self) { try DeepCard(bad) }
        }
        // One note or one array that is not as it should be.
        func note(_ key: String, _ value: String?) throws -> Data {
            try Self.edited { h in
                var notes = h["__metadata__"] as! [String: String]
                notes[key] = value
                h["__metadata__"] = notes
            }
        }
        for (key, value) in [("kind", "another"), ("format", "2"), ("language", "en"), ("sounds", "abc"), ("sentences", "{"), ("about", nil), ("said", "[]")] {
            #expect(throws: ModelError.self) { try DeepCard(note(key, value)) }
        }
        for (key, value) in [("encoder", "another"), ("steps", "0"), ("steps", "7")] {
            #expect(throws: ModelError.self) { try Self.reader(note(key, value)) }
        }
        for name in ["after_norm.weight", "encoders.0.self_attn.linear_q.weight.up", "encoders.1.conv_module.depthwise_conv.weight",
                     "head.out.bias", "check.mouth", "check.reads", "embed.0.weight"] {
            #expect(throws: ModelError.self) { try Self.reader(Self.edited { $0[name] = nil }) }
            #expect(throws: ModelError.self) {
                try Self.reader(Self.edited { h in
                    var a = h[name] as! [String: Any]
                    a["shape"] = (a["shape"] as! [Int]) + [1]
                    h[name] = a
                })
            }
        }
        // Numbers that do not give what the file says they give.
        var other = Self.person
        for i in other.count - 24 * 2 * 30 * 4 ..< other.count { other[i] = 0 }
        #expect(throws: ModelError.self) { try Self.reader(other) }
    }

    @Test func aNameIsOneShortLine() throws {
        let card = try DeepCard(Self.edited { h in
            var notes = h["__metadata__"] as! [String: String]
            notes["name"] = "a\nb\u{202E}" + String(repeating: "c", count: 200)
            h["__metadata__"] = notes
        })
        #expect(card.name.hasPrefix("ab") && card.name.count == 60 && !card.name.unicodeScalars.contains("\u{202E}"))
    }

    /// Whatever happened to a file on its way, reading it never goes outside it.
    @Test func damagedFilesDoNotCrash() throws {
        var random = SystemRandomNumberGenerator()
        let length = Int(Self.person[0]) | Int(Self.person[1]) << 8 | Int(Self.person[2]) << 16
        for _ in 0..<300 {
            var bad = Self.person
            for _ in 0..<Int.random(in: 1...3, using: &random) {
                bad[Int.random(in: 0 ..< 8 + length, using: &random)] = UInt8.random(in: 32...126, using: &random)
            }
            guard let file = try? Tensors(bad) else { continue }
            _ = try? DeepCard(file)
            _ = try? file.bytes("check.mouth")
            _ = try? file.array("after_norm.weight", [132])
        }
    }
}
