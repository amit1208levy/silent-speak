#if canImport(CoreML)
import CoreML
import Foundation
import MLX
import Testing
@testable import LipKit

/// The visual model and English's ready reader in Core ML, as the app runs
/// them, against PyTorch. Only a Mac can: CI's app job, which says where the
/// models that it puts in the app are.
@Suite struct EnglishTests {
    static let models = ProcessInfo.processInfo.environment["LIPKIT_ENGLISH"].map { URL(fileURLWithPath: $0) }

    static func seconds(_ work: () throws -> Void) rethrows -> Double {
        let start = Date()
        try work()
        return Date().timeIntervalSince(start)
    }

    @Test(.enabled(if: models != nil)) func theAppsFilesReadASentence() async throws {
        // Grey squares, no one's mouth, that read as a sentence (tools/make_english_fixture.py).
        let (a, m) = try fixture("english")
        let said = try json(m["said"], String.self), some = try json(m["frames"], [Int].self)
        let squares = a["squares"]!, grey = squares.asArray(UInt8.self), right = a["features"]!.asArray(Float.self)
        let across = squares.dim(2), side = MouthCrop.size, up = side / across
        let clip = (0..<squares.dim(0)).map { t in
            (0..<side * side).map { grey[(t * across + $0 / side / up) * across + $0 % side / up] }
        }

        func compiled(_ name: String) async throws -> URL {
            try await MLModel.compileModel(at: Self.models!.appendingPathComponent("\(name).mlpackage"))
        }
        let files = (try await compiled("LipEncoder"), try await compiled("LipDecoder"), try await compiled("LipCTC"))
        let units = try String(contentsOf: Self.models!.appendingPathComponent("en_units.txt"), encoding: .utf8)
        var encoder: MouthEncoder!, english: StockModel!, features: Features!
        let loading = try Self.seconds { encoder = try MouthEncoder(files.0) }
        let loadingEnglish = try Self.seconds { english = try StockModel(decoder: files.1, ctc: files.2, units: units) }

        features = try encoder.features(clip)
        #expect(features.frames == clip.count && features.width == 768)
        for (i, t) in some.enumerated() {
            let x = features.values[t * 768 ..< (t + 1) * 768], y = right[i * 768 ..< (i + 1) * 768]
            let dot = zip(x, y).reduce(0) { $0 + $1.0 * $1.1 }
            let sizes = (x.reduce(0) { $0 + $1 * $1 } * y.reduce(0) { $0 + $1 * $1 }).squareRoot()
            #expect(dot / sizes > 0.999)
        }
        #expect(try english.read(features) == said)

        // How long a clip of eight seconds takes.
        let long = (0..<200).map { clip[$0 % clip.count] }
        let first = try Self.seconds { features = try encoder.features(long) }
        let again = try Self.seconds { features = try encoder.features(long) }
        let reading = try Self.seconds { _ = try english.read(features) }
        print("english: the encoder loaded in \(loading) s and the reader in \(loadingEnglish) s, 8 s of lips encoded in \(first) s",
              "and then \(again) s, and read in \(reading) s")
    }

    @Test(.enabled(if: models != nil)) func clipsOfOtherLengthsAreRefused() async throws {
        let file = try await MLModel.compileModel(at: Self.models!.appendingPathComponent("LipEncoder.mlpackage"))
        let encoder = try MouthEncoder(file), frame = [UInt8](repeating: 107, count: MouthCrop.size * MouthCrop.size)
        #expect(throws: MouthEncoder.Failure.tooShort) { try encoder.features(Array(repeating: frame, count: MouthEncoder.minFrames - 1)) }
        #expect(throws: MouthEncoder.Failure.tooLong) { try encoder.features(Array(repeating: frame, count: MouthEncoder.maxFrames + 1)) }
        for n in [MouthEncoder.minFrames, 33] { #expect(try encoder.features(Array(repeating: frame, count: n)).frames == n) }
    }
}
#endif
