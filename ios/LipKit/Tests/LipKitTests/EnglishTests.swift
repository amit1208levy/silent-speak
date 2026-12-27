import Foundation
import MLX
import Testing
@testable import LipKit

/// The lip encoder and English's ready reader against PyTorch: tiny ones that
/// tools/make_english_fixture.py makes in files like the app's, and, in CI's
/// app job, the app's own.
@Suite struct EnglishTests {
    static let encoder = DeepTests.url("tiny_encoder.safetensors"), reader = DeepTests.url("tiny_reader.safetensors")

    /// Frames of the drawing in the encoder's file.
    static func crops(_ order: [Int]) throws -> [[UInt8]] {
        let mouth = try Tensors(Data(contentsOf: encoder)).bytes("check.mouth"), side = MouthCrop.size * MouthCrop.size
        return order.map { [UInt8](mouth[$0 * side ..< ($0 + 1) * side]) }
    }

    @Test(arguments: [DType.float32, .float16]) func theyMatchPyTorch(type: DType) throws {
        let (a, m) = try fixture("tiny")
        let order = try json(m["order"], [Int].self), path = try json(m["path"], [Int].self)
        let right = a["features"]!.asArray(Float.self), width = a["features"]!.dim(1), tokens = a["next"]!.dim(1)
        #expect(order.count > 32)                             // the image layers work in runs of 32 frames
        let f = try MouthEncoder(Self.encoder, type: type).features(Self.crops(order))
        #expect(f.frames == order.count && f.width == width)
        #expect(MouthEncoder.difference(f.values, right, width) < (type == .float32 ? 0.05 : 0.15))
        // The first frames of a clip do not look like those that follow.
        #expect(MouthEncoder.difference(Array(right.dropFirst(width)), Array(right.dropLast(width)), width) > 0.2)

        let english = try StockModel(Self.reader, type: type)
        #expect(try english.read(f) == json(m["read"], String.self))
        // Every step of the decoder, also after tokens that it would not write.
        let file = try Tensors(Data(contentsOf: Self.reader))
        let network = try EnglishNetwork(Weights(own: file, published: file, type: type), tokens: tokens)
        let best = try network.best(a["features"]!), sure = a["best"]!.asArray(Int32.self).map(Int.init)      // -1: two are close
        #expect(best.count == order.count && sure.count { $0 >= 0 } > 10 && zip(best, sure).allSatisfy { $1 < 0 || $0 == $1 })
        var sentence = try network.start(a["features"]!)
        let next = try path.flatMap { try network.next($0, &sentence) }
        #expect(MouthEncoder.difference(next, a["next"]!.asArray(Float.self), tokens) < (type == .float32 ? 0.05 : 0.15))
    }

    @Test func clipsOfOtherLengthsAreRefused() throws {
        let encoder = try MouthEncoder(Self.encoder), frame = [UInt8](repeating: 107, count: MouthCrop.size * MouthCrop.size)
        #expect(throws: MouthEncoder.Failure.tooShort) { try encoder.features(Array(repeating: frame, count: MouthEncoder.minFrames - 1)) }
        #expect(throws: MouthEncoder.Failure.tooLong) { try encoder.features(Array(repeating: frame, count: MouthEncoder.maxFrames + 1)) }
        for n in [MouthEncoder.minFrames, 33] { #expect(try encoder.features(Array(repeating: frame, count: n)).frames == n) }
        let english = try StockModel(Self.reader)
        for (frames, width) in [(0, 32), (10, 31)] {
            #expect(throws: StockModel.Failure.badOutput) {
                try english.read(Features(frames: frames, width: width, values: [Float](repeating: 0, count: frames * width)))
            }
        }
    }

    /// Files that are not whole, or do not give here what they say they give.
    @Test func otherFilesAreRefused() throws {
        let place = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: place) }
        func opens(_ file: Data, _ english: Bool) throws {
            try file.write(to: place)
            if english { _ = try StockModel(place) } else { _ = try MouthEncoder(place) }
        }
        for (file, english) in [(try Data(contentsOf: Self.encoder), false), (try Data(contentsOf: Self.reader), true)] {
            #expect(throws: Never.self) { try opens(file, english) }
            #expect(throws: ModelError.self) { try opens(file, !english) }
            #expect(throws: ModelError.self) { try opens(file.dropLast(), english) }
            #expect(throws: ModelError.self) { try opens(Data(), english) }
            // The numbers of its layers, which come before those of the check.
            let start = 8 + (0..<4).reduce(0) { $0 | Int(file[$1]) << (8 * $1) }
            var other = file
            for i in start ..< start + 20_000 { other[i] = 60 }
            #expect(throws: ModelError.self) { try opens(other, english) }
        }
        #expect(throws: (any Error).self) { try MouthEncoder(place.appendingPathExtension("none")) }
    }

    // MARK: the app's own files

    static let models = ProcessInfo.processInfo.environment["LIPKIT_ENGLISH"].map { URL(fileURLWithPath: $0) }

    static func seconds(_ work: () throws -> Void) rethrows -> Double {
        let start = Date()
        try work()
        return Date().timeIntervalSince(start)
    }

    @Test(.enabled(if: models != nil)) func theAppsFilesReadASentence() throws {
        // Grey squares, no one's mouth, that read as a sentence (tools/make_english_fixture.py).
        let (a, m) = try fixture("english")
        let said = try json(m["said"], String.self), some = try json(m["frames"], [Int].self)
        let squares = a["squares"]!, grey = squares.asArray(UInt8.self), right = a["features"]!.asArray(Float.self)
        let across = squares.dim(2), side = MouthCrop.size, up = side / across
        let clip = (0..<squares.dim(0)).map { t in
            (0..<side * side).map { grey[(t * across + $0 / side / up) * across + $0 % side / up] }
        }
        var encoder: MouthEncoder!, english: StockModel!, features: Features!
        let loading = try Self.seconds { encoder = try MouthEncoder(Self.models!.appendingPathComponent("lip_encoder.safetensors")) }
        let loadingEnglish = try Self.seconds { english = try StockModel(Self.models!.appendingPathComponent("en_reader.safetensors")) }
        #expect(encoder.gpu && english.gpu)

        features = try encoder.features(clip)
        #expect(features.frames == clip.count && features.width == 768)
        let off = MouthEncoder.difference(some.flatMap { features.values[$0 * 768 ..< ($0 + 1) * 768] }, right, 768)
        #expect(off < 0.05)
        #expect(try english.read(features) == said)

        // How long a clip of eight seconds takes.
        let long = (0..<200).map { clip[$0 % clip.count] }
        let first = try Self.seconds { features = try encoder.features(long) }
        let again = try Self.seconds { features = try encoder.features(long) }
        let reading = try Self.seconds { _ = try english.read(features) }
        print("english: the encoder loaded in \(loading) s and the reader in \(loadingEnglish) s, 8 s of lips encoded in \(first) s",
              "and then \(again) s, and read in \(reading) s, largest difference \(off), memory at most \(Memory.peakMemory >> 20) MB")
    }
}
