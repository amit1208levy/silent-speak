#if canImport(CoreML)
import CoreML
import Foundation

// The visual model in Core ML (ios/tools/convert_encoder.py and
// convert_reader.py): the encoder, which every reading and training on the
// phone starts from, and English's own reader after it. They are here, and
// not in the app, so that a Mac can try them as the app runs them
// (EnglishTests).
//
// Both on the processor. What they give there is what PyTorch gives, and a
// sentence takes about a second. Allowed every chip, iOS first prepares the
// encoder for the phone's, again after each update and beside the transcriber,
// which takes minutes, while whoever wants to read is waiting; and the model
// has numbers whose squares do not fit in the 16 bits those chips count in.

/// The visual encoder: mouth crops in, 768 numbers per frame out.
public final class LipEncoder: @unchecked Sendable {
    public enum Failure: Error { case missing, tooShort, tooLong, badOutput }

    public static let minFrames = 8, maxFrames = 500

    private let model: MLModel

    /// `compiled`: an .mlmodelc.
    public init(_ compiled: URL) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        model = try MLModel(contentsOf: compiled, configuration: config)
    }

    /// Crops (96x96 each, from MouthCrop) to features (frames x 768).
    public func features(_ crops: [[UInt8]]) throws -> Features {
        let t = crops.count
        guard t >= Self.minFrames else { throw Failure.tooShort }
        guard t <= Self.maxFrames else { throw Failure.tooLong }
        let x = MouthCrop.encoderInput(crops)
        let input = try MLMultiArray(shape: [1, 1, t, 88, 88].map { NSNumber(value: $0) }, dataType: .float32)
        x.withUnsafeBufferPointer { src in
            input.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, _ in
                _ = dst.initialize(from: src)
            }
        }
        let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["mouth": input]))
        guard let y = out.featureValue(for: "features")?.multiArrayValue, y.shape.count == 3,
              y.shape[1].intValue == t
        else { throw Failure.badOutput }
        let width = y.shape[2].intValue
        let values = y.rows(t, width)
        guard values.allSatisfy(\.isFinite) else { throw Failure.badOutput }
        return Features(frames: t, width: width, values: values)
    }
}

/// English mode's ready reader: the visual model's own English decoder and
/// CTC head, read with StockReader. It reads English before the person has
/// recorded anything. Hebrew never loads it.
public final class StockModel: @unchecked Sendable {
    public enum Failure: Error { case missing, badOutput }

    private let decoder: MLModel
    private let ctc: MLModel
    public let reader: StockReader

    /// `decoder`, `ctc`: .mlmodelc files; `units`: the text of en_units.txt.
    public init(decoder: URL, ctc: URL, units: String) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        self.decoder = try MLModel(contentsOf: decoder, configuration: config)
        self.ctc = try MLModel(contentsOf: ctc, configuration: config)
        reader = StockReader(units: units)
        guard !reader.isEmpty else { throw Failure.missing }
    }

    /// What the ready reader reads in a clip's features, in small letters.
    public func read(_ f: Features) throws -> String {
        let memory = try MLMultiArray(shape: [1, f.frames, f.width].map { NSNumber(value: $0) }, dataType: .float32)
        f.values.withUnsafeBufferPointer { src in
            memory.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, _ in _ = dst.initialize(from: src) }
        }
        let out = try ctc.prediction(from: MLDictionaryFeatureProvider(dictionary: ["memory": memory]))
        guard let ids = out.featureValue(for: "ids")?.multiArrayValue, ids.count == f.frames else { throw Failure.badOutput }
        let best = (0..<f.frames).map { ids[[0, $0] as [NSNumber]].intValue }
        return try reader.read(ctc: best) { ys in
            let tokens = try MLMultiArray(shape: [1, NSNumber(value: ys.count)], dataType: .int32)
            for (i, y) in ys.enumerated() { tokens[[0, i] as [NSNumber]] = NSNumber(value: y) }
            let step = try decoder.prediction(from: MLDictionaryFeatureProvider(dictionary: ["memory": memory, "tokens": tokens]))
            guard let logp = step.featureValue(for: "logp")?.multiArrayValue, logp.count == reader.tokens.count
            else { throw Failure.badOutput }
            return logp.rows(1, logp.count)
        }
    }
}

private extension MLMultiArray {
    /// The last two dimensions, `rows` x `width` (those before them are 1),
    /// row by row: Core ML may leave gaps between them, and answer in 16 bits.
    func rows(_ rows: Int, _ width: Int) -> [Float] {
        let down = strides[strides.count - 2].intValue, along = strides[strides.count - 1].intValue
        var values = [Float](repeating: 0, count: rows * width)
        func fill(_ number: (Int) -> Float) {
            for i in 0..<rows { for j in 0..<width { values[i * width + j] = number(i * down + j * along) } }
        }
        switch dataType {
        case .float32:
            withUnsafeBytes { p in
                let p = p.bindMemory(to: Float.self)
                fill { p[$0] }
            }
        #if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
        case .float16:
            withUnsafeBytes { p in
                let p = p.bindMemory(to: Float16.self)
                fill { Float(p[$0]) }
            }
        #endif
        default:
            for i in 0..<rows { for j in 0..<width {
                values[i * width + j] = self[(strides.count == 3 ? [0, i, j] : [i, j]) as [NSNumber]].floatValue
            } }
        }
        return values
    }
}
#endif
