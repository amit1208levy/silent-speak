import CoreML
import LipKit

/// The visual encoder (Core ML): mouth crops in, 768 numbers per frame out.
/// The model is put in the app by the build (ios/tools/convert_encoder.py);
/// a build without it still runs, with recording turned off.
final class Encoder {
    enum Failure: Error { case missing, tooShort, tooLong, badOutput }

    static let minFrames = 8, maxFrames = 500

    private let model: MLModel

    static var isBundled: Bool { Bundle.main.url(forResource: "LipEncoder", withExtension: "mlmodelc") != nil }

    init() throws {
        guard let url = Bundle.main.url(forResource: "LipEncoder", withExtension: "mlmodelc") else { throw Failure.missing }
        let config = MLModelConfiguration()
        config.computeUnits = .all
        model = try MLModel(contentsOf: url, configuration: config)
    }

    /// Crops (96x96 each, from MouthCrop) to features (frames x 768).
    func features(_ crops: [[UInt8]]) throws -> Features {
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
        let s1 = y.strides[1].intValue, s2 = y.strides[2].intValue
        var values = [Float](repeating: 0, count: t * width)
        switch y.dataType {
        case .float32:
            y.withUnsafeBufferPointer(ofType: Float.self) { p in
                for i in 0..<t { for j in 0..<width { values[i * width + j] = p[i * s1 + j * s2] } }
            }
        case .float16:
            y.withUnsafeBufferPointer(ofType: Float16.self) { p in
                for i in 0..<t { for j in 0..<width { values[i * width + j] = Float(p[i * s1 + j * s2]) } }
            }
        default:
            for i in 0..<t { for j in 0..<width { values[i * width + j] = y[[0, i, j] as [NSNumber]].floatValue } }
        }
        guard values.allSatisfy(\.isFinite) else { throw Failure.badOutput }
        return Features(frames: t, width: width, values: values)
    }
}
