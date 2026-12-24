import CoreML
import LipKit

/// English mode's ready reader: the visual model's own English decoder and
/// CTC head (Core ML, ios/tools/convert_reader.py), read with StockReader.
/// It reads English before the person has recorded anything. Hebrew never
/// loads it.
///
/// On the CPU: transcriptions on the GPU ended the app inside Metal's graph
/// framework (builds 86, 97, 99), and a model with a growing input would be
/// prepared again and again for the Neural Engine.
final class StockModel: @unchecked Sendable {
    enum Failure: Error { case missing, badOutput }

    private let decoder: MLModel
    private let ctc: MLModel
    let reader: StockReader

    private static func url(_ name: String) -> URL? { Bundle.main.url(forResource: name, withExtension: "mlmodelc") }
    private static var units: String? {
        Bundle.main.url(forResource: "en_units", withExtension: "txt")
            .flatMap { try? String(contentsOf: $0, encoding: .utf8) }
    }

    static var isBundled: Bool { url("LipDecoder") != nil && url("LipCTC") != nil && units != nil }

    init() throws {
        guard let d = Self.url("LipDecoder"), let c = Self.url("LipCTC"), let units = Self.units else { throw Failure.missing }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        decoder = try MLModel(contentsOf: d, configuration: config)
        ctc = try MLModel(contentsOf: c, configuration: config)
        reader = StockReader(units: units)
        guard !reader.isEmpty else { throw Failure.missing }
    }

    /// What the ready reader reads in a clip's features, in small letters.
    func read(_ f: Features) throws -> String {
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
            guard let logp = step.featureValue(for: "logp")?.multiArrayValue else { throw Failure.badOutput }
            let n = logp.count, s = logp.strides.last?.intValue ?? 1
            var values = [Float](repeating: 0, count: n)
            switch logp.dataType {
            case .float32:
                logp.withUnsafeBufferPointer(ofType: Float.self) { p in for i in 0..<n { values[i] = p[i * s] } }
            case .float16:
                logp.withUnsafeBufferPointer(ofType: Float16.self) { p in for i in 0..<n { values[i] = Float(p[i * s]) } }
            default:
                for i in 0..<n { values[i] = logp[i].floatValue }
            }
            return values
        }
    }
}
