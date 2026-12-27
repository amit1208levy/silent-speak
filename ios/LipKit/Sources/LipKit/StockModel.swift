import Foundation
import MLX

/// English mode's ready reader: the lip encoder's own English decoder and CTC
/// head, read with StockReader. It reads English before the person has
/// recorded anything. Hebrew never loads it. The file is made by
/// ios/tools/lip_files.py.
public final class StockModel: @unchecked Sendable {
    public enum Failure: Error { case missing, badOutput }

    private let network: EnglishNetwork
    public let reader: StockReader
    /// False on a device whose GPU did not pass the file's check.
    let gpu: Bool

    /// Throws when the file is not a whole reader, when this device does not
    /// read with it the sentence that PyTorch did, or when iOS refuses the
    /// work (the app left the screen).
    public init(_ file: URL, type: DType = .float16) throws {
        let file = try Tensors(Data(contentsOf: file, options: .alwaysMapped))
        guard file.notes["kind"] == "silent speak English reader", file.notes["format"] == "1",
              let units = file.notes["units"], let said = file.notes["check"], let frames = file.shape("check.features")?.first
        else { throw ModelError.badFile }
        let reader = StockReader(units: units)
        let network = try EnglishNetwork(Weights(own: file, published: file, type: type), tokens: reader.tokens.count)
        let lips = try file.array("check.features", [frames, network.width])
        gpu = try Compute.check { try Self.read(lips, network, reader) == said }
        self.network = network
        self.reader = reader
    }

    /// What it reads in a clip's features (MouthEncoder), in small letters.
    /// Throws when the device refuses the work (the app left the screen).
    public func read(_ f: Features) throws -> String {
        guard f.width == network.width, f.frames > 0 else { throw Failure.badOutput }
        return try Compute.run(gpu: gpu) { try Self.read(MLXArray(f.values, [f.frames, f.width]), network, reader) }
    }

    private static func read(_ lips: MLXArray, _ network: EnglishNetwork, _ reader: StockReader) throws -> String {
        var sentence = try network.start(lips)
        return try reader.read(ctc: network.best(lips)) { ys in
            let next = try network.next(ys.last!, &sentence)
            guard next.allSatisfy(\.isFinite) else { throw Failure.badOutput }
            return next
        }
    }
}

/// The decoder, which writes a sentence one token at a time, looking at the
/// lips and at what it wrote so far; and the CTC head, which gives each frame
/// a token (Auto-AVSR's, ESPnet's transformer).
final class EnglishNetwork {
    /// How many numbers the encoder gives for each frame.
    let width: Int

    private struct Layer {
        let ownNorm: Norm, own: Look, lipsNorm: Norm, lips: Look
        let feed: Feed
    }

    /// Keys and values to look at (Look).
    typealias Seen = (keys: MLXArray, values: MLXArray)

    /// A sentence being written: what each layer looks at.
    struct Sentence {
        fileprivate let lips: [Seen]
        fileprivate var own: [Seen] = []
        fileprivate var length = 0
    }

    private let table: MLXArray
    private let layers: [Layer]
    private let after: Norm
    private let out, ctc: Dense
    private let type: DType

    init(_ w: Weights, tokens: Int) throws {
        guard let width = w.own.shape("decoder.after_norm.weight")?.first, let heads = Int(w.own.notes["heads"] ?? ""),
              (1...64).contains(heads), width % (2 * heads) == 0
        else { throw ModelError.badFile }
        (self.width, type) = (width, w.type)
        table = try w.own.array("decoder.embed.0.weight", [tokens, width])
        var layers: [Layer] = []
        while layers.count < 64, let wide = w.own.shape("decoder.decoders.\(layers.count).feed_forward.w_1.bias")?.first {
            let at = "decoder.decoders.\(layers.count)."
            layers.append(Layer(ownNorm: try w.norm(at + "norm1", width), own: try w.look(at + "self_attn", heads: heads, width),
                                lipsNorm: try w.norm(at + "norm2", width), lips: try w.look(at + "src_attn", heads: heads, width),
                                feed: try w.feed(at + "feed_forward", at + "norm3", wide, width)))
        }
        guard !layers.isEmpty else { throw ModelError.badFile }
        self.layers = layers
        after = try w.norm("decoder.after_norm", width)
        out = try w.dense("decoder.output_layer", tokens, width)
        ctc = try w.dense("ctc.ctc_lo", tokens, width)
    }

    /// The CTC head's likeliest token for each frame.
    func best(_ lips: MLXArray) throws -> [Int] {
        try piece { argMax(ctc(lips.asType(type)), axis: -1).asType(.int32) }.asArray(Int32.self).map(Int.init)
    }

    /// A sentence to write from these lips (frames x width).
    func start(_ lips: MLXArray) throws -> Sentence {
        let lips = try piece { lips.asType(type) }
        return Sentence(lips: try layers.map { layer in
            let seen = try pieces { [layer.lips.split(layer.lips.key(lips)), layer.lips.split(layer.lips.value(lips))] }
            return (seen[0], seen[1])
        })
    }

    /// Writes a token in the sentence, and tells what comes after it: a number
    /// for every token, the largest for the likeliest.
    func next(_ token: Int, _ sentence: inout Sentence) throws -> [Float] {
        let made = try pieces {
            let number = table[token ..< token + 1].asType(.float32) * Float(width).squareRoot()
            var x = (number + waves([Float(sentence.length)], width)).asType(type), kept: [MLXArray] = []
            for (i, layer) in layers.enumerated() {
                let y = layer.ownNorm(x)
                var keys = layer.own.split(layer.own.key(y)), values = layer.own.split(layer.own.value(y))
                if sentence.length > 0 {
                    keys = concatenated([sentence.own[i].keys, keys], axis: 1)
                    values = concatenated([sentence.own[i].values, values], axis: 1)
                }
                kept += [keys, values]
                x = x + layer.own(y, keys: keys, values: values)
                x = x + layer.lips(layer.lipsNorm(x), keys: sentence.lips[i].keys, values: sentence.lips[i].values)
                x = layer.feed(x)
            }
            return kept + [out(after(x)).asType(.float32)]
        }
        sentence.own = layers.indices.map { (made[2 * $0], made[2 * $0 + 1]) }
        sentence.length += 1
        return made.last!.asArray(Float.self)
    }
}
