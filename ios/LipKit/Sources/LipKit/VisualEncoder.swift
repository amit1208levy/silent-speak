// The visual encoder that both lip readers start from: image layers, then a
// conformer. Auto-AVSR's reads English (MouthEncoder, StockModel); ViSpeR's,
// built like it, is tuned on a computer to one person's lips (DeepNetwork).
import Foundation
import MLX
import MLXNN

final class VisualEncoder {
    /// How many numbers it gives for each frame.
    let width: Int

    private let first: Conv
    private let blocks: [Block]
    private let embed: Dense
    private let layers: [Layer]
    private let after: Norm
    private let type: DType

    init(_ w: Weights) throws {
        guard let width = w.own.shape("after_norm.weight")?.first, width % 2 == 0,
              let seen = w.own.shape("embed.0.weight.down")?.last ?? w.own.shape("embed.0.weight")?.last,
              let (heads, size) = w.own.shape("encoders.0.self_attn.pos_bias_u").map({ ($0[0], $0.last!) }), heads * size == width
        else { throw ModelError.badFile }
        self.width = width
        type = w.type
        first = try w.conv("first")
        blocks = try (0..<8).map { k in
            Block(one: try w.conv("\(k).one"), two: try w.conv("\(k).two"),
                  side: w.published.shape("image.\(k).side.weight") == nil ? nil : try w.conv("\(k).side"),
                  stride: k > 0 && k % 2 == 0 ? 2 : 1)
        }
        embed = try w.dense("embed.0", width, seen, times: Float(width).squareRoot())
        let scale = 1 / Float(size).squareRoot()
        var layers: [Layer] = []
        while layers.count < 64, let wide = w.own.shape("encoders.\(layers.count).feed_forward.w_1.bias")?.first {
            let at = "encoders.\(layers.count)."
            /// What a layer adds to every query: to look for a content, and for a distance.
            func added(_ name: String) throws -> MLXArray {
                (try w.own.array(at + name, [heads, size]).asType(.float32).reshaped(heads, 1, size) * scale).asType(w.type)
            }
            guard let near = w.own.shape(at + "conv_module.depthwise_conv.weight"), near.count == 3, near[1] % 2 == 1
            else { throw ModelError.badFile }
            layers.append(Layer(                                                        // each of the two feeds counts by half
                start: try w.feed(at + "feed_forward_macaron", at + "norm_ff_macaron", wide, width, times: 0.5),
                end: try w.feed(at + "feed_forward", at + "norm_ff", wide, width, times: 0.5),
                lookNorm: try w.norm(at + "norm_mha", width), look: try w.look(at + "self_attn", heads: heads, width),
                place: try w.dense(at + "self_attn.linear_pos", width, width, bias: false),
                content: try added("self_attn.pos_bias_u"), position: try added("self_attn.pos_bias_v"),
                nearNorm: try w.norm(at + "norm_conv", width), nearIn: try w.dense(at + "conv_module.pointwise_cov1", 2 * width, width),
                nearKernel: try w.array(at + "conv_module.depthwise_conv.weight", [width, near[1], 1]),
                nearShift: try w.array(at + "conv_module.depthwise_conv.bias", [width]),
                nearOut: try w.dense(at + "conv_module.pointwise_cov2", width, width), last: try w.norm(at + "norm_final", width)))
        }
        guard !layers.isEmpty else { throw ModelError.badFile }
        self.layers = layers
        after = try w.norm("after_norm", width)
    }

    /// `width` numbers for each of a clip's mouth crops (96x96, 25 a second).
    func callAsFunction(_ crops: [[UInt8]]) throws -> MLXArray {
        let t = crops.count
        let seen = try look(MLXArray(MouthCrop.encoderInput(crops), [t, MouthCrop.inner, MouthCrop.inner]))
        let places = try piece { self.places(t) }
        var x = try piece { embed(seen) }
        for layer in layers { x = try piece { layer(x, places) } }
        return try piece { after(x) }
    }

    /// The image layers: 512 numbers for each frame, which sees two frames
    /// back and two ahead.
    private func look(_ frames: MLXArray) throws -> MLXArray {
        let t = frames.dim(0)
        let all = try piece {
            let none = MLXArray.zeros([2, frames.dim(1), frames.dim(2)])
            return concatenated([none, frames, none])
        }
        let pool = MaxPool2d(kernelSize: 3, stride: 2)
        // A few frames at a time: less memory, and too little work for MLX to
        // take its faster way (Winograd, from 4096 places), which on a GPU in
        // 16 bits is not exact enough.
        let parts = try stride(from: 0, to: t, by: 32).map { from in
            try piece {
                let to = min(from + 32, t), low = MLXArray(Float(-100)).asType(type)      // below any swish
                var x = stacked((0..<5).map { all[(from + $0)..<(to + $0)] }, axis: -1).asType(type)
                x = pool(padded(swish(first(x, stride: 2, padding: 3)), widths: [0, 1, 1, 0], value: low))
                for block in blocks { x = block(x) }
                return x.mean(axes: [1, 2])
            }
        }
        return try piece { concatenated(parts) }
    }

    /// Sines of the distance between two frames, from t - 1 down to -(t - 1).
    private func places(_ t: Int) -> MLXArray {
        waves((1 - t ..< t).reversed().map(Float.init), width).asType(type)
    }
}

/// One piece of a network's work, done now: on the CPU if the app has left
/// the screen, which it may do between any two. Small ones also take less of
/// the GPU's memory. Throws when the device did not do it: what is in the
/// array then is not to be read.
func piece(_ work: () throws -> MLXArray) throws -> MLXArray { try pieces { [try work()] }[0] }

func pieces(_ work: () throws -> [MLXArray]) throws -> [MLXArray] {
    try withError {
        try Compute.run {
            let made = try work()
            eval(made)
            return made
        }
    }
}

/// Sines and cosines of these places, `width` numbers for each: how the
/// networks are told where a frame or a word is.
func waves(_ places: [Float], _ width: Int) -> MLXArray {
    let slower = MLXArray(stride(from: 0, to: width, by: 2).map { exp(-Float($0) * log(10000) / Float(width)) })
    let angle = MLXArray(places, [places.count, 1]) * slower
    return stacked([sin(angle), cos(angle)], axis: -1).reshaped(places.count, width)
}

private func swish(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

// MARK: what the networks are built of

/// A network's numbers, from its files.
struct Weights {
    /// Its own file, and the one of the network that it was trained from,
    /// which has the image layers and, in 8 bits, the big matrices. One file
    /// may be both.
    let own, published: Tensors
    let type: DType

    init(own: Tensors, published: Tensors, type: DType) {
        _ = Runtime.ready
        (self.own, self.published, self.type) = (own, published, type)
    }

    func array(_ name: String, _ shape: [Int]) throws -> MLXArray { try own.array(name, shape).asType(type) }

    func norm(_ name: String, _ width: Int, eps: Float = 1e-12) throws -> Norm {
        Norm(gain: try array(name + ".weight", [width]), shift: try array(name + ".bias", [width]), eps: eps)
    }

    /// A matrix: whole, or the published one, in 8 bits with a scale for each
    /// row, and this network's change to it, as the product of two thin ones.
    /// - times: a fixed number that its result is multiplied by.
    func dense(_ name: String, _ rows: Int, _ columns: Int, times: Float = 1, bias: Bool = true) throws -> Dense {
        let key = name + ".weight"
        // One at a time: a whole network waiting in 32 bits would be too much memory.
        let turned = try piece {
            let w: MLXArray
            if let up = own.shape(key + ".up"), up.count == 2 {
                w = try published.array(key + ".q", [rows, columns]).asType(.float32)
                    * published.array(key + ".scale", [rows]).reshaped(rows, 1)
                    + matmul(own.array(key + ".up", [rows, up[1]]).asType(.float32),
                             own.array(key + ".down", [up[1], columns]).asType(.float32))
            } else {
                w = try own.array(key, [rows, columns]).asType(.float32)
            }
            return (w * times).asType(type).T
        }
        return Dense(turned: turned, shift: bias ? (try own.array(name + ".bias", [rows]).asType(.float32) * times).asType(type) : nil)
    }

    func conv(_ name: String) throws -> Conv {
        guard let shape = published.shape("image.\(name).weight"), shape.count == 4 else { throw ModelError.badFile }
        return Conv(kernel: try published.array("image.\(name).weight", shape).asType(type),
                    shift: try published.array("image.\(name).bias", [shape[0]]).asType(type))
    }

    func feed(_ name: String, _ normName: String, _ wide: Int, _ width: Int, times: Float = 1) throws -> Feed {
        Feed(norm: try norm(normName, width), up: try dense(name + ".w_1", wide, width),
             down: try dense(name + ".w_2", width, wide, times: times))
    }

    func look(_ name: String, heads: Int, _ width: Int) throws -> Look {
        Look(heads: heads, query: try dense(name + ".linear_q", width, width, times: 1 / Float(width / heads).squareRoot()),
             key: try dense(name + ".linear_k", width, width), value: try dense(name + ".linear_v", width, width),
             join: try dense(name + ".linear_out", width, width))
    }
}

/// A matrix, kept turned (columns x rows), and what is added after it.
struct Dense {
    let turned: MLXArray
    let shift: MLXArray?
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = matmul(x, turned)
        return shift.map { y + $0 } ?? y
    }
}

struct Norm {
    let gain, shift: MLXArray
    let eps: Float
    func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.layerNorm(x, weight: gain, bias: shift, eps: eps) }
}

struct Feed {
    let norm: Norm
    let up, down: Dense
    func callAsFunction(_ x: MLXArray) -> MLXArray { x + down(maximum(up(norm(x)), MLXArray.zeros([], dtype: x.dtype))) }
}

/// Attention: every row takes from other rows, by how well its query fits
/// their keys.
struct Look {
    let heads: Int
    let query, key, value, join: Dense

    /// (rows, width) -> (heads, rows, width / heads)
    func split(_ x: MLXArray) -> MLXArray { x.reshaped(x.dim(0), heads, x.dim(1) / heads).transposed(1, 0, 2) }

    /// - score: how well each query fits each key.
    func take(_ score: MLXArray, _ values: MLXArray) -> MLXArray {
        let y = matmul(softmax(score, axis: -1, precise: true), values).transposed(1, 0, 2)
        return join(y.reshaped(y.dim(0), y.dim(1) * y.dim(2)))
    }

    /// - keys, values: of the rows to take from.
    func callAsFunction(_ x: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray {
        take(matmul(split(query(x)), keys.transposed(0, 2, 1)), values)
    }
}

/// A convolution with the batch norm after it folded in.
struct Conv {
    let kernel, shift: MLXArray
    func callAsFunction(_ x: MLXArray, stride: Int = 1, padding: Int = 1) -> MLXArray {
        conv2d(x, kernel, stride: IntOrPair(stride), padding: IntOrPair(padding)) + shift
    }
}

/// Two convolutions and a way around them (ResNet-18's block).
private struct Block {
    let one, two: Conv
    let side: Conv?
    let stride: Int
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        swish(two(swish(one(x, stride: stride))) + (side.map { $0(x, stride: stride, padding: 0) } ?? x))
    }
}

/// A conformer layer: every frame looks at all the others (attention, which
/// also knows how far each is), then at its neighbours (a convolution).
private struct Layer {
    let start, end: Feed
    let lookNorm: Norm
    let look: Look
    let place: Dense
    let content, position: MLXArray
    let nearNorm: Norm
    let nearIn: Dense
    let nearKernel, nearShift: MLXArray
    let nearOut: Dense
    let last: Norm

    /// - x: (frames, width); places: the distances from frames - 1 down.
    func callAsFunction(_ x: MLXArray, _ places: MLXArray) -> MLXArray {
        var x = start(x)
        x = x + attend(lookNorm(x), places)
        x = x + near(nearNorm(x))
        return last(end(x))
    }

    private func attend(_ x: MLXArray, _ places: MLXArray) -> MLXArray {
        let t = x.dim(0), heads = look.heads
        let q = look.split(look.query(x)), k = look.split(look.key(x)), p = look.split(place(places))
        // Row i of this holds what frame i makes of the distances t - 1 … 1 - t;
        // moved so that column j is the distance to frame j.
        let far = matmul(q + position, p.transposed(0, 2, 1))
        let moved = concatenated([MLXArray.zeros([heads, t, 1], dtype: far.dtype), far], axis: -1)
            .reshaped(heads, 2 * t, t)[0..., 1...].reshaped(heads, t, 2 * t - 1)[0..., 0..., 0..<t]
        return look.take(matmul(q + content, k.transposed(0, 2, 1)) + moved, look.split(look.value(x)))
    }

    private func near(_ x: MLXArray) -> MLXArray {
        let halves = split(nearIn(x), parts: 2, axis: -1)
        let gated = expandedDimensions(halves[0] * sigmoid(halves[1]), axis: 0)
        let y = conv1d(gated, nearKernel, padding: nearKernel.dim(1) / 2, groups: nearKernel.dim(0)) + nearShift
        return nearOut(swish(y[0]))
    }
}
