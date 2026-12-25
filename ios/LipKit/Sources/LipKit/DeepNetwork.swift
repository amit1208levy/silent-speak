// The deep reader's network: ViSpeR's visual encoder (built like Auto-AVSR's:
// image layers, then a conformer), tuned to one person's lips on a computer,
// writing the sounds it sees. The same as SoundNet in silentspeak/deep.py; the
// files are made by silentspeak/phone.py.
import Foundation
import MLX
import MLXNN

final class DeepNetwork {
    /// Outputs of the network: the CTC blank, then a space and the sounds.
    let outputs: Int
    /// How many times it writes an output per video frame.
    let steps: Int

    private let first: Conv
    private let blocks: [Block]
    private let embed: Dense
    private let layers: [Layer]
    private let after, norm: Norm
    private let out: Dense
    private let width: Int
    private let type: DType

    /// - encoder: the published encoder's big matrices and image layers.
    /// - person: what training changed in them, and all the small weights.
    init(person: Tensors, encoder: Tensors, type: DType) throws {
        _ = Runtime.ready
        guard let width = person.shape("after_norm.weight")?.first, width % 2 == 0,
              let seen = person.shape("embed.0.weight.down")?.last ?? person.shape("embed.0.weight")?.last,
              let (heads, size) = person.shape("encoders.0.self_attn.pos_bias_u").map({ ($0[0], $0.last!) }), heads * size == width,
              let steps = Int(person.notes["steps"] ?? ""), (1...8).contains(steps),
              let wide = person.shape("head.out.weight")?.first, wide % steps == 0
        else { throw ModelError.badFile }
        self.width = width
        self.steps = steps
        self.type = type
        outputs = wide / steps

        func whole(_ name: String, _ shape: [Int]) throws -> MLXArray { try person.array(name, shape).asType(type) }
        func norm(_ name: String, _ eps: Float = 1e-12) throws -> Norm {
            Norm(gain: try whole(name + ".weight", [width]), shift: try whole(name + ".bias", [width]), eps: eps)
        }
        /// A matrix: the published one, in 8 bits with a scale for each row,
        /// and this person's change to it, as the product of two thin ones.
        /// - times: a fixed number that its result is multiplied by.
        func dense(_ name: String, _ rows: Int, _ columns: Int, times: Float = 1, bias: Bool = true) throws -> Dense {
            let key = name + ".weight", w: MLXArray
            if let up = person.shape(key + ".up"), up.count == 2 {
                let published = try encoder.array(key + ".q", [rows, columns]).asType(.float32)
                    * encoder.array(key + ".scale", [rows]).reshaped(rows, 1)
                w = try published + matmul(person.array(key + ".up", [rows, up[1]]).asType(.float32),
                                           person.array(key + ".down", [up[1], columns]).asType(.float32))
            } else {
                w = try person.array(key, [rows, columns])
            }
            // One at a time: a whole network waiting in 32 bits would be too much memory.
            let kept = (w.asType(.float32) * times).asType(type)
            eval(kept)
            return Dense(turned: kept.T, shift: bias ? (try person.array(name + ".bias", [rows]).asType(.float32) * times).asType(type) : nil)
        }
        func conv(_ name: String) throws -> Conv {
            guard let shape = encoder.shape("image.\(name).weight"), shape.count == 4 else { throw ModelError.badFile }
            return Conv(kernel: try encoder.array("image.\(name).weight", shape).asType(type),
                        shift: try encoder.array("image.\(name).bias", [shape[0]]).asType(type))
        }

        first = try conv("first")
        blocks = try (0..<8).map { k in
            Block(one: try conv("\(k).one"), two: try conv("\(k).two"),
                  side: encoder.shape("image.\(k).side.weight") == nil ? nil : try conv("\(k).side"),
                  stride: k > 0 && k % 2 == 0 ? 2 : 1)
        }
        embed = try dense("embed.0", width, seen, times: Float(width).squareRoot())
        let scale = 1 / Float(size).squareRoot()
        var layers: [Layer] = []
        while layers.count < 64, let wide = person.shape("encoders.\(layers.count).feed_forward.w_1.bias")?.first {
            let at = "encoders.\(layers.count)."
            func feed(_ name: String, _ normName: String) throws -> Feed {
                Feed(norm: try norm(at + normName), up: try dense(at + name + ".w_1", wide, width),
                     down: try dense(at + name + ".w_2", width, wide, times: 0.5))      // each of the two counts by half
            }
            /// What a layer adds to every query: to look for a content, and for a distance.
            func added(_ name: String) throws -> MLXArray {
                (try person.array(at + name, [heads, size]).asType(.float32).reshaped(heads, 1, size) * scale).asType(type)
            }
            guard let near = person.shape(at + "conv_module.depthwise_conv.weight"), near.count == 3, near[1] % 2 == 1
            else { throw ModelError.badFile }
            layers.append(Layer(
                heads: heads, size: size,
                start: try feed("feed_forward_macaron", "norm_ff_macaron"), end: try feed("feed_forward", "norm_ff"),
                lookNorm: try norm(at + "norm_mha"),
                query: try dense(at + "self_attn.linear_q", width, width, times: scale),
                key: try dense(at + "self_attn.linear_k", width, width),
                value: try dense(at + "self_attn.linear_v", width, width), join: try dense(at + "self_attn.linear_out", width, width),
                place: try dense(at + "self_attn.linear_pos", width, width, bias: false),
                content: try added("self_attn.pos_bias_u"), position: try added("self_attn.pos_bias_v"),
                nearNorm: try norm(at + "norm_conv"), nearIn: try dense(at + "conv_module.pointwise_cov1", 2 * width, width),
                nearKernel: try whole(at + "conv_module.depthwise_conv.weight", [width, near[1], 1]),
                nearShift: try whole(at + "conv_module.depthwise_conv.bias", [width]),
                nearOut: try dense(at + "conv_module.pointwise_cov2", width, width), last: try norm(at + "norm_final")))
        }
        guard !layers.isEmpty else { throw ModelError.badFile }
        self.layers = layers
        after = try norm("after_norm")
        self.norm = try norm("head.norm", 1e-5)
        out = try dense("head.out", wide, width)
    }

    /// The log-probability of every output at every step (`steps` per frame),
    /// row by row, for a clip's mouth crops (96x96, 25 a second).
    func logProbs(_ crops: [[UInt8]]) -> [Float] {
        let t = crops.count
        var x = embed(look(MLXArray(MouthCrop.encoderInput(crops), [t, MouthCrop.inner, MouthCrop.inner])))
        let places = places(t)
        for layer in layers {
            x = layer(x, places)
            eval(x)                                           // small pieces of GPU work, and of memory
        }
        let y = out(norm(after(x))).asType(.float32).reshaped(t * steps, outputs)
        return logSoftmax(y, axis: -1).asArray(Float.self)
    }

    /// The image layers: 512 numbers for each frame, which sees two frames
    /// back and two ahead.
    private func look(_ frames: MLXArray) -> MLXArray {
        let t = frames.dim(0), none = MLXArray.zeros([2, frames.dim(1), frames.dim(2)])
        let all = concatenated([none, frames, none])
        let pool = MaxPool2d(kernelSize: 3, stride: 2), low = MLXArray(Float(-100)).asType(type)      // below any swish
        var parts: [MLXArray] = []
        // A few frames at a time: less memory, and too little work for MLX to
        // take its faster way (Winograd, from 4096 places), which on a GPU in
        // 16 bits is not exact enough.
        for from in stride(from: 0, to: t, by: 32) {
            let to = min(from + 32, t)
            var x = stacked((0..<5).map { all[(from + $0)..<(to + $0)] }, axis: -1).asType(type)
            x = pool(padded(swish(first(x, stride: 2, padding: 3)), widths: [0, 1, 1, 0], value: low))
            for block in blocks { x = block(x) }
            x = x.mean(axes: [1, 2])
            eval(x)
            parts.append(x)
        }
        return concatenated(parts)
    }

    /// Sines of the distance between two frames, from t - 1 down to -(t - 1).
    private func places(_ t: Int) -> MLXArray {
        let distance = MLXArray((1 - t ..< t).reversed().map(Float.init), [2 * t - 1, 1])
        let slower = MLXArray(stride(from: 0, to: width, by: 2).map { exp(-Float($0) * log(10000) / Float(width)) })
        let angle = distance * slower
        return stacked([sin(angle), cos(angle)], axis: -1).reshaped(2 * t - 1, width).asType(type)
    }
}

private func swish(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

/// A matrix, kept turned (columns x rows), and what is added after it.
private struct Dense {
    let turned: MLXArray
    let shift: MLXArray?
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = matmul(x, turned)
        return shift.map { y + $0 } ?? y
    }
}

private struct Norm {
    let gain, shift: MLXArray
    let eps: Float
    func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.layerNorm(x, weight: gain, bias: shift, eps: eps) }
}

/// A convolution with the batch norm after it folded in.
private struct Conv {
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

private struct Feed {
    let norm: Norm
    let up, down: Dense
    func callAsFunction(_ x: MLXArray) -> MLXArray { x + down(maximum(up(norm(x)), MLXArray.zeros([], dtype: x.dtype))) }
}

/// A conformer layer: every frame looks at all the others (attention, which
/// also knows how far each is), then at its neighbours (a convolution).
private struct Layer {
    let heads, size: Int
    let start, end: Feed
    let lookNorm: Norm
    let query, key, value, join, place: Dense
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
        let t = x.dim(0)
        func split(_ y: MLXArray) -> MLXArray { y.reshaped(-1, heads, size).transposed(1, 0, 2) }
        let q = split(query(x)), k = split(key(x)), v = split(value(x)), p = split(place(places))
        // Row i of this holds what frame i makes of the distances t - 1 … 1 - t;
        // moved so that column j is the distance to frame j.
        let far = matmul(q + position, p.transposed(0, 2, 1))
        let moved = concatenated([MLXArray.zeros([heads, t, 1], dtype: far.dtype), far], axis: -1)
            .reshaped(heads, 2 * t, t)[0..., 1...].reshaped(heads, t, 2 * t - 1)[0..., 0..., 0..<t]
        let score = matmul(q + content, k.transposed(0, 2, 1)) + moved
        return join(matmul(softmax(score, axis: -1, precise: true), v).transposed(1, 0, 2).reshaped(t, heads * size))
    }

    private func near(_ x: MLXArray) -> MLXArray {
        let halves = split(nearIn(x), parts: 2, axis: -1)
        let gated = expandedDimensions(halves[0] * sigmoid(halves[1]), axis: 0)
        let y = conv1d(gated, nearKernel, padding: nearKernel.dim(1) / 2, groups: nearKernel.dim(0)) + nearShift
        return nearOut(swish(y[0]))
    }
}
