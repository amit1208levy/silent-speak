// The personal network on top of the fixed visual encoder: the same shape as
// silentspeak/personal.py's Head. LayerNorm, Linear to 256, GELU, a 2-layer
// bidirectional GRU, and a Linear layer to letters (index 0 is the CTC blank).
import MLX
import MLXNN

/// MLXNN's GRU, the same parameters and the same numbers, but it takes each
/// frame from one split of the sequence instead of slicing it out. MLX's
/// gradient of a slice is a zero array the size of the whole sequence, one
/// per frame: memory grew with the square of the clip's length, and a
/// training step on 20-second clips needed gigabytes (iOS closed the app).
/// A split's gradient is one array.
final class SplitGRU: GRU {
    override func callAsFunction(_ x: MLXArray, hidden: MLXArray? = nil) -> MLXArray {
        let x = b.map { addMM($0, x, wx.T) } ?? matmul(x, wx.T)
        let frames = x.dim(-2)
        guard frames > 0 else { return x[.ellipsis, ..<hiddenSize] }
        let rzs = split(x[.ellipsis, .stride(to: -hiddenSize)], parts: frames, axis: -2)
        let ns = split(x[.ellipsis, .stride(from: -hiddenSize)], parts: frames, axis: -2)
        var hidden = hidden
        var all = [MLXArray]()
        all.reserveCapacity(frames)
        for t in 0..<frames {
            var rz = rzs[t].squeezed(axis: -2)
            var hProjN: MLXArray?
            if let h = hidden {
                let hProj = matmul(h, wh.T)
                hProjN = hProj[.ellipsis, .stride(from: -hiddenSize)]
                if let bhn { hProjN = hProjN! + bhn }
                rz = rz + hProj[.ellipsis, .stride(to: -hiddenSize)]
            }
            rz = sigmoid(rz)
            let parts = split(rz, parts: 2, axis: -1)
            let r = parts[0], z = parts[1]
            var n = ns[t].squeezed(axis: -2)
            if let hProjN {
                n = n + r * hProjN
            } else if let bhn {
                n = n + r * bhn
            }
            n = tanh(n)
            let next = hidden.map { (1 - z) * n + z * $0 } ?? (1 - z) * n
            hidden = next
            all.append(next)
        }
        return stacked(all, axis: -2)
    }
}

/// One bidirectional GRU layer over a padded batch. The backward direction
/// reads each item from its own last frame, not from the padding.
final class BiGRU: Module {
    @ModuleInfo(key: "fwd") var fwd: SplitGRU
    @ModuleInfo(key: "bwd") var bwd: SplitGRU

    init(inputSize: Int, hiddenSize: Int) {
        _fwd.wrappedValue = SplitGRU(inputSize: inputSize, hiddenSize: hiddenSize)
        _bwd.wrappedValue = SplitGRU(inputSize: inputSize, hiddenSize: hiddenSize)
    }

    /// x: (B, T, D). reverse: (B, T, D) gather indices that flip each item
    /// within its length (flipping twice restores the order).
    func callAsFunction(_ x: MLXArray, reverse: MLXArray) -> MLXArray {
        let f = fwd(x)
        let back = bwd(takeAlong(x, reverse[0..., 0..., ..<x.dim(2)], axis: 1))
        let h = back.dim(2)
        return concatenated([f, takeAlong(back, reverse[0..., 0..., ..<h], axis: 1)], axis: 2)
    }
}

public final class Head: Module {
    public let inputSize: Int
    public let hiddenSize: Int
    public let outputs: Int

    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "proj") var proj: Linear
    @ModuleInfo(key: "rnn1") var rnn1: BiGRU
    @ModuleInfo(key: "rnn2") var rnn2: BiGRU
    @ModuleInfo(key: "out") var out: Linear
    @ModuleInfo var dropIn: Dropout
    @ModuleInfo var drop: Dropout

    public init(outputs: Int, inputSize: Int = 768, hiddenSize: Int = 256, dropout: Float = 0.3) {
        Runtime.ready
        self.inputSize = inputSize
        self.hiddenSize = hiddenSize
        self.outputs = outputs
        _norm.wrappedValue = LayerNorm(dimensions: inputSize)
        _proj.wrappedValue = Linear(inputSize, hiddenSize)
        _rnn1.wrappedValue = BiGRU(inputSize: hiddenSize, hiddenSize: hiddenSize)
        _rnn2.wrappedValue = BiGRU(inputSize: 2 * hiddenSize, hiddenSize: hiddenSize)
        _out.wrappedValue = Linear(2 * hiddenSize, outputs)
        _dropIn.wrappedValue = Dropout(p: 0.2)
        _drop.wrappedValue = Dropout(p: dropout)
    }

    /// Gather indices that flip each item of a padded batch within its own
    /// length, shape (B, T, width): padding frames stay where they are.
    public static func reverseIndex(lengths: [Int], frames: Int, width: Int) -> MLXArray {
        var idx = [Int32](repeating: 0, count: lengths.count * frames)
        for (b, n) in lengths.enumerated() {
            for t in 0..<frames { idx[b * frames + t] = Int32(t < n ? n - 1 - t : t) }
        }
        let r = MLXArray(idx, [lengths.count, frames, 1])
        return broadcast(r, to: [lengths.count, frames, width])
    }

    /// x: (B, T, inputSize) -> log-probabilities (B, T, outputs).
    public func callAsFunction(_ x: MLXArray, lengths: [Int]) -> MLXArray {
        let width = max(hiddenSize, 2 * hiddenSize)
        let rev = Head.reverseIndex(lengths: lengths, frames: x.dim(1), width: width)
        return forward(x, reverse: rev)
    }

    func forward(_ x: MLXArray, reverse: MLXArray) -> MLXArray {
        var h = drop(gelu(proj(dropIn(norm(x)))))
        h = rnn1(h, reverse: reverse)
        h = rnn2(drop(h), reverse: reverse)
        return logSoftmax(out(drop(h)), axis: -1)
    }
}
