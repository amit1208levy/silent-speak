// Connectionist temporal classification (CTC): how likely a letter sequence
// is under the model's per-frame letter probabilities, summed over every way
// of aligning the letters to the frames. Written with MLX operations so MLX
// can differentiate it for training. Blank is index 0.
import MLX

/// Everything about a batch of targets that is fixed before training: built
/// once on the CPU, then used as plain arrays.
public struct CTCTargets {
    public let ext: MLXArray        // (B, S) int32: blank, y1, blank, y2, ..., blank
    public let skip: MLXArray       // (B, S) bool: may jump straight from s-2 to s
    public let ends: MLXArray       // (B, 2) int32: the two states a path may end in
    public let active: MLXArray     // (B, T) bool: frame t is inside this item
    public let lengths: MLXArray    // (B) float: target lengths

    public init(ext: MLXArray, skip: MLXArray, ends: MLXArray, active: MLXArray, lengths: MLXArray) {
        self.ext = ext
        self.skip = skip
        self.ends = ends
        self.active = active
        self.lengths = lengths
    }

    public init(targets: [[Int]], inputLengths: [Int], frames: Int) {
        let b = targets.count
        let u = max(1, targets.map(\.count).max() ?? 1)
        let s = 2 * u + 1
        var ext = [Int32](repeating: 0, count: b * s)
        var skip = [Bool](repeating: false, count: b * s)
        var ends = [Int32](repeating: 0, count: b * 2)
        var active = [Bool](repeating: false, count: b * frames)
        for (i, y) in targets.enumerated() {
            for (k, c) in y.enumerated() { ext[i * s + 2 * k + 1] = Int32(c) }
            for k in stride(from: 3, to: 2 * y.count + 1, by: 2) where y[(k - 1) / 2] != y[(k - 3) / 2] {
                skip[i * s + k] = true
            }
            ends[2 * i] = Int32(2 * y.count)
            ends[2 * i + 1] = Int32(max(2 * y.count - 1, 0))
            for t in 0..<min(inputLengths[i], frames) { active[i * frames + t] = true }
        }
        self.ext = MLXArray(ext, [b, s])
        self.skip = MLXArray(skip, [b, s])
        self.ends = MLXArray(ends, [b, 2])
        self.active = MLXArray(active, [b, frames])
        self.lengths = MLXArray(targets.map { Float($0.count) })
    }
}

public enum CTC {
    /// Stands for log(0); finite so that gradients stay finite.
    static let never: Float = -1e9

    /// Negative log-likelihood of each target, shape (B). logProbs: (B, T, C),
    /// already log-softmaxed. A target that cannot fit in its frames gets a
    /// huge value (about 1e9) instead of infinity.
    public static func nll(_ logProbs: MLXArray, _ tg: CTCTargets) -> MLXArray {
        let b = logProbs.dim(0), frames = logProbs.dim(1), s = tg.ext.dim(1)
        // Probability of each extended label at each frame: (B, T, S).
        let idx = broadcast(expandedDimensions(tg.ext, axis: 1), to: [b, frames, s])
        let emit = takeAlong(logProbs, idx, axis: 2)
        // One piece per frame, from a split: the gradient of slicing a frame
        // out is an array the size of all of emit, one per frame (see SplitGRU).
        let emits = frames > 0 ? split(emit, parts: frames, axis: 1).map { $0.squeezed(axis: 1) } : []
        let neg = MLXArray(never)
        let start = MLXArray((0..<s).map { $0 < 2 }, [1, s])
        var alpha = which(start, emits.first ?? broadcast(neg, to: [b, s]), neg)
        let pad1 = broadcast(neg, to: [b, 1]), pad2 = broadcast(neg, to: [b, 2])
        for t in 1..<max(frames, 1) {
            let a1 = concatenated([pad1, alpha[0..., ..<(s - 1)]], axis: 1)
            let a2 = which(tg.skip, concatenated([pad2, alpha[0..., ..<(s - 2)]], axis: 1), neg)
            let next = logSumExp(stacked([alpha, a1, a2], axis: 0), axis: 0) + emits[t]
            alpha = which(expandedDimensions(tg.active[0..., t], axis: 1), next, alpha)
        }
        let last = takeAlong(alpha, tg.ends, axis: 1)
        // An empty target ends only in state 0, which both end indices name.
        let empty = tg.lengths .== MLXArray(Float(0))
        let ll = which(empty, last[0..., 0], logSumExp(last, axis: 1))
        return -ll
    }

    /// The training loss, as PyTorch's CTCLoss(reduction: mean, zero_infinity:
    /// true): each item's loss divided by its target length, averaged.
    public static func meanLoss(_ logProbs: MLXArray, _ tg: CTCTargets) -> MLXArray {
        let n = nll(logProbs, tg)
        let finite = n .< MLXArray(Float(1e8))
        return (which(finite, n, MLXArray(Float(0))) / maximum(tg.lengths, MLXArray(Float(1)))).mean()
    }
}
