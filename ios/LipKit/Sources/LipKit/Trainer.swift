// Training a new personal model from recordings: the same recipe as fit() in
// silentspeak/personal.py (AdamW, one-cycle schedule, gradient clipping, the
// best epoch on held-back recordings, a time budget).
import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// A small seeded random generator, so a training run can be repeated.
public struct SeededRandom: RandomNumberGenerator {
    var state: UInt64
    public init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }
    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func gaussian() -> Float {
        let u1 = Double.random(in: Double.ulpOfOne..<1, using: &self), u2 = Double.random(in: 0..<1, using: &self)
        return Float((-2 * log(u1)).squareRoot() * cos(2 * .pi * u2))
    }
}

public enum Augment {
    /// Speak a bit faster or slower, hide two short stretches, add a little noise.
    public static func apply(_ f: Features, rng: inout SeededRandom) -> Features {
        let rate = Double.random(in: 0.85...1.15, using: &rng)
        let n = max(4, Int((Double(f.frames) / rate).rounded()))
        var v = [Float](repeating: 0, count: n * f.width)
        for i in 0..<n {
            let src = n == 1 ? 0 : Int((Double(i) * Double(f.frames - 1) / Double(n - 1)).rounded())
            v.replaceSubrange(i * f.width..<(i + 1) * f.width, with: f.values[src * f.width..<(src + 1) * f.width])
        }
        for _ in 0..<2 {
            let w = Int.random(in: 0...max(1, n / 10), using: &rng)
            let s = Int.random(in: 0...max(0, n - w), using: &rng)
            if w > 0 { for i in s * f.width..<min(n, s + w) * f.width { v[i] = 0 } }
        }
        for i in v.indices { v[i] += 0.01 * rng.gaussian() }
        return Features(frames: n, width: f.width, values: v)
    }
}

/// PyTorch's OneCycleLR with its defaults (cosine, warm-up share, momentum
/// cycled between 0.85 and 0.95), so the phone trains as the computer does.
public struct OneCycle {
    public let maxLR: Float, total: Int, warmup: Double
    let initial: Float, minimum: Float

    public init(maxLR: Float, total: Int, warmup: Double = 0.15) {
        self.maxLR = maxLR
        self.total = max(total, 2)
        self.warmup = warmup
        initial = maxLR / 25
        minimum = initial / 1e4
    }

    static func anneal(_ a: Float, _ b: Float, _ pct: Double) -> Float {
        b + (a - b) / 2 * Float(cos(Double.pi * pct) + 1)
    }

    /// (learning rate, beta1) for step k, counted from 0.
    public func at(_ k: Int) -> (Float, Float) {
        let end1 = warmup * Double(total) - 1, end2 = Double(total - 1)
        if Double(k) <= end1 {
            let p = Double(k) / end1
            return (Self.anneal(initial, maxLR, p), Self.anneal(0.95, 0.85, p))
        }
        // An epoch can have a step or two more than planned (see
        // Trainer.batches): stay at the end of the cycle then.
        let p = min(1, (Double(k) - end1) / (end2 - end1))
        return (Self.anneal(maxLR, minimum, p), Self.anneal(0.85, 0.95, p))
    }
}

public struct TrainInfo: Sendable, Codable {
    public var epochs: Int
    public var plannedEpochs: Int
    public var bestEpoch: Int
    public var seconds: Double
    public var steps: Int
    /// Trained on from the previous model (nil in scores saved before this existed).
    public var continued: Bool?
    /// No epoch beat the previous model on dev, so it was kept as it was.
    public var keptPrevious: Bool?
}

/// How a continued training differs from one from scratch.
public struct ContinueSettings: Sendable {
    public var maxLR: Float = 1e-3
    public var steps = 600
    public init(maxLR: Float = 1e-3, steps: Int = 600) {
        self.maxLR = maxLR
        self.steps = steps
    }
}

public enum Trainer {
    /// A batch is padded to its longest clip, and the memory a training step
    /// needs grows with the padded frames of the batch: a few clips of 20
    /// seconds among 8-second ones made a step need well over a gigabyte
    /// more, and iOS closed the app. So a batch holds at most as many padded
    /// frames as `maxItems` clips of 8 seconds (200 frames at 25 fps).
    public static let framesPerItem = 200

    /// The batches of one epoch, as indices into `lengths` (frames per clip):
    /// a random order, in which clips of similar length are put together
    /// (sorted within windows of a few batches, so short clips are not padded
    /// to a long one's length), cut so that no batch has more than
    /// `maxItems` clips or more than `maxPadded` frames once padded (a clip
    /// longer than that is a batch of its own); then the batches shuffled.
    public static func batches(lengths: [Int], maxItems: Int, maxPadded: Int,
                               rng: inout SeededRandom) -> [[Int]] {
        var order = Array(lengths.indices)
        order.shuffle(using: &rng)
        let window = maxItems * 8
        var sorted: [Int] = []
        for s in stride(from: 0, to: order.count, by: window) {
            sorted += order[s..<min(s + window, order.count)].sorted { lengths[$0] < lengths[$1] }
        }
        var out: [[Int]] = [], current: [Int] = [], longest = 0
        for i in sorted {
            let padded = max(longest, lengths[i]) * (current.count + 1)
            if !current.isEmpty, current.count >= maxItems || padded > maxPadded {
                out.append(current)
                current = []
                longest = 0
            }
            current.append(i)
            longest = max(longest, lengths[i])
        }
        if !current.isEmpty { out.append(current) }
        out.shuffle(using: &rng)
        return out
    }

    /// Train a new model; returns the best one on dev (or on training loss
    /// when there is no dev set). progress(epoch, epochs, score) after each
    /// epoch; onStep(steps done) after each optimiser step; return false from
    /// shouldContinue to stop early (checked after every step). device, when
    /// given, is asked before every step which device to run it on (nil: the
    /// default one, or the CPU while `Compute.inBackground`, where iOS does
    /// not let an iPhone use the GPU).
    ///
    /// pronouncer: for a model of sounds (vocab: Pronouncer.vocab).
    ///
    /// With `from`, training continues from that model (when its vocabulary
    /// and sizes match; otherwise it starts from scratch), with a gentler,
    /// shorter schedule; and the result is the previous model itself unless
    /// an epoch scores better on dev, so continuing never makes it worse there.
    public static func fit(train: [Sample], dev: [Sample], vocab: [String], maxSeconds: Double = 300,
                           maxEpochs: Int = 200, seed: UInt64 = 0, hiddenSize: Int = 256,
                           pronouncer: Pronouncer? = nil,
                           from previous: PersonalModel? = nil, continuing: ContinueSettings = ContinueSettings(),
                           progress: ((Int, Int, Double) -> Void)? = nil,
                           onStep: ((Int) -> Void)? = nil,
                           shouldContinue: (() -> Bool)? = nil,
                           device: (() -> Device?)? = nil) -> (PersonalModel, TrainInfo) {
        precondition(!train.isEmpty, "nothing to train on")
        func onDevice<R>(_ body: () -> R) -> R {
            if let d = device?() { return Device.withDefaultDevice(d, body) }
            return Compute.run(body)
        }
        MLXRandom.seed(seed)
        var rng = SeededRandom(seed: seed)
        let width = train[0].features.width
        let head = Head(outputs: vocab.count + 1, inputSize: width, hiddenSize: hiddenSize)
        let model = PersonalModel(vocab: vocab, head: head, pronouncer: pronouncer)
        model.lengthPrior = model.lengthPrior(of: (train + dev).map { ($0.text, $0.features.frames) })
        let base = previous.flatMap { p -> PersonalModel? in
            p.vocab == vocab && p.head.inputSize == width && p.head.hiddenSize == hiddenSize ? p : nil
        }
        if let base {
            onDevice {
                head.update(parameters: ModuleParameters.unflattened(base.head.parameters().flattened().map { ($0.0, $0.1 * 1) }))
                eval(head)
            }
        }
        let batchSize = train.count >= 64 ? 16 : 8
        let clipFrames = train.map(\.features.frames)
        func epochBatches() -> [[Int]] {
            batches(lengths: clipFrames, maxItems: batchSize, maxPadded: batchSize * framesPerItem, rng: &rng)
        }
        // The first epoch's count (later ones may differ by a step or two).
        let stepsPerEpoch = { () -> Int in
            var copy = rng
            return batches(lengths: clipFrames, maxItems: batchSize, maxPadded: batchSize * framesPerItem,
                           rng: &copy).count
        }()
        // About 1500 optimiser steps whatever the data size (fewer when
        // continuing); the time budget may cut it.
        let wanted = base == nil ? 1500.0 : Double(continuing.steps)
        let planned = min(maxEpochs, max(base == nil ? 20 : 4, Int((wanted / Double(stepsPerEpoch)).rounded(.up))))
        let opt = AdamW(learningRate: 2e-4, weightDecay: 1e-2, biasCorrection: true)
        let targets = train.map { model.encode($0.text) }

        let lossAndGrad = valueAndGrad(model: head) { (m: Head, a: [MLXArray]) -> [MLXArray] in
            // a: x, reverse, ext, skip, ends, active, target lengths as float
            [m.ctcLoss(a)]
        }

        let started = Date()
        var best = Double.infinity, bestEpoch = 0, steps = 0
        var warm: Date?   // after the first step, which also pays for warm-up
        var bestParams = [(String, MLXArray)]()
        var schedule: OneCycle?
        // Continuing: the previous model is the one to beat on dev.
        if base != nil, !dev.isEmpty {
            head.train(false)
            best = onDevice { model.evaluate(dev)?.cer } ?? .infinity
            bestEpoch = -1
            bestParams = onDevice {
                let p = head.parameters().flattened().map { ($0.0, $0.1 * 1) }
                eval(p.map(\.1))
                return p
            }
        }

        func runEpoch(_ epoch: Int, _ epochs: Int) {
            head.train(true)
            var total = 0.0
            for ids in epochBatches() {
                let feats = ids.map { Augment.apply(train[$0].features, rng: &rng) }
                let lengths = feats.map(\.frames)
                let frames = lengths.max()!
                var x = [Float](repeating: 0, count: ids.count * frames * width)
                for (b, f) in feats.enumerated() {
                    x.replaceSubrange(b * frames * width..<(b * frames * width + f.values.count), with: f.values)
                }
                if let s = schedule {
                    let (lr, b1) = s.at(steps - stepsPerEpoch)
                    opt.learningRate = lr
                    opt.betas = (b1, 0.999)
                }
                let loss: Float = onDevice {
                    let tg = CTCTargets(targets: ids.map { targets[$0] }, inputLengths: lengths, frames: frames)
                    let args = [MLXArray(x, [ids.count, frames, width]),
                                Head.reverseIndex(lengths: lengths, frames: frames, width: 2 * hiddenSize),
                                tg.ext, tg.skip, tg.ends, tg.active, tg.lengths]
                    let (loss, grads) = lossAndGrad(head, args)
                    let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: 5)
                    opt.update(model: head, gradients: clipped)
                    eval(head, opt, loss[0])
                    return loss[0].item(Float.self)
                }
                total += Double(loss) * Double(ids.count)
                steps += 1
                if warm == nil { warm = Date() }
                onStep?(steps)
                if let shouldContinue, !shouldContinue() { break }
            }
            head.train(false)
            let score = dev.isEmpty ? total / Double(train.count) : (onDevice { model.evaluate(dev)?.cer } ?? .infinity)
            if score < best {
                best = score
                bestEpoch = epoch
                bestParams = onDevice {
                    let p = head.parameters().flattened().map { ($0.0, $0.1 * 1) }
                    eval(p.map(\.1))
                    return p
                }
            }
            progress?(epoch + 1, epochs, score)
        }

        runEpoch(0, planned)
        // Size the schedule from the first epoch without its first step, which
        // is slower (warm-up) and would otherwise make the plan too short.
        let now = Date()
        var perEpoch = now.timeIntervalSince(started)
        if stepsPerEpoch > 1, let warm {
            perEpoch = now.timeIntervalSince(warm) * Double(stepsPerEpoch) / Double(stepsPerEpoch - 1)
        }
        perEpoch = max(perEpoch, 1e-3)
        let left = maxSeconds - now.timeIntervalSince(started)
        let epochs = max(2, min(planned, 1 + Int(left / perEpoch)))
        schedule = OneCycle(maxLR: base == nil ? 2e-3 : continuing.maxLR, total: (epochs - 1) * stepsPerEpoch)
        for epoch in 1..<epochs {
            if let shouldContinue, !shouldContinue() { break }
            runEpoch(epoch, epochs)
        }
        head.update(parameters: ModuleParameters.unflattened(bestParams))
        head.train(false)
        onDevice { eval(head) }
        return (model, TrainInfo(epochs: epochs, plannedEpochs: planned, bestEpoch: bestEpoch + 1,
                                 seconds: Date().timeIntervalSince(started), steps: steps,
                                 continued: base != nil, keptPrevious: base != nil && bestEpoch < 0))
    }
}

extension Head {
    /// The training loss on prepared arrays (see Trainer.fit).
    func ctcLoss(_ a: [MLXArray]) -> MLXArray {
        let lp = forward(a[0], reverse: a[1])
        return CTC.meanLoss(lp, CTCTargets(ext: a[2], skip: a[3], ends: a[4], active: a[5], lengths: a[6]))
    }
}
