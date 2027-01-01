import Foundation
import MLX
import MLXNN
import Testing
@testable import LipKit

func fixture(_ name: String) throws -> ([String: MLXArray], [String: String]) {
    let url = Bundle.module.url(forResource: name, withExtension: "safetensors", subdirectory: "Fixtures")!
    return try loadArraysAndMetadata(url: url)
}

func json<T: Decodable>(_ s: String?, _: T.Type) throws -> T {
    try JSONDecoder().decode(T.self, from: Data(s!.utf8))
}

@Suite struct TextTests {
    @Test func normalizeMatchesPython() {
        #expect(TextNorm.normalize("  Hello,   World! ") == "hello world")
        #expect(TextNorm.normalize("שָׁלוֹם, עוֹלָם") == "שלום עולם")
        #expect(TextNorm.normalize("צה\"ל ג'ירפה") == "צהל גירפה")
        #expect(TextNorm.normalize("ok-ok") == "ok ok")
    }

    @Test func errorRates() {
        #expect(TextNorm.cer(ref: "abc", hyp: "abd") == 1.0 / 3)
        #expect(TextNorm.wer(ref: "a b c d", hyp: "a x c") == 0.5)
        #expect(TextNorm.errors(ref: "", hyp: "", words: true) == (0, 1))
    }

    @Test func splitsMatchZlib() {
        // zlib.crc32 values computed in Python
        #expect(CRC32.of("hello") == 907_060_870)
        #expect(CRC32.of("שלום") == 0xA098_974D)
    }
}

@Suite struct CTCTests {
    @Test func matchesPyTorch() throws {
        let (a, m) = try fixture("ctc")
        let targets = try json(m["targets"], [[Int]].self)
        let lengths = try json(m["lengths"], [Int].self)
        let expected = try json(m["nll"], [Float?].self)
        let mean = try json(m["mean"], Float.self)
        let lp = a["lp"]!
        let tg = CTCTargets(targets: targets, inputLengths: lengths, frames: lp.dim(1))
        let got = CTC.nll(lp, tg).asArray(Float.self)
        for (g, e) in zip(got, expected) {
            if let e { #expect(abs(g - e) < 1e-3, "\(g) vs \(e)") } else { #expect(g > 1e8) }
        }
        #expect(abs(CTC.meanLoss(lp, tg).item(Float.self) - mean) < 1e-4)
    }

    @Test func gradientsAreFinite() {
        let lp = logSoftmax(MLXRandom.normal([2, 6, 4]), axis: -1)
        let tg = CTCTargets(targets: [[1, 2], [3, 3, 3, 3]], inputLengths: [6, 6], frames: 6)
        let g = grad({ (x: MLXArray) in CTC.meanLoss(logSoftmax(x, axis: -1), tg) })(lp)
        #expect(all(isFinite(g)).item(Bool.self))
    }
}

@Suite struct HeadTests {
    @Test func matchesPyTorch() throws {
        let (a, m) = try fixture("head")
        let lengths = try json(m["lengths"], [Int].self)
        let head = Head(outputs: Int(m["outputs"]!)!, inputSize: Int(m["input"]!)!, hiddenSize: Int(m["hidden"]!)!)
        var weights = [String: MLXArray]()
        for (k, v) in a where k.hasPrefix("w.") { weights[String(k.dropFirst(2))] = v }
        try head.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        head.train(false)
        let y = head(a["x"]!, lengths: lengths)
        let e = a["y"]!
        for (b, n) in lengths.enumerated() {
            let diff = abs(y[b, ..<n] - e[b, ..<n]).max().item(Float.self)
            #expect(diff < 1e-4, "item \(b): max difference \(diff)")
        }
    }

    @Test func saveAndLoadKeepTheModel() throws {
        let head = Head(outputs: 4, inputSize: 8, hiddenSize: 4)
        let model = PersonalModel(vocab: [" ", "a", "b"], head: head, version: 3)
        let f = Features(frames: 5, width: 8, values: (0..<40).map { Float($0) / 40 })
        let before = model.logProbs(f)
        let copy = try PersonalModel.from(data: try model.toData())
        #expect(copy.vocab == model.vocab && copy.version == 3)
        #expect(abs(copy.logProbs(f) - before).max().item(Float.self) < 1e-6)
    }
}

@Suite struct ScheduleTests {
    @Test func oneCycleMatchesPyTorch() {
        // torch OneCycleLR(max_lr=2e-3, total_steps=100, pct_start=0.15): lr and beta1 at steps 0, 14, 50 and 99
        let s = OneCycle(maxLR: 2e-3, total: 100)
        let expected: [(Int, Float, Float)] = [(0, 8e-5, 0.95), (14, 2e-3, 0.85), (50, 0.0012379382, 0.88810324)]
        for (k, lr, b1) in expected {
            let (l, b) = s.at(k)
            #expect(abs(l - lr) < 1e-7 && abs(b - b1) < 1e-6, "step \(k): \(l) \(b)")
        }
        #expect(abs(s.at(99).0 - 8e-9) < 1e-12 && abs(s.at(99).1 - 0.95) < 1e-6)
    }
}

@Suite(.serialized) struct TrainingTests {
    /// A toy alphabet whose letters each have their own feature pattern: a
    /// working trainer must learn to read it.
    @Test func learnsAToyAlphabet() {
        var rng = SeededRandom(seed: 7)
        let letters = ["a", "b", "c", "d"], width = 12
        let proto = letters.map { _ in (0..<width).map { _ in Float.random(in: -1...1, using: &rng) } }
        func sample(_ word: String) -> Sample {
            var v = [Float]()
            for ch in word { let p = proto[letters.firstIndex(of: String(ch))!]; for _ in 0..<3 { v += p } }
            return Sample(features: Features(frames: v.count / width, width: width, values: v), text: word)
        }
        let words = ["ab", "ba", "cd", "dc", "abc", "cab", "dab", "bad", "cad", "acd", "bcd", "dcb"]
        let train = (0..<4).flatMap { _ in words.map(sample) }
        let vocab = PersonalModel.buildVocab(words)
        let (model, info) = Trainer.fit(train: train, dev: [], vocab: vocab, maxSeconds: 60, maxEpochs: 40, hiddenSize: 16)
        let r = model.evaluate(words.map(sample), candidates: words)!
        #expect(info.epochs >= 2)
        #expect(r.cer < 0.2, "toy CER \(r.cer)")
        #expect((r.sentenceAccuracy ?? 0) > 0.8)

        // Continuing from it, on the CPU (as the app does in the background):
        // never worse on dev than the model it started from.
        let dev = words.map(sample)
        let before = model.evaluate(dev)!.cer
        let calls = Counter()
        let (next, more) = Trainer.fit(train: train, dev: dev, vocab: vocab, maxSeconds: 30, maxEpochs: 10,
                                       hiddenSize: 16, from: model,
                                       device: { calls.add(); return .cpu })
        #expect(more.continued == true)
        #expect(calls.value > 0)
        #expect(next.evaluate(dev)!.cer <= before + 1e-9)
    }

    /// A 20-second clip (500 frames, the most a piece can have) makes a chain
    /// of thousands of operations, and MLX's gradient recursed through all of
    /// them: on a background thread's 512 KB stack the app crashed. On the
    /// big-stack thread a training step on it must work.
    @Test func trainsOnATwentySecondClip() {
        var rng = SeededRandom(seed: 3)
        let width = 8, frames = 500  // Encoder.maxFrames in the app
        let values = (0..<frames * width).map { _ in Float.random(in: -1...1, using: &rng) }
        let sample = Sample(features: Features(frames: frames, width: width, values: values),
                            text: "שלום לכולם מה שלומכם היום")
        let vocab = PersonalModel.buildVocab([sample.text])
        let info = Compute.onBigStack {
            Trainer.fit(train: [sample], dev: [], vocab: vocab, maxSeconds: 60, maxEpochs: 1, hiddenSize: 8).1
        }
        #expect(info.epochs >= 1)
    }

    /// What is said while a model trains is read beside the training: from
    /// another thread, on the same GPU (CI's app job tries this on a Mac's).
    @Test func lipsAreReadBesideATraining() async throws {
        let encoder = try MouthEncoder(EnglishTests.encoder), english = try StockModel(EnglishTests.reader)
        let clip = try EnglishTests.crops([0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3])
        let alone = try encoder.features(clip), said = try english.read(alone)
        var rng = SeededRandom(seed: 11)
        let train = (0..<40).map { k in
            Sample(features: Features(frames: 20 + k, width: 32, values: (0..<(20 + k) * 32).map { _ in Float.random(in: -1...1, using: &rng) }),
                   text: ["ab", "bca", "cab"][k % 3])
        }
        let ended = Counter()
        let training = Task.detached { () -> Int in
            defer { ended.add() }
            return Compute.onBigStack {
                Trainer.fit(train: train, dev: [], vocab: PersonalModel.buildVocab(train.map(\.text)), maxSeconds: 4, hiddenSize: 32).1.epochs
            }
        }
        var times = 0
        while ended.value == 0 {
            let f = try encoder.features(clip)
            #expect(MouthEncoder.difference(f.values, alone.values, alone.width) < 0.01)
            #expect(try english.read(f) == said)
            times += 1
        }
        #expect(await training.value > 0)
        #expect(times > 1)
        print("beside: \(times) clips read in \(await training.value) rounds of training")
    }
}

@Suite struct BatchTests {
    /// Every clip once per epoch; no batch over the limits; and with long
    /// clips among short ones, a batch with a long clip holds few clips.
    @Test func keepsBatchesWithinTheFrameBudget() {
        var rng = SeededRandom(seed: 5)
        let lengths = (0..<637).map { i in i % 5 == 0 ? Int.random(in: 300...500, using: &rng)
                                                       : Int.random(in: 40...200, using: &rng) }
        let budget = 16 * Trainer.framesPerItem
        let batches = Trainer.batches(lengths: lengths, maxItems: 16, maxPadded: budget, rng: &rng)
        #expect(batches.flatMap { $0 }.sorted() == Array(lengths.indices))
        for b in batches {
            #expect(b.count <= 16)
            #expect(b.count == 1 || b.map { lengths[$0] }.max()! * b.count <= budget)
        }
        // Short clips still come 16 at a time (as before), mostly.
        #expect(batches.filter { $0.count == 16 }.count > 15)
    }

    @Test func aClipOverTheBudgetIsABatchOfItsOwn() {
        var rng = SeededRandom(seed: 1)
        let batches = Trainer.batches(lengths: [100, 900, 100], maxItems: 8, maxPadded: 800, rng: &rng)
        #expect(batches.contains([1]))
        #expect(batches.flatMap { $0 }.sorted() == [0, 1, 2])
    }
}

@Suite struct BigStackTests {
    @Test func returnsTheResultFromAnotherThread() {
        let caller = Thread.current
        let (value, elsewhere) = Compute.onBigStack { (21 * 2, Thread.current != caller) }
        #expect(value == 42)
        #expect(elsewhere)
    }
}

private final class Counter: @unchecked Sendable {
    private(set) var value = 0
    func add() { value += 1 }
}

@Suite struct MouthCropTests {
    /// The live view is the recording's crop (its 88x88 centre) when the
    /// points do not move.
    @Test func liveViewIsTheRecordingsCrop() throws {
        var rng = SeededRandom(seed: 3)
        let img = GrayImage(width: 160, height: 120, pixels: (0..<(160 * 120)).map { _ in UInt8.random(in: 0...255, using: &rng) })
        let p: FacePoints = [SIMD2(60, 40), SIMD2(100, 41), SIMD2(80, 70), SIMD2(81, 90)]
        let full = try MouthCrop.crops(frames: [img, img, img], points: [p, p, p])[1]
        let live = try #require(MouthCrop.liveView(img, recent: [p, p]))
        let off = (MouthCrop.size - MouthCrop.inner) / 2
        let centre = (off..<(off + MouthCrop.inner)).flatMap { y in full[(y * MouthCrop.size + off)..<(y * MouthCrop.size + off + MouthCrop.inner)] }
        #expect(live == centre)
        #expect(MouthCrop.liveView(img, recent: []) == nil)
    }

    @Test func similarityFitAndInverse() {
        let t = Similarity(a: 0.8, b: 0.3, tx: 12, ty: -5)
        let src: [SIMD2<Float>] = [SIMD2(10, 20), SIMD2(60, 22), SIMD2(35, 60), SIMD2(36, 80)]
        let fit = Similarity.fit(from: src, to: src.map(t.apply))!
        #expect(abs(fit.a - t.a) < 1e-4 && abs(fit.b - t.b) < 1e-4 && abs(fit.tx - t.tx) < 1e-2 && abs(fit.ty - t.ty) < 1e-2)
        let p = SIMD2<Float>(7, 9)
        let back = t.inverse.apply(t.apply(p))
        #expect(abs(back.x - p.x) < 1e-4 && abs(back.y - p.y) < 1e-4)
    }

    @Test func fillsMissingFrames() {
        let a: FacePoints = Array(repeating: SIMD2(0, 0), count: 4)
        let b: FacePoints = Array(repeating: SIMD2(4, 8), count: 4)
        let out = MouthCrop.fillMissing([nil, a, nil, nil, b, nil])!
        #expect(out[0] == a && out[5] == b)
        #expect(out[2][0] == SIMD2(4.0 / 3, 8.0 / 3))
        #expect(MouthCrop.fillMissing([nil, nil]) == nil)
    }

    /// Real browser frames: the crops must match the Python ones.
    @Test func matchesPython() throws {
        let (a, _) = try fixture("crop")
        let frames = a["frames"]!, pts = a["points"]!.asArray(Float.self), expected = a["crops"]!
        let n = frames.dim(0), h = frames.dim(1), w = frames.dim(2)
        let rgb = frames.asArray(UInt8.self)
        var grays = [GrayImage](), points = [FacePoints?]()
        for i in 0..<n {
            let slice = Array(rgb[(i * h * w * 3)..<((i + 1) * h * w * 3)])
            grays.append(slice.withUnsafeBufferPointer {
                GrayImage(width: w, height: h, bytes: $0, bytesPerRow: w * 3, order: .rgb)
            })
            let p = (0..<4).map { SIMD2<Float>(pts[i * 8 + 2 * $0], pts[i * 8 + 2 * $0 + 1]) }
            points.append(p[0].x.isNaN ? nil : p)
        }
        let crops = try MouthCrop.crops(frames: grays, points: points)
        let want = expected.asArray(UInt8.self)
        var maxDiff = 0, total = 0
        for (i, c) in crops.enumerated() {
            for (j, v) in c.enumerated() {
                let d = abs(Int(v) - Int(want[i * 96 * 96 + j]))
                maxDiff = max(maxDiff, d)
                total += d
            }
        }
        let mean = Double(total) / Double(n * 96 * 96)
        #expect(maxDiff <= 1, "largest pixel difference \(maxDiff)")
        #expect(mean < 0.01, "mean pixel difference \(mean)")
    }

    @Test func encoderInputIsTheNormalisedCentre() {
        var c = [UInt8](repeating: 0, count: 96 * 96)
        c[4 * 96 + 4] = 255
        let x = MouthCrop.encoderInput([c])
        #expect(x.count == 88 * 88)
        #expect(abs(x[0] - (1 - 0.421) / 0.165) < 1e-5)
        #expect(abs(x[1] - (0 - 0.421) / 0.165) < 1e-5)
    }
}

@Suite struct RecordingTests {
    @Test func fourPointsFromRegions() throws {
        let right: [SIMD2<Float>] = [[90, 100], [110, 100]]      // image left
        let left: [SIMD2<Float>] = [[150, 98], [170, 102]]
        let nose: [SIMD2<Float>] = [[130, 100], [125, 130], [120, 140], [140, 140], [135, 130]]
        let lips: [SIMD2<Float>] = [[110, 160], [150, 160], [130, 150], [130, 170]]
        let p = try #require(FaceRegions.fourPoints(eyes: [left, right], nose: nose, lips: lips))
        #expect(p == [[100, 100], [160, 100], [130, 135], [130, 160]])
        #expect(FaceRegions.fourPoints(eyes: [left], nose: nose, lips: lips) == nil)
        #expect(FaceRegions.plausible(p, lips: lips))
        // Eyes far too far apart for the mouth: not a face.
        let far = try #require(FaceRegions.fourPoints(eyes: [left.map { $0 + SIMD2(150, 0) }, right], nose: nose, lips: lips))
        #expect(!FaceRegions.plausible(far, lips: lips))
        // The same face turned a quarter (a tilted head, or a picture on its
        // side) has the same proportions.
        func turn(_ q: SIMD2<Float>) -> SIMD2<Float> { SIMD2(-q.y, q.x) }
        let turned = p.map(turn)
        let a = try #require(FaceRegions.proportions(p, lips: lips))
        let b = try #require(FaceRegions.proportions(turned, lips: lips.map(turn)))
        #expect(abs(a.mouthWidths - b.mouthWidths) < 1e-4 && abs(a.drop - b.drop) < 1e-4)
        #expect(FaceRegions.plausible(turned, lips: lips.map(turn)))
    }

    @Test func aFinderWithNoNose() throws {
        // A face turned and moved: with the mean face's proportions, the
        // points come out as they would with a nose; the eyes in any order.
        let turn = try #require(Similarity.fit(from: [SIMD2(0, 0), SIMD2(1, 0)], to: [SIMD2(40, 70), SIMD2(41.2, 70.3)]))
        let face = MouthCrop.reference.map(turn.apply)
        for eyes in [[face[0], face[1]], [face[1], face[0]]] {
            let p = try #require(FaceRegions.fourPoints(eyes: eyes, mouth: face[3]))
            #expect(zip(p, face).allSatisfy { abs($0.x - $1.x) < 0.01 && abs($0.y - $1.y) < 0.01 })
        }
        #expect(FaceRegions.fourPoints(eyes: [face[0]], mouth: face[3]) == nil)
        #expect(FaceRegions.fourPoints(eyes: [face[0], face[0]], mouth: face[0]) == nil)
    }

    @Test func turnsFramesUpright() throws {
        // A 3x2 image: 1 2 3 / 4 5 6. Clockwise: 4 1 / 5 2 / 6 3.
        let img = GrayImage(width: 3, height: 2, pixels: [1, 2, 3, 4, 5, 6])
        let cw = img.rotated(quarterTurns: 1)
        #expect(cw.width == 2 && cw.height == 3 && cw.pixels == [4, 1, 5, 2, 6, 3])
        #expect(img.rotated(quarterTurns: 2).pixels == [6, 5, 4, 3, 2, 1])
        #expect(img.rotated(quarterTurns: 3).pixels == [3, 6, 2, 5, 1, 4])
        #expect(img.rotated(quarterTurns: 4).pixels == img.pixels)
        // An upright face needs no turn; one lying with its mouth to the
        // right of its eyes needs one clockwise turn, and so on.
        let up: FacePoints = [[100, 100], [160, 100], [130, 135], [130, 160]]
        #expect(FaceRegions.uprightTurns(up) == 0)
        func ccw(_ q: SIMD2<Float>) -> SIMD2<Float> { SIMD2(q.y, -q.x) }
        let lying = up.map(ccw)           // turned a quarter anticlockwise
        #expect(FaceRegions.uprightTurns(lying) == 1)
        #expect(FaceRegions.uprightTurns(lying.map(ccw)) == 2)
        #expect(FaceRegions.uprightTurns(lying.map(ccw).map(ccw)) == 3)
    }

    @Test func backgroundRefusalIsRecognised() {
        // As iOS reported it on the phone (a training step after the app left).
        let msg = "Command buffer execution failed: [METAL] Insufficient Permission (to submit GPU work from background) (00000006:kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted)."
        #expect(Compute.isBackgroundRefusal(msg))
        #expect(!Compute.isBackgroundRefusal("[METAL] Command buffer execution failed: Caused GPU Timeout Error"))
        Compute.inBackground = true
        let v = Compute.run { (MLXArray([1, 2, 3] as [Float]) * 2).sum().item(Float.self) }
        Compute.inBackground = false
        #expect(v == 12)
        // Throwing away kept errors leaves MLX working.
        Compute.clearStaleErrors(gpu: false)
        let w = Device.withDefaultDevice(.cpu) { (MLXArray([1, 2, 3] as [Float]) * 3).sum().item(Float.self) }
        #expect(w == 18)
        // In the keyboard mode nothing goes to the GPU, also in front.
        #expect(!Compute.onlyCPU)
        Compute.onlyCPU = true
        let device = Compute.run { Device.defaultDevice().deviceType }
        Compute.onlyCPU = false
        #expect(device == .cpu)
    }

    @Test func mouthScaleFindsAWrongCrop() throws {
        // The mean face itself: the mouth comes out its own width.
        let ref = MouthCrop.reference
        let m = ref[3]
        let lips: [SIMD2<Float>] = [m - SIMD2(22.5, 0), m + SIMD2(22.5, 0), m - SIMD2(0, 8), m + SIMD2(0, 8)]
        let one = try #require(MouthCrop.mouthScale(ref, lips: lips))
        #expect(abs(one - 45 / MouthCrop.referenceMouthWidth) < 1e-3)
        // Eyes and nose three times too far from the mouth: the crop would
        // hold the whole face, and the mouth comes out far too small.
        let spread = ref.map { m + 3 * ($0 - m) }
        let small = try #require(MouthCrop.mouthScale(spread, lips: lips))
        #expect(!MouthCrop.mouthScaleRange.contains(small))
        // The drawn square is the 88x88 the encoder sees, around the mouth.
        let c = try #require(MouthCrop.cropCorners(ref))
        #expect(abs(c[1].x - c[0].x - 88) < 1e-3 && abs(c[3].y - c[0].y - 88) < 1e-3)
    }

    @Test func steadinessLeavesOutSuddenJumps() {
        var s = FaceSteadiness()
        func face(_ eyes: Float) -> FacePoints { [SIMD2(100, 100), SIMD2(100 + eyes, 100), SIMD2(130, 135), SIMD2(130, 160)] }
        var t = 0.0
        for _ in 0..<10 { let ok = s.accept(face(60), at: t); #expect(ok); t += 0.1 }
        let wrong = s.accept(face(150), at: t)      // a wrong frame
        #expect(!wrong)
        t += 0.1
        let back = s.accept(face(64), at: t)        // back to the face
        #expect(back)
        // A real move closer, held: accepted after resetAfter.
        var kept = false
        for _ in 0..<20 { t += 0.1; kept = s.accept(face(100), at: t) }
        #expect(kept)
    }

    @Test func resamplesToTwentyFive() {
        // 30 frames per second for one second -> 26 ticks at 25 per second.
        let times = (0..<31).map { Double($0) / 30 }
        let idx = Resample.indices(times: times)
        #expect(idx.count == 26)
        #expect(idx.first == 0 && idx.last == 30)
        #expect(idx[1] == 1 && idx[5] == 6)
        #expect(Resample.indices(times: []) == [])
    }

    @Test func sentenceBankMatchesPython() throws {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().appendingPathComponent("../../../../sentences/he.txt")
        let bank = SentenceBank(text: try String(contentsOf: url, encoding: .utf8))
        #expect(bank.all.count == 1983)
        #expect(bank.test.count == 307)
        #expect(Array(bank.test.prefix(3)) == ["מתי אנחנו יוצאים", "כואב לי הראש", "אני מתגעגע אליך"])
        #expect(bank.train.count + bank.test.count == bank.all.count)
    }

    @Test func aPastedTextBecomesSentences() {
        // Short lines stay as they were typed.
        #expect(SentenceBank.sentences(in: "שלום. מה נשמע?\n\n  אני בא  \n") == ["שלום. מה נשמע?", "אני בא"])
        // A long one is cut where its sentences end; what is too short to be
        // worth a recording goes with the next, when both are not too long.
        let article = "בבוקר קמתי מוקדם ושתיתי כוס קפה עם אמא. \"מה שלומך?\" שאלה אותי סבתא כשבאתי. כן. "
            + "הלכתי לים, ואחר כך חזרתי הביתה, אכלתי ארוחת צהריים טובה, ונחתי קצת במיטה שלי עד הערב."
        #expect(SentenceBank.sentences(in: article) == [
            "בבוקר קמתי מוקדם ושתיתי כוס קפה עם אמא.",
            "\"מה שלומך?\" שאלה אותי סבתא כשבאתי.",
            "כן.",
            "הלכתי לים, ואחר כך חזרתי הביתה, אכלתי ארוחת צהריים טובה,",
            "ונחתי קצת במיטה שלי עד הערב.",
        ])
        // No marks at all: pieces of about the same length, no word lost.
        let words = (0..<25).map { "מילה\($0)" }
        let pieces = SentenceBank.sentences(in: words.joined(separator: " "))
        #expect(pieces.map { $0.split(separator: " ").count } == [8, 8, 9])
        #expect(pieces.joined(separator: " ") == words.joined(separator: " "))
        #expect(SentenceBank.sentences(in: " \n ").isEmpty)
    }

    @Test func recordingRoundTrip() throws {
        let values = (0..<(10 * 768)).map { Float($0 % 97) / 8 }
        let r = Recording(text: "בוקר טוב", date: Date(timeIntervalSince1970: 1_800_000_000),
                          features: Features(frames: 10, values: values))
        let back = try Recording.from(data: try r.toData())
        #expect(back.id == r.id && back.text == r.text && back.date == r.date)
        #expect(back.features.frames == 10 && back.features.width == 768)
        #expect(zip(back.features.values, values).allSatisfy { abs($0 - $1) < 1e-2 })
    }
}

@Suite struct CoverageTests {
    @Test func pairsIncludeWordEdgesAndFinalsAsLetters() {
        #expect(Coverage.pairs("אם") == [" א", "אמ", "מ "])
        #expect(Coverage.pairs("שָׁלוֹם, דן") == [" ש", "של", "לו", "ומ", "מ ", " ד", "דנ", "נ "])
        #expect(Coverage.pairs("") == [])
    }

    @Test func picksTheSentenceWithNewPairs() {
        let cov = Coverage(texts: ["אבא בא", "אבא בא הביתה"])
        // Every pair of the first is recorded already; the second is all new.
        #expect(cov.value("אבא בא") < cov.value("גדי רץ"))
        var rng = SeededRandom(seed: 1)
        #expect(cov.pick(["אבא בא", "גדי רץ"], recorded: [:], best: 1, using: &rng) == "גדי רץ")
    }

    @Test func recordsEverySentenceOnceFirst() {
        let cov = Coverage(texts: ["אבא בא"])
        var rng = SeededRandom(seed: 1)
        // The new-pairs sentence was recorded already; the other was not.
        let pick = cov.pick(["אבא בא", "גדי רץ"], recorded: ["גדי רץ": 1], best: 1, using: &rng)
        #expect(pick == "אבא בא")
        #expect(cov.pick([], recorded: [:], using: &rng) == nil)
    }
}

@Suite struct LengthPriorTests {
    @Test func learnsThePaceAndSetsAsideWrongLengths() {
        // About one letter every 3 frames.
        let prior = LengthPrior([(10, 30), (20, 62), (15, 44), (30, 88), (12, 37)])!
        #expect(prior.penalty(letters: 20, frames: 60) < 0.5)
        // A 9-letter sentence for a 90-frame clip is far too short.
        #expect(prior.penalty(letters: 9, frames: 90) > 10)
        #expect(LengthPrior([(10, 30)]) == nil)
    }

    @Test func savedWithTheModel() throws {
        let vocab = PersonalModel.buildVocab(["אבג"])
        let m = PersonalModel(vocab: vocab, head: Head(outputs: vocab.count + 1, inputSize: 8, hiddenSize: 4),
                              lengthPrior: LengthPrior(mean: -1.1, spread: 0.2))
        let back = try PersonalModel.from(data: m.toData())
        #expect(back.lengthPrior == LengthPrior(mean: -1.1, spread: 0.2))
    }
}

@Suite struct FreeReadingTests {
    /// Log-probabilities for a sequence of frames, each given as the
    /// probability of a few outputs (the rest share what is left).
    static func frames(_ rows: [[Int: Float]], outputs: Int) -> [Float] {
        rows.flatMap { row -> [Float] in
            let rest = max(1 - row.values.reduce(0, +), 1e-4) / Float(outputs - row.count)
            return (0..<outputs).map { log(row[$0] ?? rest) }
        }
    }

    /// A frame of one output, then a blank.
    static func say(_ c: Int, _ p: Float = 0.9) -> [[Int: Float]] { [[c: p], [0: 0.9]] }

    static let vocab = PersonalModel.buildVocab(["שלום מה מי שלומך בוקר טוב"])
    static func id(_ s: String) -> Int { vocab.firstIndex(of: s)! + 1 }

    @Test func onlyRealWords() {
        let v = Self.vocab
        let words = WordModel(corpus: [("שלום", 100), ("טוב", 50)], sentences: [], vocab: v)
        // The last letter looks a little more like ב than ם: letter by letter
        // that reads "שלוב", which is no word.
        var rows = Self.say(Self.id("ש")) + Self.say(Self.id("ל")) + Self.say(Self.id("ו"))
        rows.append([Self.id("ב"): 0.5, Self.id("ם"): 0.4])
        rows.append([0: 0.9])
        let lp = Self.frames(rows, outputs: v.count + 1)
        #expect(FreeReading.read(lp, outputs: v.count + 1, words: words) == ["שלום"])
    }

    @Test func ownSentencesDecideBetweenLookalikes() {
        let v = Self.vocab
        // In the corpus "מי" is more common, but the person says "מה שלומך".
        let words = WordModel(corpus: [("מי", 1000), ("מה", 500), ("שלומך", 10)],
                              sentences: ["מה שלומך"], vocab: v)
        var rows = Self.say(Self.id("מ"))
        rows.append([Self.id("ה"): 0.45, Self.id("י"): 0.45])
        rows.append([0: 0.9])
        rows += Self.say(1)
        for c in "שלומך" { rows += Self.say(Self.id(String(c))) }
        let lp = Self.frames(rows, outputs: v.count + 1)
        #expect(FreeReading.read(lp, outputs: v.count + 1, words: words).first == "מה שלומך")
    }

    @Test func wordsWithUnknownLettersAreLeftOut() {
        let words = WordModel(corpus: [("שלום", 1), ("זהב", 1)], sentences: ["בוקר טוב"], vocab: Self.vocab)
        #expect(Set(words.words) == ["שלום", "בוקר", "טוב"])
        #expect(WordModel.corpus(text: "# comment\nשלום 12\nbad\n").map(\.1) == [12])
    }

    @Test func tunesOnHeldBackRecordings() {
        let v = Self.vocab
        let words = WordModel(corpus: [("בוקר", 10), ("טוב", 10)], sentences: [], vocab: v)
        var rows = [[Int: Float]]()
        for c in "בוקר" { rows += Self.say(Self.id(String(c))) }
        rows += Self.say(1)
        for c in "טוב" { rows += Self.say(Self.id(String(c))) }
        let lp = Self.frames(rows, outputs: v.count + 1)
        let w = FreeReading.tune([(lp, v.count + 1, "בוקר טוב")], words: words)
        #expect(w != nil && FreeReadingWeights.grid.contains(w!))
    }

    @Test func weightsSavedWithTheModel() throws {
        let m = PersonalModel(vocab: Self.vocab, head: Head(outputs: Self.vocab.count + 1, inputSize: 8, hiddenSize: 4))
        m.freeWeights = FreeReadingWeights(weight: 0.4, bonus: 2)
        let back = try PersonalModel.from(data: m.toData())
        #expect(back.freeWeights == FreeReadingWeights(weight: 0.4, bonus: 2))
    }
}

@Suite struct SpeechCutsTests {
    /// Loudness windows for a script of (seconds, loud?) stretches over a room at `noise`.
    func levels(_ script: [(Double, Bool)], noise: Float = 0.001, voice: Float = 0.1) -> [Float] {
        script.flatMap { seconds, loud in
            Array(repeating: loud ? voice : noise, count: Int((seconds / SpeechCuts.window).rounded()))
        }
    }

    @Test func cutsAtPauses() {
        var cuts = SpeechCuts()
        cuts.hear(levels([(1, false), (2, true), (1, false), (3, true), (1, false)]), from: 100)
        let pieces = cuts.take()
        #expect(pieces.count == 2)
        #expect(abs(pieces[0].start - 100.7) < 0.03 && abs(pieces[0].end - 103.3) < 0.03)
        #expect(abs(pieces[1].start - 103.7) < 0.03 && abs(pieces[1].end - 107.3) < 0.03)
        #expect(cuts.finish() == nil)
    }

    @Test func neverLongerThanTheLimitAndCutsAtAPauseInside() {
        var cuts = SpeechCuts()
        // 3 s of speech, a 0.3 s breath, again and again: no pause long enough to end a piece.
        let script = Array(repeating: [(3.0, true), (0.3, false)], count: 10).flatMap { $0 }
        cuts.hear(levels([(0.5, false)] + script), from: 0)
        var pieces = cuts.take()
        if let last = cuts.finish() { pieces.append(last) }
        #expect(pieces.count >= 2)
        for p in pieces { #expect(p.seconds <= cuts.maxSeconds + 1e-9) }
        // Cut in a breath, not in a word.
        let breaths = (0..<10).map { 0.5 + Double($0) * 3.3 + 3.0 }
        #expect(breaths.contains { abs($0 + 0.15 - pieces[0].end) < 0.05 })
        // Back to back, nothing lost.
        for (a, b) in zip(pieces, pieces.dropFirst()) { #expect(b.start >= a.end && b.start - a.end < 0.35) }
    }

    @Test func endlessSpeechIsCutAtTheLimit() {
        var cuts = SpeechCuts()
        cuts.hear(levels([(25, true)], voice: 0.3), from: 0)
        let pieces = cuts.take()
        #expect(pieces.count == 1)
        #expect(pieces[0].start == 0)
        #expect(abs(pieces[0].seconds - cuts.maxSeconds) < 0.03)
        let rest = cuts.finish()
        #expect(rest != nil && abs(rest!.start - pieces[0].end) < 1e-9)
    }

    @Test func aClickIsNotSpeech() {
        var cuts = SpeechCuts()
        cuts.hear(levels([(1, false), (0.1, true), (2, false)]), from: 0)
        #expect(cuts.take().isEmpty)
        #expect(cuts.finish() == nil)
    }

    @Test func aNoisyRoomIsNotSpeech() {
        var cuts = SpeechCuts()
        // A fan at 0.02 throughout; speech at 0.2.
        cuts.hear(levels([(3, false), (2, true), (2, false)], noise: 0.02, voice: 0.2), from: 0)
        let pieces = cuts.take()
        #expect(pieces.count == 1)
        #expect(abs(pieces[0].start - 2.7) < 0.03 && abs(pieces[0].end - 5.3) < 0.03)
    }

    @Test func stoppingMidSentenceKeepsIt() {
        var cuts = SpeechCuts()
        cuts.hear(levels([(0.5, false), (1.5, true), (0.2, false)]), from: 0)
        #expect(cuts.take().isEmpty)
        let last = cuts.finish()
        #expect(last != nil && abs(last!.start - 0.2) < 0.03 && abs(last!.end - 2.2) < 0.03)
    }
}

@Suite struct ScriptAlignTests {
    let script = Script(text: """
        שלום לכולם, היום אני רוצה לספר לכם על הטיול שלנו.
        יצאנו מוקדם בבוקר עם אימא ואבא!
        בדרך עצרנו לאכול ארוחת בוקר טעימה. אחר כך המשכנו לים.
        בים שחינו הרבה, ואחר כך המשכנו לים המלח.
        """)

    func words(_ s: String) -> [String] { TextNorm.normalize(s).split(separator: " ").map(String.init) }
    func text(_ m: ScriptAlign.Match?) -> String? { m.map { script.words[$0.start..<$0.end].joined(separator: " ") } }

    @Test func linesAndProblems() {
        #expect(script.lines.count == 5)
        #expect(script.lines[1].text == "יצאנו מוקדם בבוקר עם אימא ואבא!")
        #expect(script.line(of: script.lines[2].words.lowerBound) == 2)
        #expect(Script(text: "יש לי 3 כלבים and a cat").problems == ["3", "and", "a", "cat"])
        #expect(script.problems.isEmpty)
    }

    @Test func findsTheExactStretch() {
        let m = ScriptAlign.locate(words("יצאנו מוקדם בבוקר עם אימא ואבא"), in: script.words, from: 0)
        #expect(text(m) == "יצאנו מוקדם בבוקר עם אימא ואבא")
        #expect(m?.cost == 0)
    }

    @Test func theScriptsWordsWinOverTheTranscriptions() {
        // Spelt otherwise, a word missed and one too many: still the script's stretch.
        let m = ScriptAlign.locate(words("יצאנו מוקדם עם אמא ואבא שלי"), in: script.words, from: 9)
        #expect(text(m) == "יצאנו מוקדם בבוקר עם אימא ואבא")
    }

    @Test func aRepeatedPhraseIsTheOneNearWhereTheReaderIs() {
        let after = script.lines[4].words.lowerBound
        let m = ScriptAlign.locate(words("ואחר כך המשכנו לים"), in: script.words, from: after + 3)
        #expect(m != nil && m!.start > after)
        let early = ScriptAlign.locate(words("אחר כך המשכנו לים"), in: script.words, from: script.lines[2].words.lowerBound)
        #expect(early != nil && early!.start < after)
    }

    @Test func somethingElseIsNotFound() {
        #expect(ScriptAlign.locate(words("מחר יהיה גשם חזק בצפון הארץ"), in: script.words, from: 0) == nil)
    }
}

@Suite struct PronouncerTests {
    static let lexicon = """
    # a comment
    ספר sefer
    שלום ʃalom
    בית bajit
    מה ma
    מי mi
    שמח sameaχ
    """
    static let p = Pronouncer(text: lexicon)

    @Test func wordsOfTheDictionary() {
        #expect(Self.p.sounds(of: "שָׁלוֹם, מה?") == "ʃalom ma")
    }

    @Test func aPrefixAndAWordOfTheDictionary() {
        #expect(Self.p.word("ובבית") == "vebebajit")
        #expect(Self.p.word("השמח") == "hasameaχ")
    }

    @Test func otherWordsAreGuessed() {
        #expect(Self.p.word("גדול") == "gadol")
        #expect(Self.p.word("אני") == "ani")
        #expect(Self.p.word("ילדה") == "jalada")
        #expect(Self.p.word("ok") == "ok")
        #expect(Self.p.word("12") == "")
        for w in ["גדול", "אני", "ילדה", "כוכב", "פיצה"] {
            #expect(Self.p.word(w).allSatisfy { Pronouncer.sounds.contains(String($0)) })
        }
    }

    @Test func theDictionaryHasEveryBankWord() throws {
        let dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../../sentences")
        let p = Pronouncer(text: try String(contentsOf: dir.appendingPathComponent("he_sounds.txt"), encoding: .utf8))
        let sounds = Set(Pronouncer.sounds.joined().unicodeScalars)
        #expect(p.lexicon.count > 40000)
        #expect(p.lexicon.values.allSatisfy { $0.unicodeScalars.allSatisfy(sounds.contains) })
        let bank = SentenceBank(text: try String(contentsOf: dir.appendingPathComponent("he.txt"), encoding: .utf8))
        let missing = Set(bank.all.flatMap { TextNorm.normalize($0).split(separator: " ").map(String.init) })
            .filter { p.lexicon[$0] == nil }
        #expect(missing.count < 20, "not in he_sounds.txt: \(missing.sorted().prefix(20))")
        #expect(p.sounds(of: "בוקר טוב") == "boker tov")
    }

    @Test func romanizedForShowing() {
        #expect(Pronouncer.romanized("ʃalom χaver") == "shalom chaver")
    }

    @Test func aModelOfSoundsLearnsTheSounds() throws {
        let v = Pronouncer.vocab
        let m = PersonalModel(vocab: v, head: Head(outputs: v.count + 1, inputSize: 8, hiddenSize: 4), pronouncer: Self.p)
        #expect(m.spelled("שלום מה") == "ʃalom ma")
        #expect(m.encode("מה").map { v[$0 - 1] } == ["m", "a"])
        let back = try PersonalModel.from(data: m.toData(), pronouncer: Self.p)
        #expect(back.pronouncer != nil && back.vocab == v)
        #expect(throws: ModelError.self) { try PersonalModel.from(data: m.toData()) }
        // A model of letters stays one.
        let letters = PersonalModel(vocab: FreeReadingTests.vocab,
                                    head: Head(outputs: FreeReadingTests.vocab.count + 1, inputSize: 8, hiddenSize: 4))
        #expect(try PersonalModel.from(data: letters.toData(), pronouncer: Self.p).pronouncer == nil)
    }

    @Test func freeReadingTellsWordsThatSoundAlikeApart() {
        // ספר and סיפר sound alike here; the sentence before decides.
        let p = Pronouncer(text: "ספר sefer\nסיפר sefer\nהוא hu\nקראתי karati")
        let v = Pronouncer.vocab
        let words = WordModel(corpus: [("ספר", 100), ("סיפר", 10), ("הוא", 50), ("קראתי", 50)],
                              sentences: ["הוא סיפר", "קראתי ספר"], vocab: v, pronouncer: p)
        func id(_ s: Character) -> Int { v.firstIndex(of: String(s))! + 1 }
        func rows(_ said: String) -> [Float] {
            var r = [[Int: Float]]()
            for c in said { r += FreeReadingTests.say(c == " " ? 1 : id(c)) }
            return FreeReadingTests.frames(r, outputs: v.count + 1)
        }
        #expect(FreeReading.read(rows("hu sefer"), outputs: v.count + 1, words: words).first == "הוא סיפר")
        #expect(FreeReading.read(rows("karati sefer"), outputs: v.count + 1, words: words).first == "קראתי ספר")
    }
}

@Suite struct EnglishWordsTests {
    static let p = Pronouncer(text: "hello həlɵ\nworld wɝld\nread rɛd\nred rɛd\ni ɐ\nbook bʊk", language: .english)

    @Test func wordsAndGuesses() {
        #expect(Self.p.vocab == Pronouncer.englishVocab)
        #expect(Self.p.sounds(of: "Hello, world!") == "həlɵ wɝld")
        #expect(Self.p.word("ship") == "ʃɪp")
        #expect(Self.p.word("cake") == "kæk")
        #expect(Self.p.word("city") == "sɪti")
        #expect(Self.p.word("12") == "")
        for w in ["through", "knight", "queen", "xylophone", "rhythm"] {
            #expect(Self.p.word(w).allSatisfy { Pronouncer.englishSounds.contains(String($0)) })
        }
        #expect(Self.p.shown("hɵm") == "hoʊm")
    }

    @Test func letters() {
        #expect(Script(text: "I need 2 apples").problems(.english) == ["2"])
        #expect(Script(text: "שלום world").problems(.english) == ["שלום"])
        #expect(Script(text: "שלום world").problems(.hebrew) == ["world"])
    }

    @Test func modelsKeepTheirLanguage() throws {
        let v = Pronouncer.englishVocab
        let m = PersonalModel(vocab: v, head: Head(outputs: v.count + 1, inputSize: 8, hiddenSize: 4), pronouncer: Self.p)
        #expect(m.spelled("hello world") == "həlɵ wɝld")
        let back = try PersonalModel.from(data: m.toData(), pronouncer: Self.p)
        #expect(back.pronouncer?.language == .english)
        // Not with the Hebrew dictionary, nor a Hebrew model with the English one.
        #expect(throws: ModelError.self) { try PersonalModel.from(data: m.toData(), pronouncer: PronouncerTests.p) }
        let hv = Pronouncer.vocab
        let he = PersonalModel(vocab: hv, head: Head(outputs: hv.count + 1, inputSize: 8, hiddenSize: 4),
                               pronouncer: PronouncerTests.p)
        #expect(throws: ModelError.self) { try PersonalModel.from(data: he.toData(), pronouncer: Self.p) }
    }

    @Test func freeReadingInEnglish() {
        let v = Pronouncer.englishVocab
        let words = WordModel(corpus: [("red", 100), ("read", 50), ("i", 200), ("book", 30)],
                              sentences: ["i read", "red book"], vocab: v, pronouncer: Self.p)
        func id(_ s: Character) -> Int { v.firstIndex(of: String(s))! + 1 }
        func rows(_ said: String) -> [Float] {
            var r = [[Int: Float]]()
            for c in said { r += FreeReadingTests.say(c == " " ? 1 : id(c)) }
            return FreeReadingTests.frames(r, outputs: v.count + 1)
        }
        #expect(FreeReading.read(rows("ɐ rɛd"), outputs: v.count + 1, words: words).first == "i read")
        #expect(FreeReading.read(rows("rɛd bʊk"), outputs: v.count + 1, words: words).first == "red book")
    }

    @Test func theRealDictionary() throws {
        let dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../../sentences")
        let p = Pronouncer(text: try String(contentsOf: dir.appendingPathComponent("en_sounds.txt"), encoding: .utf8),
                           language: .english)
        let sounds = Set(Pronouncer.englishSounds.joined().unicodeScalars)
        #expect(p.lexicon.count > 30000)
        #expect(p.lexicon.values.allSatisfy { $0.unicodeScalars.allSatisfy(sounds.contains) })
        let bank = SentenceBank(text: try String(contentsOf: dir.appendingPathComponent("en.txt"), encoding: .utf8))
        #expect(bank.all.count > 400)
        let missing = Set(bank.all.flatMap { TextNorm.normalize($0).split(separator: " ").map(String.init) })
            .filter { p.lexicon[$0] == nil }
        #expect(missing.isEmpty, "not in en_sounds.txt: \(missing.sorted().prefix(20))")
        #expect(p.sounds(of: "Good morning") == "gʊd mɔrnɪŋ")
    }
}

@Suite struct StockReaderTests {
    // Pieces as in the authors' units file: "piece number", from 1.
    let reader = StockReader(units: "<unk> 1\n\u{2581}GOOD 2\n\u{2581}MORN 3\nING 4\n\u{2581}TO 5\n")

    /// A decoder that writes `say` and then stops (or never does).
    func decoder(_ say: [Int], stops: Bool = true) -> ([Int]) -> [Float] {
        { ys in
            var logp = [Float](repeating: -10, count: reader.tokens.count)
            let i = ys.count - 1
            logp[i < say.count ? say[i] : (stops ? reader.eos : say.last!)] = 0
            return logp
        }
    }

    @Test func tokensAndText() {
        #expect(reader.tokens.count == 7)
        #expect(reader.eos == 6)
        #expect(reader.text([2, 3, 4]) == "good morning")
        #expect(reader.text([1, 0, 2, 6]) == "good")
    }

    @Test func collapse() {
        #expect(StockReader.collapse([0, 2, 2, 0, 3, 3, 4, 0, 0, 4]) == [2, 3, 4, 4])
    }

    @Test func readsWithTheDecoder() {
        #expect(reader.read(ctc: [0, 2, 0], step: decoder([2, 3, 4])) == "good morning")
    }

    @Test func fallsBackToCTC() {
        // Stuck on one token, or never stopping: the CTC head's reading.
        #expect(reader.read(ctc: [5, 5, 0, 2], step: decoder([2, 2, 2, 2])) == "to good")
        #expect(reader.read(ctc: [2], step: decoder([2, 3, 4, 5], stops: false)) == "good")
        // Nothing from the decoder at all.
        #expect(reader.read(ctc: [0, 3, 4], step: decoder([])) == "morning")
    }
}
