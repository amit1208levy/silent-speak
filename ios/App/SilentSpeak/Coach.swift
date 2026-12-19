import Foundation
import LipKit
import MLX
import UIKit

/// The user's recordings, their model and its scores; the same rules as the
/// Python coach (silentspeak/coach.py): about 15% of the sentences are kept
/// for testing only, the model is never trained on them, and the score that
/// counts is the one on those test recordings.
@MainActor
final class Coach: ObservableObject {
    struct Entry: Codable, Identifiable, Equatable {
        let id: String
        let text: String
        let date: Date
        let frames: Int
        var isTest: Bool { Split.isTestSentence(text) }
    }

    struct Metrics: Codable, Identifiable {
        var id: Int { version }
        let version: Int
        let date: Date
        let trainCount: Int
        let trainMinutes: Double
        var test: Evaluation?
        let dev: Evaluation?
        let info: TrainInfo
    }

    struct Reading: Equatable {
        let text: String
        let closest: [Ranked]
        /// For test recordings: whether the closest sentence was the right one.
        let right: Bool?
    }

    enum Failure: Error { case noFace, tooShort, noEncoder }

    static let minToTrain = 20
    static let trainEvery = 20

    let bank: SentenceBank
    @Published private(set) var entries: [Entry] = []
    @Published private(set) var metrics: [Metrics] = []
    @Published private(set) var model: PersonalModel?
    @Published private(set) var training = false
    @Published private(set) var progress = 0.0
    @Published private(set) var status = ""
    @Published private(set) var storageFailed = false

    private var vault: Vault?
    private var encoderTask: Task<Encoder, Error>?
    /// The reading model loads once per launch; the first launch after an
    /// install also prepares it for this phone's chip, which can take a minute.
    @Published private(set) var encoderReady = false
    @Published private(set) var encoderFailed = false
    private let stopFlag = SelfTest.StopFlag()

    init() {
        let text = Bundle.main.url(forResource: "he", withExtension: "txt")
            .flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? ""
        bank = SentenceBank(text: text)
        do {
            vault = try Vault()
            load()
        } catch {
            storageFailed = true
        }
    }

    var trainEntries: [Entry] { entries.filter { !$0.isTest } }
    var testEntries: [Entry] { entries.filter(\.isTest) }
    var newSinceTraining: Int {
        guard let last = metrics.last else { return trainEntries.count }
        return max(0, trainEntries.count - last.trainCount)
    }
    var canRecord: Bool { Encoder.isBundled && vault != nil }

    // MARK: prompts

    /// The least-recorded sentence of the right kind, at random among equals.
    func prompt(test: Bool, skip: String = "") -> String {
        let pool = (test ? bank.test : bank.train).filter { $0 != skip }
        var counts: [String: Int] = [:]
        for e in entries where e.isTest == test { counts[e.text, default: 0] += 1 }
        let low = pool.map { counts[$0] ?? 0 }.min() ?? 0
        return pool.filter { (counts[$0] ?? 0) == low }.randomElement() ?? ""
    }

    /// What reading chooses from: the bank and the user's own training
    /// sentences, never the text of a test recording that is not in the bank.
    var candidates: [String] {
        var seen = Set<String>()
        return (bank.all + trainEntries.map(\.text)).filter { seen.insert($0).inserted }
    }

    // MARK: recording

    /// Starts loading the encoder (once); recording waits for it.
    @discardableResult
    func loadEncoder() async throws -> Encoder {
        if encoderTask == nil {
            encoderTask = Task.detached(priority: .userInitiated) { try Encoder() }
        }
        do {
            let e = try await encoderTask!.value
            encoderReady = true
            encoderFailed = false
            return e
        } catch {
            encoderTask = nil
            encoderFailed = true
            throw error
        }
    }

    /// The outcome of one queued clip.
    enum Outcome {
        case saved(Entry, Reading?)
        case read(Reading?)
        case failed(String?, Error)
    }

    /// Clips waiting to be processed (the screen moves on at once).
    @Published private(set) var pending = 0
    private var tail: Task<Void, Never>?

    /// Queues a clip: it is cropped at once (which frees the camera frames),
    /// then encoded in order; with text it is saved, without it only read.
    func enqueue(_ clip: Camera.Clip, text: String?, done: @escaping @MainActor (Outcome) -> Void) {
        pending += 1
        let crops = Task.detached(priority: .userInitiated) { try Coach.crops(clip) }
        let previous = tail
        tail = Task { @MainActor in
            await previous?.value
            defer { self.pending -= 1 }
            do {
                let c = try await crops.value
                let encoder = try await self.loadEncoder()
                let f = try await Task.detached(priority: .userInitiated) { try encoder.features(c) }.value
                if let text {
                    let reading = try self.add(text: text, features: f)
                    guard let entry = self.entries.last else { throw Failure.noEncoder }
                    done(.saved(entry, reading))
                } else {
                    done(.read(self.read(f)))
                }
            } catch {
                done(.failed(text, error))
            }
        }
    }

    nonisolated static func crops(_ clip: Camera.Clip) throws -> [[UInt8]] {
        let found = clip.points.filter { $0 != nil }.count
        guard found >= max(2, clip.points.count / 20) else { throw Failure.noFace }
        guard clip.frames.count >= Encoder.minFrames else { throw Failure.tooShort }
        return try MouthCrop.crops(frames: clip.frames, points: clip.points)
    }

    /// Saves a recording and, when there is a model, says what it read.
    func add(text: String, features: Features) throws -> Reading? {
        guard let vault else { throw Failure.noEncoder }
        let r = Recording(text: text, features: features)
        try vault.write(try r.toData(), as: "\(r.id).rec")
        entries.append(Entry(id: r.id, text: r.text, date: r.date, frames: features.frames))
        try saveIndex()
        let reading = read(features, truth: r.isTest ? text : nil)
        if r.isTest, reading != nil { rescoreTests() }
        return reading
    }

    /// What the model reads in a clip, without keeping it: the letters it
    /// sees, and the closest sentences. nil while there is no model, or
    /// while it is training.
    func read(_ features: Features, truth: String? = nil) -> Reading? {
        guard !training, let model else { return nil }
        let lp = model.logProbs(features)
        let closest = model.rank(features, candidates: candidates, top: 3, logProbs: lp)
        let right = truth.map { t in closest.first.map { TextNorm.normalize($0.text) == TextNorm.normalize(t) } ?? false }
        return Reading(text: model.decode(lp), closest: closest, right: right)
    }

    func delete(_ entry: Entry) {
        try? vault?.delete("\(entry.id).rec")
        entries.removeAll { $0.id == entry.id }
        try? saveIndex()
    }

    /// Everything on this phone: recordings, models, scores and the key.
    func eraseAll() {
        guard !training else { return }
        try? vault?.eraseAll()
        entries = []
        metrics = []
        model = nil
        vault = try? Vault()
        storageFailed = vault == nil
    }

    // MARK: training

    func stopTraining() { stopFlag.set(true) }

    func train(seconds: Double) {
        guard !training, let vault, trainEntries.count >= Self.minToTrain else { return }
        training = true
        stopFlag.set(false)
        progress = 0
        status = "טוען הקלטות…"
        UIApplication.shared.isIdleTimerDisabled = true
        let train = trainEntries, test = testEntries
        let devIDs = Set(train.count >= 50 ? train.map(\.id).filter(Split.isDev) : [])
        let vocab = PersonalModel.buildVocab(bank.all + entries.map(\.text))
        let cands = candidates
        let version = (metrics.last?.version ?? 0) + 1
        let flag = stopFlag
        let minFit = Self.minToTrain / 2
        Diagnostics.begin("אימון (\(train.count) הקלטות)")
        Task.detached(priority: .userInitiated) { [weak self] in
            let mlxError = Diagnostics.Message()
            let result: (PersonalModel, Metrics)? = Diagnostics.guarded(mlxError, stop: { flag.set(true) }) {
                func load(_ es: [Entry]) -> [Sample] { es.compactMap { Coach.sample(vault, $0) } }
                Diagnostics.stage("טוען הקלטות")
                let fit = load(train.filter { !devIDs.contains($0.id) })
                let dev = load(train.filter { devIDs.contains($0.id) })
                guard fit.count >= minFit else { return nil }
                Diagnostics.stage("מתחיל אימון: \(fit.count) לאימון, \(dev.count) לבחירה")
                let (model, info) = Trainer.fit(train: fit, dev: dev, vocab: vocab, maxSeconds: seconds,
                    progress: { epoch, epochs, score in
                        Diagnostics.stage("סבב \(epoch) מתוך \(epochs)")
                        Task { @MainActor in
                            self?.progress = Double(epoch) / Double(epochs)
                            self?.status = "סבב \(epoch) מתוך \(epochs)"
                        }
                    },
                    onStep: { k in if k <= 3 || k % 20 == 0 { Diagnostics.stage("אימון, צעד \(k)") } },
                    shouldContinue: { !flag.isSet })
                if mlxError.value != nil { return nil }
                Diagnostics.stage("בודק")
                model.version = version
                let m = Metrics(version: version, date: Date(), trainCount: train.count,
                                trainMinutes: Double(train.map(\.frames).reduce(0, +)) / 25 / 60,
                                test: model.evaluate(load(test), candidates: cands),
                                dev: model.evaluate(dev, candidates: cands), info: info)
                guard let data = try? model.toData(), (try? vault.write(data, as: "model.safetensors")) != nil
                else { return nil }
                return (model, m)
            }
            Diagnostics.end()
            await MainActor.run {
                guard let self else { return }
                UIApplication.shared.isIdleTimerDisabled = false
                self.training = false
                if let result {
                    self.model = result.0
                    self.metrics.append(result.1)
                    try? self.saveMetrics()
                    self.status = ""
                } else {
                    self.status = "האימון נכשל." + (mlxError.value.map { " \(String($0.prefix(200)))" } ?? "")
                }
            }
        }
    }

    /// Scores the current model on all test recordings again (after a new one).
    private func rescoreTests() {
        guard let model, let vault, !metrics.isEmpty else { return }
        let samples = testEntries.compactMap { Coach.sample(vault, $0) }
        metrics[metrics.count - 1].test = model.evaluate(samples, candidates: candidates)
        try? saveMetrics()
    }

    // MARK: storage

    nonisolated static func sample(_ vault: Vault, _ e: Entry) -> Sample? {
        guard let d = (try? vault.read("\(e.id).rec")) ?? nil else { return nil }
        return (try? Recording.from(data: d))?.sample
    }

    private func load() {
        guard let vault else { return }
        if let d = try? vault.read("index.json"), let e = try? JSONDecoder().decode([Entry].self, from: d) {
            entries = e
        }
        if let d = try? vault.read("metrics.json"), let m = try? JSONDecoder().decode([Metrics].self, from: d) {
            metrics = m
        }
        if let d = try? vault.read("model.safetensors") {
            model = try? PersonalModel.from(data: d)
        }
    }

    private func saveIndex() throws { try vault?.write(try JSONEncoder().encode(entries), as: "index.json") }
    private func saveMetrics() throws { try vault?.write(try JSONEncoder().encode(metrics), as: "metrics.json") }
}
