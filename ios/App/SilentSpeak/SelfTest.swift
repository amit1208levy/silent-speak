import Foundation
import LipKit
import MLX

/// Trains a personal model on bundled recordings (GRID corpus, speaker 1)
/// and measures it: the question this build answers is whether training on
/// the phone itself is fast and accurate enough.
@MainActor
final class SelfTest: ObservableObject {
    struct Result: Identifiable {
        let id = UUID()
        let recordings: Int
        let seconds: Double
        let steps: Int
        let epochs: String
        let cer: Double
        let wer: Double
        let sentence: Double
        let examples: [(String, String)]
        let device: String
    }

    @Published var running = false
    @Published var status = ""
    @Published var progress = 0.0
    @Published var results: [Result] = []
    @Published var failed = false

    /// Set from the screen, read by the training thread.
    final class StopFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false
        var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
        func set(_ v: Bool) { lock.lock(); value = v; lock.unlock() }
    }

    private let stopFlag = StopFlag()

    func stop() { stopFlag.set(true) }

    func run(recordings: Int, seconds: Double) {
        guard !running else { return }
        running = true
        failed = false
        stopFlag.set(false)
        let flag = stopFlag
        progress = 0
        status = "טוען הקלטות…"
        Diagnostics.begin("בדיקה עצמית (\(recordings) הקלטות)")
        Task.detached(priority: .userInitiated) { [weak self] in
            // An MLX error stops the training and is shown, instead of ending the app.
            let mlxError = Diagnostics.Message()
            do {
                let result = try Diagnostics.guarded(mlxError, stop: { flag.set(true) }) {
                    try SelfTest.train(recordings: recordings, seconds: seconds,
                        progress: { epoch, epochs, score in
                            Diagnostics.stage("סבב \(epoch) מתוך \(epochs)")
                            Task { @MainActor in
                                self?.progress = Double(epoch) / Double(epochs)
                                self?.status = "סבב \(epoch) מתוך \(epochs) · שגיאות אותיות \(Int((score * 100).rounded()))%"
                            }
                        },
                        shouldContinue: { !flag.isSet })
                }
                if let message = mlxError.value { throw Diagnostics.Failure(message: message) }
                Diagnostics.end()
                await MainActor.run {
                    self?.results.insert(result, at: 0)
                    self?.status = ""
                    self?.running = false
                }
            } catch {
                Diagnostics.failed("\(error)")
                Diagnostics.end()
                await MainActor.run {
                    self?.failed = true
                    self?.status = "הבדיקה נכשלה: \(String("\(error)".prefix(200)))"
                    self?.running = false
                }
            }
        }
    }

    nonisolated static func train(recordings: Int, seconds: Double,
                                  progress: @escaping (Int, Int, Double) -> Void,
                                  shouldContinue: @escaping () -> Bool) throws -> Result {
        guard let url = Bundle.main.url(forResource: "selftest", withExtension: "safetensors") else {
            throw ModelError.badFile
        }
        Diagnostics.stage("טוען קובץ הקלטות")
        let (arrays, meta) = try loadArraysAndMetadata(url: url)
        Diagnostics.stage("ממיר הקלטות")
        func list(_ key: String) throws -> [String] {
            try JSONDecoder().decode([String].self, from: Data((meta[key] ?? "[]").utf8))
        }
        let texts = try JSONDecoder().decode([String: String].self, from: Data((meta["texts"] ?? "{}").utf8))
        func sample(_ name: String) -> Sample? {
            guard let a = arrays[name], let text = texts[name] else { return nil }
            let f = a.asType(.float32)
            return Sample(features: Features(frames: f.dim(0), width: f.dim(1), values: f.asArray(Float.self)), text: text)
        }
        let test = try list("test").compactMap(sample)
        let names = Array(try list("train").prefix(recordings))
        let devNames = recordings >= 100 ? names.filter(Split.isDev) : []
        let train = names.filter { !devNames.contains($0) }.compactMap(sample)
        let dev = devNames.compactMap(sample)
        let candidates = try list("candidates")
        let vocab = PersonalModel.buildVocab(texts.values)

        Diagnostics.stage("מתחיל אימון: \(train.count) לאימון, \(dev.count) לבחירה, \(test.count) למבחן")
        let (model, info) = Trainer.fit(train: train, dev: dev, vocab: vocab, maxSeconds: seconds,
                                        progress: progress,
                                        onStep: { k in if k <= 3 || k % 20 == 0 { Diagnostics.stage("אימון, צעד \(k)") } },
                                        shouldContinue: shouldContinue)
        Diagnostics.stage("בודק על \(test.count) הקלטות")
        let r = model.evaluate(test, candidates: candidates)
        let examples = test.prefix(3).map { ($0.text, model.read($0.features)) }
        return Result(recordings: recordings, seconds: info.seconds, steps: info.steps,
                      epochs: "\(info.epochs)", cer: r?.cer ?? 1, wer: r?.wer ?? 1,
                      sentence: r?.sentenceAccuracy ?? 0, examples: examples,
                      device: "\(Device.defaultDevice())")
    }
}
