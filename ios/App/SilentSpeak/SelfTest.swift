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
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let result = try SelfTest.train(recordings: recordings, seconds: seconds,
                    progress: { epoch, epochs, score in
                        Task { @MainActor in
                            self?.progress = Double(epoch) / Double(epochs)
                            self?.status = "סבב \(epoch) מתוך \(epochs) · שגיאות אותיות \(Int((score * 100).rounded()))%"
                        }
                    },
                    shouldContinue: { !flag.isSet })
                await MainActor.run {
                    self?.results.insert(result, at: 0)
                    self?.status = ""
                    self?.running = false
                }
            } catch {
                await MainActor.run {
                    self?.failed = true
                    self?.status = "הבדיקה נכשלה."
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
        let (arrays, meta) = try loadArraysAndMetadata(url: url)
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

        let (model, info) = Trainer.fit(train: train, dev: dev, vocab: vocab, maxSeconds: seconds,
                                        progress: progress, shouldContinue: shouldContinue)
        let r = model.evaluate(test, candidates: candidates)
        let examples = test.prefix(3).map { ($0.text, model.read($0.features)) }
        return Result(recordings: recordings, seconds: info.seconds, steps: info.steps,
                      epochs: "\(info.epochs)", cer: r?.cer ?? 1, wer: r?.wer ?? 1,
                      sentence: r?.sentenceAccuracy ?? 0, examples: examples,
                      device: "\(Device.defaultDevice())")
    }
}
