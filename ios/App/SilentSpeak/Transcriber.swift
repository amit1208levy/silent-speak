import Foundation
import LipKit
import WhisperKit

/// Hebrew speech to text on the phone, to label recordings made aloud:
/// ivrit.ai's Hebrew Whisper (large-v3-turbo), converted for WhisperKit when
/// the app is built and bundled in the "Whisper" folder. The sound never
/// leaves the phone and is not kept; nothing is downloaded.
@MainActor
final class Transcriber: ObservableObject {
    enum State: Equatable { case idle, loading, ready, failed }

    @Published private(set) var state = State.idle
    private var task: Task<WhisperKit, Error>?

    static var folder: URL? { Bundle.main.url(forResource: "Whisper", withExtension: nil) }
    static var isBundled: Bool { folder != nil }

    enum Failure: Error { case missing }

    /// Runs on the Neural Engine (WhisperKit's default). Not the CPU: there
    /// Core ML unpacks the 8-bit weights, and the app reached 3.3 GB and was
    /// closed by iOS (build 91). Not the GPU: transcriptions there ended the
    /// app inside Metal's graph framework (builds 86, 97 and 99), the last
    /// time with only 0.5 GB in use. Before its first use after each install,
    /// iOS prepares the model for the Neural Engine, which can take minutes:
    /// prepareOnce() does it at launch, in the background, for whoever uses it.
    static let compute = ModelComputeOptions(melCompute: .cpuOnly,
                                             audioEncoderCompute: .cpuAndNeuralEngine,
                                             textDecoderCompute: .cpuAndNeuralEngine)

    /// Set when someone other than prepareOnce() asked for the model: it is
    /// then kept after preparing.
    private var wanted = false
    /// Whether it was ever used here, and the last build that iOS prepared it for.
    private static let usedKey = "whisper.used", preparedKey = "whisper.preparedBuild"
    private static let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "?"

    /// Once per build, at launch: loads the model, which makes iOS prepare it
    /// for the Neural Engine (kept by iOS until the app is updated), then lets
    /// go of it again unless it is wanted meanwhile. Only on a phone where it
    /// was ever used: for minutes it takes a gigabyte, and the phone's strength,
    /// from the models that read lips.
    func prepareOnce() async {
        guard Self.isBundled, UserDefaults.standard.bool(forKey: Self.usedKey),
              UserDefaults.standard.string(forKey: Self.preparedKey) != Self.build else { return }
        let before = task != nil
        guard (try? await load(keep: false)) != nil else { return }
        if !before, !wanted { unload() }
    }

    /// Loads the model (once).
    @discardableResult
    func load(keep: Bool = true) async throws -> WhisperKit {
        guard let folder = Self.folder else { throw Failure.missing }
        if keep {
            wanted = true
            UserDefaults.standard.set(true, forKey: Self.usedKey)
        }
        if task == nil {
            state = .loading
            CrashWatch.shared.doing("טוען את מודל התמלול")
            task = Task.detached(priority: .userInitiated) {
                let config = WhisperKitConfig(modelFolder: folder.path, tokenizerFolder: folder,
                                              computeOptions: Transcriber.compute,
                                              verbose: false, logLevel: .error,
                                              prewarm: true, load: true, download: false)
                return try await WhisperKit(config)
            }
        }
        do {
            let kit = try await task!.value
            if state != .ready { CrashWatch.shared.doing("מודל התמלול נטען") }
            state = .ready
            UserDefaults.standard.set(Self.build, forKey: Self.preparedKey)
            return kit
        } catch {
            task = nil
            state = .failed
            throw error
        }
    }

    /// The last transcription asked for: each waits for the one before.
    private var tail: Task<Void, Never>?
    /// Transcriptions asked for and not finished.
    private var pending = 0

    /// Lets go of the model (about a gigabyte) when no
    /// transcription is waiting: before training, which needs that memory,
    /// and after an aloud session, before its pieces are encoded (the phone
    /// cannot hold this model and the lip encoder at once). The next
    /// transcription loads it again.
    /// Returns the work that lets go of the models themselves (await it
    /// before loading another large model): WhisperKit's own unloadModels,
    /// not only dropping it, as after an aloud session build 105 was closed
    /// by iOS at 2.9 GB while the lip encoder loaded.
    @discardableResult
    func unload() -> Task<Void, Never>? {
        guard pending == 0, state != .loading, let loaded = task else { return nil }
        task = nil
        state = .idle
        wanted = false
        CrashWatch.shared.doing("משחרר את מודל התמלול")
        return Task.detached(priority: .userInitiated) {
            if let kit = try? await loaded.value { await kit.unloadModels() }
            CrashWatch.shared.doing("מודל התמלול שוחרר")
        }
    }

    /// What was said, as text. `samples`: 16 kHz mono. One at a time, in the
    /// order asked (the pieces of a long talk come in quick succession).
    func transcribe(_ samples: [Float], language: Language = .hebrew) async throws -> String {
        let previous = tail
        pending += 1
        defer { pending -= 1 }
        let job = Task { () async throws -> String in
            await previous?.value
            let kit = try await self.load()
            CrashWatch.shared.doing("מתמלל קטע של \(samples.count / 16_000) שניות")
            // The language is given, never detected: this model's language
            // detection is weakened. It is a Hebrew model; English is read
            // less well, but well enough to find the place in a script, and
            // the person corrects the texts.
            let options = DecodingOptions(task: .transcribe, language: language.rawValue, temperature: 0,
                                          usePrefillPrompt: true, detectLanguage: false,
                                          skipSpecialTokens: true, withoutTimestamps: true)
            let results = try await ModelGate.shared.run {
                try await kit.transcribe(audioArray: samples, decodeOptions: options)
            }
            CrashWatch.shared.doing("התמלול הסתיים")
            return results.map(\.text).joined(separator: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        tail = Task { _ = try? await job.value }
        return try await job.value
    }
}
