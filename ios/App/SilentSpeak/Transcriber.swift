import Foundation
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

    /// Runs on the GPU. Not the Neural Engine (WhisperKit's default): before
    /// its first use after each install, iOS prepares a model for the Neural
    /// Engine, and for this large model that took many minutes. Not the CPU:
    /// there Core ML unpacks the 8-bit weights, and the app reached 3.3 GB
    /// and was closed by iOS (build 91). On the GPU it takes about 1 GB. A
    /// transcription on the GPU once ended the app inside Metal's graph
    /// framework (build 86); since then Core ML models run one at a time
    /// (ModelGate). The audio encoder is kept in 16 bits (only the text
    /// decoder in 8): its 8-bit weights were unpacked on the GPU for each
    /// transcription, and the app went from 1.5 GB to over 3.3 GB for a
    /// moment and was closed by iOS (build 99).
    static let compute = ModelComputeOptions(melCompute: .cpuOnly,
                                             audioEncoderCompute: .cpuAndGPU,
                                             textDecoderCompute: .cpuAndGPU)

    /// Loads the model (once).
    @discardableResult
    func load() async throws -> WhisperKit {
        guard let folder = Self.folder else { throw Failure.missing }
        if task == nil {
            state = .loading
            CrashWatch.shared.doing("טוען את מודל התמלול")
            task = Task.detached(priority: .userInitiated) {
                let config = WhisperKitConfig(modelFolder: folder.path, tokenizerFolder: folder,
                                              computeOptions: Transcriber.compute,
                                              verbose: false, logLevel: .error,
                                              prewarm: false, load: true, download: false)
                return try await WhisperKit(config)
            }
        }
        do {
            let kit = try await task!.value
            if state != .ready { CrashWatch.shared.doing("מודל התמלול נטען") }
            state = .ready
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
    func unload() {
        guard pending == 0, state != .loading, task != nil else { return }
        task = nil
        state = .idle
        CrashWatch.shared.doing("מודל התמלול שוחרר")
    }

    /// What was said, as text. `samples`: 16 kHz mono. One at a time, in the
    /// order asked (the pieces of a long talk come in quick succession).
    func transcribe(_ samples: [Float]) async throws -> String {
        let previous = tail
        pending += 1
        defer { pending -= 1 }
        let job = Task { () async throws -> String in
            await previous?.value
            let kit = try await self.load()
            CrashWatch.shared.doing("מתמלל קטע של \(samples.count / 16_000) שניות")
            // Hebrew, always: this model's language detection is weakened.
            let options = DecodingOptions(task: .transcribe, language: "he", temperature: 0,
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
