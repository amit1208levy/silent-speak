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

    /// Runs on the GPU, not WhisperKit's default Neural Engine. Before its
    /// first use after an install, iOS prepares a model for the unit that runs
    /// it: for the Neural Engine this large model took many minutes, for the
    /// GPU it takes seconds, and the GPU is fast enough for a few seconds of
    /// speech.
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

    /// What was said, as text. `samples`: 16 kHz mono. One at a time, in the
    /// order asked (the pieces of a long talk come in quick succession).
    func transcribe(_ samples: [Float]) async throws -> String {
        let previous = tail
        let job = Task { () async throws -> String in
            await previous?.value
            let kit = try await self.load()
            CrashWatch.shared.doing("מתמלל קטע של \(samples.count / 16_000) שניות")
            // Hebrew, always: this model's language detection is weakened.
            let options = DecodingOptions(task: .transcribe, language: "he", temperature: 0,
                                          usePrefillPrompt: true, detectLanguage: false,
                                          skipSpecialTokens: true, withoutTimestamps: true)
            let results = try await kit.transcribe(audioArray: samples, decodeOptions: options)
            return results.map(\.text).joined(separator: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        tail = Task { _ = try? await job.value }
        return try await job.value
    }
}
