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

    /// Loads the model (once). The first time after an install, iOS prepares
    /// it for this phone's chip, which can take a few minutes.
    @discardableResult
    func load() async throws -> WhisperKit {
        guard let folder = Self.folder else { throw Failure.missing }
        if task == nil {
            state = .loading
            task = Task.detached(priority: .userInitiated) {
                let config = WhisperKitConfig(modelFolder: folder.path, tokenizerFolder: folder,
                                              verbose: false, logLevel: .error,
                                              prewarm: true, load: true, download: false)
                return try await WhisperKit(config)
            }
        }
        do {
            let kit = try await task!.value
            state = .ready
            return kit
        } catch {
            task = nil
            state = .failed
            throw error
        }
    }

    /// What was said, as text. `samples`: 16 kHz mono.
    func transcribe(_ samples: [Float]) async throws -> String {
        let kit = try await load()
        // Hebrew, always: this model's language detection is weakened.
        let options = DecodingOptions(task: .transcribe, language: "he", temperature: 0,
                                      usePrefillPrompt: true, detectLanguage: false,
                                      skipSpecialTokens: true, withoutTimestamps: true)
        let results = try await kit.transcribe(audioArray: samples, decodeOptions: options)
        return results.map(\.text).joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
