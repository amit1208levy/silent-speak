import Foundation

/// Lets one Core ML model run at a time: the reading model (Encoder) and the
/// transcription model (Whisper, on the GPU) used to run together while
/// talking aloud, each piece being encoded while another was transcribed.
/// A transcription once ended the whole app inside Metal's graph framework
/// (TestFlight crash report, build 86), and two models on the GPU at once is
/// the likeliest cause; one after the other costs little, as both are quick
/// next to the speaking.
actor ModelGate {
    static let shared = ModelGate()

    private var busy = false
    private var waiting: [CheckedContinuation<Void, Never>] = []

    func run<T>(_ body: () async throws -> T) async rethrows -> T {
        while busy {
            await withCheckedContinuation { waiting.append($0) }
        }
        busy = true
        defer {
            busy = false
            if !waiting.isEmpty { waiting.removeFirst().resume() }
        }
        return try await body()
    }
}
