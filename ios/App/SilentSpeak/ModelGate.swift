import Foundation

/// Lets one large model run at a time: the reading model (Encoder) and the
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

    /// Runs a model's work off the main thread, while no other model runs.
    static func alone<T: Sendable>(_ priority: TaskPriority = .userInitiated,
                                   _ work: @escaping @Sendable () throws -> T) async throws -> T {
        try await shared.run { try await Task.detached(priority: priority) { try work() }.value }
    }
}
