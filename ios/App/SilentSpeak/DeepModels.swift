import CryptoKit
import Foundation
import LipKit
import MLX
import os

/// Models trained on a computer from this person's recordings
/// (silentspeak/deep.py), opened here from a file. They read far better than
/// the ones trained on the phone, and need more memory: only the one that
/// reads is loaded, and only while the test mode uses it. Each file is kept
/// in the vault, encrypted, like the recordings. What every such model needs
/// besides, which is not personal, comes with the app: the "Deep" folder,
/// made by CI (silentspeak/phone.py).
@MainActor
final class DeepModels: ObservableObject {
    struct Model: Codable, Identifiable, Equatable {
        let id: String
        let name: String
        /// The recordings it learned from, and when.
        let clips: Int
        let minutes: Double
        let trained: String
        /// How it reads the person's test recordings on this phone.
        var score: Score?
    }

    struct Score: Codable, Equatable {
        let clips: Int
        /// How often it picked the right one of the known sentences.
        let picked: Double
        /// The share of words that free reading gets wrong.
        let words: Double
    }

    enum State { case idle, loading, ready, failed }
    enum Failure: Error { case notBundled, badFile, notRead }

    /// The newest first.
    @Published private(set) var all: [Model] = []
    /// The one that reads in the test mode; nil: the model trained on the phone.
    @Published var chosen: String? {
        didSet {
            guard chosen != oldValue else { return }
            UserDefaults.standard.set(chosen, forKey: Self.choiceKey)
            unload()
        }
    }
    /// Of the model in memory.
    @Published private(set) var state = State.idle
    /// The model being tried on the test recordings, and the share done.
    @Published private(set) var scoring: (id: String, done: Double)?

    var current: Model? { all.first { $0.id == chosen } }

    private let vault: Vault
    private let pronouncer: Pronouncer
    /// Called when iOS refused GPU work because the app had just left the screen.
    private let refused: @MainActor () -> Void
    private var loaded: (id: String, reader: Task<DeepReader, Error>)?

    private static let choiceKey = "deep.chosen", index = "deep.json"
    nonisolated private static func file(_ id: String) -> String { "deep-\(id).lips" }

    /// The parts that come with the app, nil in a build without them.
    nonisolated private static var parts: (encoder: URL, words: URL)? {
        guard let encoder = Bundle.main.url(forResource: "deep_encoder", withExtension: "safetensors", subdirectory: "Deep"),
              let words = Bundle.main.url(forResource: "he_trigrams", withExtension: "bin", subdirectory: "Deep")
        else { return nil }
        return (encoder, words)
    }

    static var isBundled: Bool { parts != nil }

    init(vault: Vault, pronouncer: Pronouncer, refused: @escaping @MainActor () -> Void) {
        self.vault = vault
        self.pronouncer = pronouncer
        self.refused = refused
        if let d = try? vault.read(Self.index), let models = try? JSONDecoder().decode([Model].self, from: d) { all = models }
        let choice = UserDefaults.standard.string(forKey: Self.choiceKey)
        chosen = all.contains { $0.id == choice } ? choice : nil
    }

    private func save() { try? vault.write(try JSONEncoder().encode(all), as: Self.index) }

    // MARK: reading

    /// A model in memory; loads it, in place of another, on first use.
    @discardableResult
    func load(_ id: String) async throws -> DeepReader {
        if loaded?.id != id {
            unload()
            state = .loading
            CrashWatch.shared.doing("טוען מודל מהמחשב")
            let vault = vault, pronouncer = pronouncer
            loaded = (id, Task.detached(priority: .userInitiated) { () async throws -> DeepReader in
                try await Self.waitForRoom()
                guard let file = try vault.read(Self.file(id)) else { throw Failure.badFile }
                return try await Self.open(file, pronouncer)
            })
        }
        let mine = loaded!.reader
        do {
            let reader = try await mine.value
            if loaded?.reader == mine, state != .ready {
                state = .ready
                CrashWatch.shared.doing("המודל מהמחשב נטען")
            }
            return reader
        } catch {
            note(error)
            if loaded?.reader == mine {
                loaded = nil
                state = .failed
            }
            throw error
        }
    }

    /// Lets go of the model in memory (it loads again when next needed).
    func unload() {
        if state == .failed { state = .idle }
        guard let old = loaded else { return }
        loaded = nil
        state = .idle
        old.reader.cancel()                                   // if it was still waiting for room
        // Not here: it waits for whatever MLX is doing now.
        Task.detached(priority: .utility) { Memory.clearCache() }
        CrashWatch.shared.doing("המודל מהמחשב שוחרר")
    }

    /// What loading a model and reading with it takes at most, in bytes.
    nonisolated private static let needs = 1 << 30

    /// Waits while another large model fills the memory that iOS gives the
    /// app: after an update it prepares the transcriber, for some minutes.
    nonisolated private static func waitForRoom() async throws {
        for _ in 0..<600 {
            let left = os_proc_available_memory()             // 0: not known
            if left == 0 || left > needs { break }
            try await Task.sleep(nanoseconds: 500_000_000)
        }
        try Task.checkCancellation()
    }

    /// Reads a clip's mouth crops with one of the models.
    func read(_ crops: [[UInt8]], with id: String, known: [String]) async throws -> DeepReader.Reading {
        guard crops.count <= Encoder.maxFrames else { throw Encoder.Failure.tooLong }
        do {
            let reader = try await load(id)
            CrashWatch.shared.doing("המודל מהמחשב קורא (\(crops.count) פריימים)")
            defer { CrashWatch.shared.doing("המודל מהמחשב סיים לקרוא") }
            return try await Self.alone { try reader.read(crops, known: known) }
        } catch {
            note(error)
            throw Failure.notRead
        }
    }

    private func note(_ error: Error) {
        if Compute.isBackgroundRefusal(error.localizedDescription) { refused() }
    }

    /// Reads all the test recordings whose mouth crops are kept, to show how
    /// the model does on this phone: they are never part of what it learned
    /// from (deep.py keeps them out).
    func score(_ id: String, tests: [Coach.Entry], known: [String]) async {
        guard scoring == nil else { return }
        scoring = (id, 0)
        defer {
            scoring = nil
            unload()
        }
        let sentences = known + tests.map(\.text), vault = vault
        var clips = 0, picked = 0, wrong = 0, words = 0
        for (i, e) in tests.enumerated() {
            let crops = await Task.detached(priority: .userInitiated) {
                (try? vault.read("\(e.id).mouth")).flatMap { try? Mouths.crops($0) }
            }.value
            if let crops {
                guard let r = try? await read(crops, with: id, known: sentences) else { return }
                let (errors, count) = TextNorm.errors(ref: e.text, hyp: r.free ?? "", words: true)
                clips += 1
                picked += r.closest.first.map { TextNorm.normalize($0.text) == TextNorm.normalize(e.text) } == true ? 1 : 0
                wrong += errors
                words += count
            }
            scoring = (id, Double(i + 1) / Double(tests.count))
        }
        guard clips > 0, let i = all.firstIndex(where: { $0.id == id }) else { return }
        all[i].score = Score(clips: clips, picked: Double(picked) / Double(clips), words: Double(wrong) / Double(max(1, words)))
        save()
    }

    nonisolated private static func open(_ file: Data, _ pronouncer: Pronouncer) async throws -> DeepReader {
        guard let parts else { throw Failure.notBundled }
        return try await alone {
            try DeepReader(person: file, encoder: parts.encoder, words: parts.words, pronouncer: pronouncer)
        }
    }

    /// Runs a model's work off the main thread, while no other model runs.
    nonisolated private static func alone<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
        try await ModelGate.shared.run {
            try await Task.detached(priority: .userInitiated) { try work() }.value
        }
    }

    // MARK: files

    /// Takes in a model from a file outside the app. The file is not trusted:
    /// it is kept only if it is a model that this app reads and that computes
    /// here what it did on the computer that made it (DeepReader).
    func add(_ url: URL) async throws -> Model {
        unload()
        CrashWatch.shared.doing("בודק מודל מהמחשב")
        defer { CrashWatch.shared.doing("המודל מהמחשב נבדק") }
        let vault = vault, pronouncer = pronouncer
        let known = Set(all.map(\.id))
        let model: Model
        do {
            model = try await Task.detached(priority: .userInitiated) { () async throws -> Model in
                let file = try Self.contents(of: url), card = try DeepCard(file)
                let id = SHA256.hash(data: file).prefix(8).map { String(format: "%02x", $0) }.joined()
                if !known.contains(id) {
                    try await Self.waitForRoom()
                    _ = try await Self.open(file, pronouncer)
                    Memory.clearCache()
                    try vault.write(file, as: Self.file(id))
                }
                return Model(id: id, name: card.name.isEmpty ? "מודל מהמחשב" : card.name,
                             clips: card.clips, minutes: card.minutes, trained: card.trained)
            }.value
        } catch {
            note(error)
            throw error
        }
        if !all.contains(where: { $0.id == model.id }) {
            all.insert(model, at: 0)
            save()
        }
        chosen = model.id
        return model
    }

    func delete(_ model: Model) {
        try? vault.delete(Self.file(model.id))
        all.removeAll { $0.id == model.id }
        save()
        if chosen == model.id { chosen = nil }
    }

    /// The most a model's file may take (they are about 45 MB).
    nonisolated private static let largest = 300 << 20

    /// The bytes of a file that may belong to another app or still be in iCloud.
    nonisolated private static func contents(of url: URL) throws -> Data {
        let opened = url.startAccessingSecurityScopedResource()
        defer { if opened { url.stopAccessingSecurityScopedResource() } }
        var failure: NSError?
        var result = Result<Data, Error>.failure(Failure.badFile)
        NSFileCoordinator().coordinate(readingItemAt: url, options: .withoutChanges, error: &failure) { place in
            result = Result {
                guard let size = try place.resourceValues(forKeys: [.fileSizeKey]).fileSize, (1...largest).contains(size)
                else { throw Failure.badFile }
                return try Data(contentsOf: place)
            }
        }
        if let failure { throw failure }
        return try result.get()
    }

    /// iOS gives the app its own copy of a file opened with it, which is not
    /// encrypted: it goes once it was read. A file chosen in Files, which is
    /// outside the app's folder, stays.
    static func deleteCopy(_ url: URL) {
        let own = URL(fileURLWithPath: NSHomeDirectory()).lastPathComponent
        if url.pathComponents.contains(own) { try? FileManager.default.removeItem(at: url) }
    }
}
