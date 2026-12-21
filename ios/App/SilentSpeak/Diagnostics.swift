import Foundation
import MLX
import os

/// What the last training was doing, kept in a small file written at once
/// (not UserDefaults, which may not reach the disk before a crash). If the
/// app stops in the middle, the next launch shows where and how much memory
/// was in use, and any error MLX reported, so the user can send a screenshot.
/// No recordings, text or personal data go in it.
enum Diagnostics {
    struct Run: Codable {
        var what: String
        var started: Date
        var stage: String
        var running: Bool
        var error: String?
        var memoryMB: Int
        var peakMB: Int
        var availableMB: Int
        var device: String
        var seconds: Int
    }

    /// An MLX error, passed from MLX's error handler to the code that waits
    /// for the training.
    final class Message: @unchecked Sendable {
        private let lock = NSLock()
        private var text: String?
        var value: String? { lock.lock(); defer { lock.unlock() }; return text }
        func set(_ s: String) { lock.lock(); if text == nil { text = s }; lock.unlock() }
    }

    struct Failure: Error, CustomStringConvertible {
        let message: String
        var description: String { message }
    }

    /// Runs body (synchronous, on the calling thread) with an MLX error
    /// handler that records the error and asks the training to stop, instead
    /// of MLX's default, which ends the app.
    static func guarded<R>(_ box: Message, stop: @escaping @Sendable () -> Void, _ body: () throws -> R) rethrows -> R {
        try withErrorHandler({ message in
            failed(message)
            box.set(message)
            stop()
        }, body)
    }

    private static let lock = NSLock()
    private static var url: URL? {
        try? FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                     appropriateFor: nil, create: true)
            .appendingPathComponent("last-run.json")
    }

    /// Keeps MLX's buffer cache small: by default it may grow to what the GPU
    /// allows, which on a phone can be more than iOS lets one app use.
    static func setUp() {
        // An MLX error outside a guarded piece of work (see guarded) would
        // otherwise end the app: MLX's default handler stops it. Keep the
        // message for the next launch's report instead; the work that hit
        // it gives a wrong or empty result, which is better than a crash.
        setErrorHandler({ message, _ in
            CrashWatch.shared.mlxError(message.map { String(cString: $0) } ?? "?")
        })
        Memory.cacheLimit = 64 << 20
        let available = os_proc_available_memory()
        if available > 0 { Memory.memoryLimit = Int(Double(available) * 0.6) }
    }

    static func begin(_ what: String) {
        CrashWatch.shared.doing(what)
        save(Run(what: what, started: Date(), stage: "מתחיל", running: true, error: nil,
                 memoryMB: 0, peakMB: 0, availableMB: 0, device: deviceName, seconds: 0))
    }

    static func stage(_ stage: String) {
        CrashWatch.shared.doing("אימון: \(stage)")
        update { $0.stage = stage }
    }

    static func failed(_ message: String) {
        update { $0.error = String(message.prefix(500)) }
    }

    static func end() {
        CrashWatch.shared.doing("האימון הסתיים")
        update { $0.running = false }
    }

    /// The last run, if the app ended in the middle of it.
    static func problem() -> Run? {
        guard let url, let data = try? Data(contentsOf: url),
              let run = try? JSONDecoder().decode(Run.self, from: data),
              run.running
        else { return nil }
        return run
    }

    static func clear() {
        if let url { try? FileManager.default.removeItem(at: url) }
    }

    static func describe(_ r: Run) -> String {
        var lines = [
            "\(r.what): \(r.running ? "נעצר באמצע" : "הסתיים עם שגיאה")",
            "שלב: \(r.stage), אחרי \(r.seconds) שניות",
            "זיכרון: \(r.memoryMB) MB (שיא \(r.peakMB) MB, נותר \(r.availableMB) MB)",
            "מכשיר: \(r.device), \(ProcessInfo.processInfo.operatingSystemVersionString)",
        ]
        if let e = r.error { lines.append("שגיאה: \(e)") }
        return lines.joined(separator: "\n")
    }

    // MARK: -

    private static func update(_ change: (inout Run) -> Void) {
        lock.lock()
        defer { lock.unlock() }
        guard let url, let data = try? Data(contentsOf: url),
              var run = try? JSONDecoder().decode(Run.self, from: data) else { return }
        change(&run)
        run.memoryMB = Memory.activeMemory >> 20
        run.peakMB = Memory.peakMemory >> 20
        run.availableMB = Int(os_proc_available_memory() >> 20)
        run.seconds = Int(Date().timeIntervalSince(run.started))
        write(run, to: url)
    }

    private static func save(_ run: Run) {
        lock.lock()
        defer { lock.unlock() }
        if let url { write(run, to: url) }
    }

    private static func write(_ run: Run, to url: URL) {
        try? JSONEncoder().encode(run).write(to: url, options: .atomic)
    }

    private static var deviceName: String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { raw in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }
}
