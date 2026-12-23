import Foundation
import MetricKit
import os

/// Why the app stopped suddenly the last time, for the person to copy and
/// send. Two sources:
/// - A small note of what the app was doing, written whenever that changes
///   and every second while it is in front, with its memory: if the
///   app stopped while in front, the note is the last thing it did. (iOS
///   ends an app that uses too much memory without any crash report.)
/// - iOS's own crash reports (MetricKit), delivered at the next launch: the
///   kind of crash and where in the app's code it happened.
/// No recordings, text or personal data go in either.
final class CrashWatch: NSObject, MXMetricManagerSubscriber, @unchecked Sendable {
    static let shared = CrashWatch()

    struct Note: Codable {
        var inFront = false
        var doing = "פתיחה"
        var memoryMB = 0
        var peakMB = 0
        var availableMB = 0
        var at = Date()
        var build = CrashWatch.build
        /// The last MLX error that no piece of work caught, if any.
        var mlxError: String?
    }

    private let lock = NSLock()
    private var note = Note()
    private var timer: DispatchSourceTimer?

    private static let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "?"

    private static func file(_ name: String) -> URL? {
        try? FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                     appropriateFor: nil, create: true)
            .appendingPathComponent(name)
    }

    private static let noteURL = file("session.json")
    private static let crashesURL = file("crashes.json")

    /// Starts watching. Returns what is known about the last time, if the app
    /// stopped while in front or iOS reported a crash.
    func start() -> String? {
        var parts: [String] = []
        if let url = Self.noteURL, let data = try? Data(contentsOf: url),
           let last = try? JSONDecoder().decode(Note.self, from: data), last.inFront || last.mlxError != nil {
            var line = (last.inFront ? "נסגרה כשהייתה פתוחה: " : "ברקע, אחרון: ") + "\(last.doing)\n"
                + "זיכרון: \(last.memoryMB) MB (שיא \(last.peakMB) MB, נותר \(last.availableMB) MB), בילד \(last.build)"
            if last.inFront, last.availableMB < 300 { line += "\nכנראה נגמר הזיכרון: iOS סוגר אפליקציה שמשתמשת ביותר מדי." }
            if let e = last.mlxError { line += "\nשגיאת MLX: \(e)" }
            parts.append(line)
        }
        if let url = Self.crashesURL, let data = try? Data(contentsOf: url),
           let crashes = try? JSONDecoder().decode([String].self, from: data), !crashes.isEmpty {
            parts.append(crashes.joined(separator: "\n\n"))
            try? FileManager.default.removeItem(at: url)
        }
        note = Note()
        write()
        MXMetricManager.shared.add(self)
        let t = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
        // Every second: a transcription can take the app from 1.5 GB to more
        // than iOS allows within a few seconds.
        t.schedule(deadline: .now() + 1, repeating: 1)
        t.setEventHandler { [weak self] in self?.sample() }
        t.resume()
        timer = t
        guard !parts.isEmpty else { return nil }
        return parts.joined(separator: "\n\n") + "\nמכשיר: \(Self.device), \(ProcessInfo.processInfo.operatingSystemVersionString)"
    }

    /// The app is in front (true) or not.
    func front(_ yes: Bool) {
        lock.withLock { note.inFront = yes }
        sample()
    }

    /// What the app is doing now (in a few words).
    func doing(_ what: String) {
        lock.withLock { note.doing = what }
        sample()
    }

    /// MLX reported an error that no piece of work caught (Diagnostics.setUp).
    /// Called on whatever thread MLX was on; must not use MLX.
    func mlxError(_ message: String) {
        lock.withLock { note.mlxError = String(message.prefix(300)) }
        sample()
    }

    private func sample() {
        let used = Self.footprintMB()
        lock.withLock {
            note.memoryMB = used
            note.peakMB = max(note.peakMB, used)
            note.availableMB = Int(os_proc_available_memory() >> 20)
            note.at = Date()
        }
        write()
    }

    private func write() {
        let data = lock.withLock { try? JSONEncoder().encode(note) }
        if let data, let url = Self.noteURL { try? data.write(to: url, options: .atomic) }
    }

    // MARK: iOS's crash reports

    func didReceive(_ payloads: [MXDiagnosticPayload]) {
        let found = payloads.flatMap { $0.crashDiagnostics ?? [] }.map(Self.describe)
        guard !found.isEmpty, let url = Self.crashesURL else { return }
        var all = (try? Data(contentsOf: url)).flatMap { try? JSONDecoder().decode([String].self, from: $0) } ?? []
        all = Array((all + found).suffix(3))
        try? JSONEncoder().encode(all).write(to: url, options: .atomic)
    }

    static func describe(_ c: MXCrashDiagnostic) -> String {
        var lines = ["קריסה (דוח של iOS), בילד \(c.metaData.applicationBuildVersion)"]
        var kind: [String] = []
        if let t = c.exceptionType { kind.append("exception \(t)") }
        if let code = c.exceptionCode { kind.append("code \(code)") }
        if let s = c.signal { kind.append("signal \(s)") }
        if !kind.isEmpty { lines.append(kind.joined(separator: ", ")) }
        if let r = c.terminationReason { lines.append(String(r.prefix(300))) }
        if let reason = c.exceptionReason { lines.append(String(reason.composedMessage.prefix(300))) }
        lines += frames(c.callStackTree.jsonRepresentation())
        return lines.joined(separator: "\n")
    }

    /// The crashed thread's frames, innermost first: the binary and the
    /// offset in it (enough to find the place with the build's symbols).
    static func frames(_ json: Data) -> [String] {
        guard let tree = try? JSONSerialization.jsonObject(with: json) as? [String: Any],
              let stacks = tree["callStacks"] as? [[String: Any]],
              let stack = stacks.first(where: { ($0["threadAttributed"] as? Bool) == true }) ?? stacks.first,
              var frame = (stack["callStackRootFrames"] as? [[String: Any]])?.first
        else { return [] }
        var out: [String] = []
        while out.count < 16 {
            let binary = frame["binaryName"] as? String ?? "?"
            let offset = (frame["offsetIntoBinaryTextSegment"] as? NSNumber)?.uint64Value ?? 0
            out.append("\(binary) +0x\(String(offset, radix: 16))")
            guard let next = (frame["subFrames"] as? [[String: Any]])?.first else { break }
            frame = next
        }
        return out
    }

    // MARK: -

    /// The memory iOS counts against the app (what it ends apps for).
    static func footprintMB() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Int(info.phys_footprint >> 20) : 0
    }

    private static var device: String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { raw in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }
}
