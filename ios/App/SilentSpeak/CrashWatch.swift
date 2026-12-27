import Foundation
import MetricKit
import os
import UIKit

/// Why the app stopped suddenly the last time, for the person to copy and
/// send. Two sources:
/// - A small note of what the app was doing, written whenever that changes
///   and every second, with its memory, when the screen last answered and
///   whether the keyboard was up: if the app stopped while in front, the
///   note says what it did last and how long before. (iOS ends an app that
///   uses too much memory without any crash report, and one whose screen is
///   stuck when it is to close.)
/// - iOS's own reports (MetricKit), delivered at the next launch: crashes and
///   hangs, with where in the app's code they happened; and once a day how
///   often iOS ended the app while it was open, and why.
/// No recordings, text or personal data go in either.
final class CrashWatch: NSObject, MXMetricManagerSubscriber, @unchecked Sendable {
    static let shared = CrashWatch()

    struct Step: Codable {
        let what: String
        let at: Date
    }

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
        // Optional, as notes written by build 141 and before do not have them.
        /// When `doing` began.
        var since: Date?
        /// What it did before that, oldest first.
        var before: [Step]?
        /// When the main thread, which draws the screen and takes the touches,
        /// last ran: if it is stuck, this stays behind `at`.
        var screenAt: Date?
        /// The keyboard was on screen.
        var keyboard: Bool?
    }

    private let lock = NSLock()
    private var note = Note()
    private var timer: DispatchSourceTimer?
    private var observers: [NSObjectProtocol] = []
    /// For the file of iOS's reports, which MetricKit fills on its own queue.
    private let reportsLock = NSLock()

    private static let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "?"
    /// The app's own binary, as iOS's reports name it.
    private static let binary = Bundle.main.object(forInfoDictionaryKey: "CFBundleExecutable") as? String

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
            parts.append(Self.summary(last))
        }
        let reports = takeReports()
        if let reports { parts.append(reports) }
        note = Note()
        note.since = Date()
        note.screenAt = Date()
        write()
        MXMetricManager.shared.add(self)
        let center = NotificationCenter.default
        if observers.isEmpty {
            observers = [
                center.addObserver(forName: UIResponder.keyboardWillShowNotification, object: nil, queue: nil) { [weak self] _ in
                    self?.keyboard(true)
                },
                center.addObserver(forName: UIResponder.keyboardWillHideNotification, object: nil, queue: nil) { [weak self] _ in
                    self?.keyboard(false)
                },
            ]
        }
        let t = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
        // Every second: a transcription can take the app from 1.5 GB to more
        // than iOS allows within a few seconds. Each time the main thread is
        // asked to say that it runs: when it is stuck, it does not.
        t.schedule(deadline: .now() + 1, repeating: 1)
        t.setEventHandler { [weak self] in
            guard let self else { return }
            self.sample()
            DispatchQueue.main.async { [weak self] in self?.answered() }
        }
        t.resume()
        timer = t
        guard !parts.isEmpty else { return nil }
        // iOS sends its own report of a crash or a hang during the launch after
        // it, so it is shown at the one after that.
        if reports == nil { parts.append("אם iOS שמר דוח משלו, הוא יופיע בפעם הבאה שהאפליקציה תיפתח.") }
        return parts.joined(separator: "\n\n") + "\nמכשיר: \(Self.device), \(ProcessInfo.processInfo.operatingSystemVersionString)"
    }

    /// What the note says, for the person to send.
    static func summary(_ last: Note) -> String {
        var lines: [String] = []
        if let since = last.since {
            lines.append((last.inFront ? "נסגרה כשהייתה פתוחה." : "הייתה ברקע.") + " מה עשתה, וכמה זמן לפני שנסגרה:")
            let steps = [Step(what: last.doing, at: since)] + (last.before ?? []).reversed()
            lines += steps.prefix(5).map { "\($0.what) · \(ago(last.at.timeIntervalSince($0.at)))" }
        } else {
            lines.append((last.inFront ? "נסגרה כשהייתה פתוחה: " : "ברקע, אחרון: ") + last.doing)
        }
        if last.inFront, let s = last.screenAt, last.at.timeIntervalSince(s) >= 3 {
            lines.append("המסך היה תקוע \(ago(last.at.timeIntervalSince(s))) עד שנסגרה.")
        }
        if last.keyboard == true { lines.append("המקלדת הייתה פתוחה.") }
        lines.append("זיכרון: \(last.memoryMB) MB (שיא \(last.peakMB) MB, נותר \(last.availableMB) MB), בילד \(last.build)")
        if last.inFront, last.availableMB < 300 { lines.append("כנראה נגמר הזיכרון: iOS סוגר אפליקציה שמשתמשת ביותר מדי.") }
        if let e = last.mlxError { lines.append("שגיאת MLX: \(e)") }
        return lines.joined(separator: "\n")
    }

    /// A time span in a few words.
    static func ago(_ seconds: TimeInterval) -> String {
        let s = max(0, Int(seconds.rounded()))
        if s < 2 { return "פחות מ־2 שניות" }
        if s < 120 { return "\(s) שניות" }
        if s < 7200 { return "\(s / 60) דקות" }
        return "\(s / 3600) שעות"
    }

    /// The app is in front (true) or not.
    func front(_ yes: Bool) {
        lock.withLock {
            note.inFront = yes
            note.screenAt = Date()                            // called on the main thread
        }
        sample()
    }

    /// What the app is doing now (in a few words).
    func doing(_ what: String) {
        let now = Date()
        lock.withLock {
            let before = (note.before ?? []) + [Step(what: note.doing, at: note.since ?? now)]
            note.before = Array(before.suffix(5))
            note.doing = what
            note.since = now
        }
        sample()
    }

    /// MLX reported an error that no piece of work caught (Diagnostics.setUp).
    /// Called on whatever thread MLX was on; must not use MLX.
    func mlxError(_ message: String) {
        lock.withLock { note.mlxError = String(message.prefix(300)) }
        sample()
    }

    /// The main thread ran.
    private func answered() {
        lock.withLock { note.screenAt = Date() }
    }

    /// The keyboard came up or went away (noted once each way).
    private func keyboard(_ up: Bool) {
        let changed = lock.withLock { () -> Bool in
            guard note.keyboard != up else { return false }
            note.keyboard = up
            return true
        }
        if changed { doing(up ? "המקלדת נפתחה" : "המקלדת נסגרה") }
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

    // MARK: iOS's reports

    func didReceive(_ payloads: [MXDiagnosticPayload]) {
        // A hang of a second or two is iOS being slow; longer ones are the app's.
        let hangs = payloads.flatMap { $0.hangDiagnostics ?? [] }
            .filter { $0.hangDuration.converted(to: .seconds).value >= 2 }
            .sorted { $0.hangDuration > $1.hangDuration }
        keep(payloads.flatMap { $0.crashDiagnostics ?? [] }.map(Self.describe) + hangs.prefix(2).map(Self.describeHang))
    }

    func didReceive(_ payloads: [MXMetricPayload]) {
        keep(payloads.compactMap(Self.exits))
    }

    /// Kept for the next launch, the newest few.
    private func keep(_ found: [String]) {
        guard !found.isEmpty, let url = Self.crashesURL else { return }
        reportsLock.withLock {
            var all = (try? Data(contentsOf: url)).flatMap { try? JSONDecoder().decode([String].self, from: $0) } ?? []
            all = Array((all + found).suffix(4))
            try? JSONEncoder().encode(all).write(to: url, options: .atomic)
        }
    }

    /// iOS's reports since the last launch, once: the file goes when read.
    private func takeReports() -> String? {
        reportsLock.withLock {
            guard let url = Self.crashesURL, let data = try? Data(contentsOf: url),
                  let all = try? JSONDecoder().decode([String].self, from: data) else { return nil }
            try? FileManager.default.removeItem(at: url)
            return all.isEmpty ? nil : all.joined(separator: "\n\n")
        }
    }

    static func describe(_ c: MXCrashDiagnostic) -> String {
        var lines = ["קריסה (דוח של iOS), בילד \(c.metaData.applicationBuildVersion)"]
        var kind: [String] = []
        if let t = c.exceptionType {
            let name = exceptionNames[t.intValue].map { " (\($0))" } ?? ""
            kind.append("exception \(t)\(name)")
        }
        if let code = c.exceptionCode { kind.append("code \(code)") }
        if let s = c.signal {
            let name = signalNames[s.intValue].map { " (\($0))" } ?? ""
            kind.append("signal \(s)\(name)")
        }
        if !kind.isEmpty { lines.append(kind.joined(separator: ", ")) }
        if let r = c.terminationReason {
            if r.uppercased().contains("8BADF00D") {
                lines.append("iOS סגר אותה בכוח כי המסך היה תקוע: היא לא ענתה בזמן (0x8BADF00D).")
            }
            // Long enough for the CPU time of a stuck app (busy, or waiting).
            lines.append(String(r.prefix(900)))
        }
        if let reason = c.exceptionReason { lines.append(String(reason.composedMessage.prefix(300))) }
        lines += frames(c.callStackTree.jsonRepresentation())
        return lines.joined(separator: "\n")
    }

    static func describeHang(_ h: MXHangDiagnostic) -> String {
        let seconds = String(format: "%.1f", h.hangDuration.converted(to: .seconds).value)
        return (["המסך נתקע \(seconds) שניות (דוח של iOS), בילד \(h.metaData.applicationBuildVersion)"]
            + frames(h.callStackTree.jsonRepresentation())).joined(separator: "\n")
    }

    /// How often iOS ended the app while it was open, in the day the payload
    /// covers, if it did for any reason but the normal one.
    static func exits(_ p: MXMetricPayload) -> String? {
        guard let f = p.applicationExitMetrics?.foregroundExitData else { return nil }
        let counts = [
            ("נגמר הזיכרון", f.cumulativeMemoryResourceLimitExitCount),
            ("המסך היה תקוע", f.cumulativeAppWatchdogExitCount),
            ("קריסה, גישה לזיכרון", f.cumulativeBadAccessExitCount),
            ("קריסה, פקודה אסורה", f.cumulativeIllegalInstructionExitCount),
            ("קריסה אחרת", f.cumulativeAbnormalExitCount),
        ].filter { $0.1 > 0 }
        guard !counts.isEmpty else { return nil }
        let day = DateFormatter()
        day.dateFormat = "d.M"
        let build = p.metaData?.applicationBuildVersion ?? p.latestApplicationVersion
        return "iOS סגר אותה כשהייתה פתוחה (דוח יומי של iOS, \(day.string(from: p.timeStampBegin)), בילד \(build)): "
            + counts.map { "\($0.0) \($0.1)" }.joined(separator: " · ")
    }

    private static let exceptionNames = [1: "EXC_BAD_ACCESS", 2: "EXC_BAD_INSTRUCTION", 3: "EXC_ARITHMETIC",
                                         6: "EXC_BREAKPOINT", 10: "EXC_CRASH", 11: "EXC_RESOURCE", 12: "EXC_GUARD"]
    private static let signalNames = [4: "SIGILL", 5: "SIGTRAP", 6: "SIGABRT", 9: "SIGKILL", 10: "SIGBUS", 11: "SIGSEGV"]

    struct Frame: Equatable {
        let binary: String
        let offset: UInt64
        var text: String { "\(binary) +0x\(String(offset, radix: 16))" }
    }

    /// The crashed (or stuck) thread's frames, innermost first: the binary and
    /// the offset in it, enough to find the place with the build's symbols.
    /// Beyond `most`, only the app's own frames. Then each other thread: its
    /// innermost frame, and the first in the app's own code.
    static func frames(_ json: Data, most: Int = 40) -> [String] {
        guard let tree = try? JSONSerialization.jsonObject(with: json) as? [String: Any],
              let stacks = tree["callStacks"] as? [[String: Any]], !stacks.isEmpty
        else { return [] }
        let attributed = stacks.firstIndex { ($0["threadAttributed"] as? Bool) == true } ?? 0
        let chain = frames(of: stacks[attributed])
        var out = chain.prefix(most).map(\.text)
        if chain.count > most {
            let mine = chain.dropFirst(most).filter { $0.binary == Self.binary }
            out.append("… \(chain.count - most) more" + (mine.isEmpty ? "" : ", of the app:"))
            out += mine.prefix(10).map(\.text)
        }
        let others = stacks.indices.filter { $0 != attributed }.compactMap { i -> String? in
            let c = frames(of: stacks[i])
            guard let top = c.first else { return nil }
            let mine = c.first { $0.binary == Self.binary }
            return "thread \(i): \(top.text)" + (mine.map { $0 == top ? "" : " ← … ← \($0.text)" } ?? "")
        }
        if !others.isEmpty { out += ["other threads:"] + others.prefix(16) }
        return out
    }

    /// One thread's frames, innermost first (a hang's samples: the first path).
    static func frames(of stack: [String: Any]) -> [Frame] {
        guard var frame = (stack["callStackRootFrames"] as? [[String: Any]])?.first else { return [] }
        var out: [Frame] = []
        while out.count < 512 {
            out.append(Frame(binary: frame["binaryName"] as? String ?? "?",
                             offset: (frame["offsetIntoBinaryTextSegment"] as? NSNumber)?.uint64Value ?? 0))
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
