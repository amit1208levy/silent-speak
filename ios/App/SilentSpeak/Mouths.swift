import Foundation
import LipKit

/// The mouth crops of a recording (96x96 grey, one per frame), kept so that
/// they can later be taken to a computer to train more of the reading model
/// than the phone can (its top layers too). Kept in the vault, encrypted,
/// like the rest; they leave the phone only when the person exports them.
enum Mouths {
    static let side = MouthCrop.size
    private static let magic = Data("SSM1".utf8)

    /// Packed for the vault: "SSM1", frames and side (UInt32, little-endian),
    /// then the frames' bytes, zlib-compressed.
    static func pack(_ crops: [[UInt8]]) throws -> Data {
        var raw = Data(capacity: crops.count * side * side)
        for c in crops {
            guard c.count == side * side else { throw Failure.badCrop }
            raw.append(contentsOf: c)
        }
        let z = try (raw as NSData).compressed(using: .zlib) as Data
        var out = magic
        out.append(le(UInt32(crops.count)))
        out.append(le(UInt32(side)))
        out.append(z)
        return out
    }

    /// The frames' bytes (frames x side x side) and the frame count.
    static func unpack(_ data: Data) throws -> (frames: Int, bytes: Data) {
        guard data.count > 12, data.prefix(4) == magic else { throw Failure.badFile }
        let frames = Int(u32(data, at: 4)), s = Int(u32(data, at: 8))
        guard s == side, frames > 0, frames <= 100_000 else { throw Failure.badFile }
        let raw = try (data.dropFirst(12) as NSData).decompressed(using: .zlib) as Data
        guard raw.count == frames * side * side else { throw Failure.badFile }
        return (frames, raw)
    }

    /// The frames, each on its own.
    static func crops(_ data: Data) throws -> [[UInt8]] {
        let (frames, bytes) = try unpack(data)
        let n = side * side
        return (0..<frames).map { Array(bytes[bytes.startIndex + $0 * n ..< bytes.startIndex + ($0 + 1) * n]) }
    }

    /// A NumPy .npy file (uint8, shape frames x side x side): opens with
    /// numpy.load on any computer.
    static func npy(frames: Int, bytes: Data) -> Data {
        var header = "{'descr': '|u1', 'fortran_order': False, 'shape': (\(frames), \(side), \(side)), }"
        // Magic (6) + version (2) + length (2) + header, padded to 64 with "\n" last.
        let pad = 64 - (10 + header.utf8.count + 1) % 64
        header += String(repeating: " ", count: pad % 64) + "\n"
        var out = Data([0x93]) + Data("NUMPY".utf8) + Data([1, 0])
        out.append(contentsOf: [UInt8(header.utf8.count & 0xff), UInt8(header.utf8.count >> 8)])
        out.append(Data(header.utf8))
        out.append(bytes)
        return out
    }

    enum Failure: Error { case badCrop, badFile, zip }

    /// One exported recording, as listed in the export's clips.json.
    struct Listed: Codable {
        let file: String
        let text: String
        let date: Date
        let frames: Int
        let test: Bool
        let language: String
        /// A whispered recording's sound, when it was kept (Sounds): a WAV file
        /// (16 kHz mono) whose first sample is `soundOffset` seconds after the
        /// first frame, what Hush measured in it, and the microphone.
        var sound: String? = nil
        var soundOffset: Double? = nil
        var hush: Hush.Measures? = nil
        var mic: String? = nil
    }

    /// What an export made: its files (several when there is much to send),
    /// the recordings in them, how many of those have their sound, and how
    /// many could not be read.
    struct Exported: Sendable {
        let files: [URL]
        let count: Int
        let sounds: Int
        let lost: Int
    }

    /// The most that goes into one exported file, in bytes: what a file is
    /// sent with may refuse a bigger one.
    static let mostInFile = 90_000_000

    /// Writes every recording that has its mouth crops into a zip in the
    /// app's temporary folder, and what does not fit into another: clips.json
    /// (the texts) and a picture of each recording's crops (MouthSheet), or
    /// their bytes as a .npy where no picture can be made, and a whispered
    /// recording's sound as a .wav where it was kept.
    /// The files are not encrypted; they are deleted when sharing is over (and
    /// at the next launch, if the app was closed meanwhile).
    static func export(_ entries: [Coach.Entry], language: Language, from vault: Vault,
                       progress: @Sendable (Int) -> Void = { _ in }) throws -> Exported {
        clearExports()
        let fm = FileManager.default
        let stamp = ISO8601DateFormatter.string(from: Date(), timeZone: .current,
                                                formatOptions: [.withFullDate, .withTime])
            .replacingOccurrences(of: ":", with: "")
        let work = exportRoot.appendingPathComponent("work", isDirectory: true)
        defer { try? fm.removeItem(at: work) }
        var files: [URL] = [], count = 0, sounds = 0, lost = 0
        var listed: [Listed] = [], bytes = 0
        func folder() throws -> URL {
            let part = files.isEmpty ? "" : "-\(files.count + 1)"
            let dir = work.appendingPathComponent("SilentSpeak-\(language.rawValue)-\(stamp)\(part)", isDirectory: true)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true,
                                   attributes: [.protectionKey: FileProtectionType.complete])
            return dir
        }
        var dir = try folder()
        func finish() throws {
            files.append(try zipped(dir, listed))
            try fm.removeItem(at: dir)
            count += listed.count
            sounds += listed.filter { $0.sound != nil }.count
            listed = []
            bytes = 0
        }
        for (i, e) in entries.enumerated() {
            try autoreleasepool {
                let name: String, data: Data, frames: Int
                do {
                    guard let d = try vault.read("\(e.id).mouth") else { return }
                    let (n, crops) = try unpack(d)
                    let picture = MouthSheet.jpeg(crops, frames: n)
                    (name, data, frames) = ("\(e.id).\(picture == nil ? "npy" : "jpg")", picture ?? npy(frames: n, bytes: crops), n)
                } catch {
                    lost += 1                      // one bad recording does not keep the others here
                    return
                }
                // Its sound, if it was whispered and kept; it goes without it
                // if that cannot be read.
                let heard = (try? vault.read("\(e.id).sound")).flatMap { try? Sounds.unpack($0) }
                let wav = heard.map { Sounds.wav(pcm: $0.pcm) }
                let size = data.count + (wav?.count ?? 0)
                if !listed.isEmpty, bytes + size > mostInFile {
                    try finish()
                    dir = try folder()
                }
                try data.write(to: dir.appendingPathComponent(name), options: [.atomic, .completeFileProtection])
                var item = Listed(file: name, text: e.text, date: e.date, frames: frames, test: e.isTest,
                                  language: language.rawValue)
                if let heard, let wav {
                    item.sound = "\(e.id).wav"
                    try wav.write(to: dir.appendingPathComponent(item.sound!), options: [.atomic, .completeFileProtection])
                    item.soundOffset = heard.info.offset
                    item.hush = heard.info.measures
                    item.mic = heard.info.mic
                }
                listed.append(item)
                bytes += size
            }
            progress(i + 1)
        }
        guard !listed.isEmpty else { throw Failure.badFile }
        try finish()
        return Exported(files: files, count: count, sounds: sounds, lost: lost)
    }

    /// A zip, beside the work folder, of a folder of recordings and the list of them.
    private static func zipped(_ dir: URL, _ listed: [Listed]) throws -> URL {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        enc.dateEncodingStrategy = .iso8601
        try enc.encode(listed).write(to: dir.appendingPathComponent("clips.json"),
                                     options: [.atomic, .completeFileProtection])
        // Reading a folder "for uploading" gives a zip of it.
        let fm = FileManager.default
        let zip = exportRoot.appendingPathComponent("\(dir.lastPathComponent).zip")
        var coordError: NSError?
        var moveError: Error?
        NSFileCoordinator().coordinate(readingItemAt: dir, options: .forUploading, error: &coordError) { tmp in
            do { try fm.moveItem(at: tmp, to: zip) } catch { moveError = error }
        }
        if coordError != nil || moveError != nil || !fm.fileExists(atPath: zip.path) { throw Failure.zip }
        try? (zip as NSURL).setResourceValue(FileProtectionType.complete, forKey: .fileProtectionKey)
        return zip
    }

    static var exportRoot: URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("export", isDirectory: true)
    }

    static func clearExports() {
        try? FileManager.default.removeItem(at: exportRoot)
        try? FileManager.default.createDirectory(at: exportRoot, withIntermediateDirectories: true,
                                                 attributes: [.protectionKey: FileProtectionType.complete])
    }

    private static func le(_ v: UInt32) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
    private static func u32(_ d: Data, at i: Int) -> UInt32 {
        let b = Array(d[d.startIndex + i ..< d.startIndex + i + 4])
        return UInt32(b[0]) | UInt32(b[1]) << 8 | UInt32(b[2]) << 16 | UInt32(b[3]) << 24
    }
}
