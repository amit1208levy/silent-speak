import AVFoundation
import Foundation
import LipKit

/// The sound of a whispered recording (the recording mode's whisper option),
/// kept beside its mouth crops: for training, on a computer, a model that
/// reads whispers, apart from the lips, so that the two can read together in
/// the Test tab. Kept only when Hush heard the person's whisper; in the
/// vault, encrypted, like the rest, and it leaves the phone only in an export.
enum Sounds {
    private static let magic = Data("SSS1".utf8)
    static let rate = Hush.rate

    /// What is kept with the samples.
    struct Info: Codable, Equatable {
        /// Where the sound begins, after the recording's first frame (s).
        let offset: Double
        let measures: Hush.Measures
        /// Which microphone, as iOS names it (to compare exports).
        let mic: String
    }

    enum Failure: Error { case badFile }

    /// "SSS1", the rate and the info's length (UInt32, little-endian), the
    /// info (JSON), then the samples (Int16, little-endian).
    static func pack(_ samples: [Float], info: Info) throws -> Data {
        let json = try JSONEncoder().encode(info)
        var out = magic
        out.append(le(UInt32(rate)))
        out.append(le(UInt32(json.count)))
        out.append(json)
        var pcm = [Int16](repeating: 0, count: samples.count)
        for (i, x) in samples.enumerated() {
            pcm[i] = Int16((max(-1, min(1, x.isFinite ? x : 0)) * 32767).rounded()).littleEndian
        }
        pcm.withUnsafeBytes { out.append(contentsOf: $0) }
        return out
    }

    /// The info, and the samples' bytes as they were packed.
    static func unpack(_ data: Data) throws -> (info: Info, pcm: Data) {
        guard data.count >= 12, data.prefix(4) == magic, u32(data, at: 4) == UInt32(rate) else { throw Failure.badFile }
        let n = Int(u32(data, at: 8))
        guard n > 0, n <= 100_000, data.count >= 12 + n, (data.count - 12 - n) % 2 == 0 else { throw Failure.badFile }
        let start = data.startIndex + 12
        let info = try JSONDecoder().decode(Info.self, from: data[start ..< start + n])
        return (info, Data(data[(start + n)...]))
    }

    /// A WAV file (16-bit mono PCM) of packed samples: it plays on any computer.
    static func wav(pcm: Data) -> Data {
        var out = Data("RIFF".utf8)
        out.append(le(UInt32(36 + pcm.count)))
        out.append(Data("WAVEfmt ".utf8))
        out.append(le(UInt32(16)))
        out.append(le16(1))                                      // PCM
        out.append(le16(1))                                      // mono
        out.append(le(UInt32(rate)))
        out.append(le(UInt32(rate * 2)))                         // bytes a second
        out.append(le16(2))                                      // bytes a sample
        out.append(le16(16))                                     // bits a sample
        out.append(Data("data".utf8))
        out.append(le(UInt32(pcm.count)))
        out.append(pcm)
        return out
    }

    /// The microphone iOS records with now and how (its place on the phone
    /// and its pattern), and the audio session's mode.
    static func micNow() -> String {
        let session = AVAudioSession.sharedInstance()
        let input = session.currentRoute.inputs.first
        let source = input?.selectedDataSource
        return [input?.portType.rawValue, source?.dataSourceName, source?.selectedPolarPattern?.rawValue,
                session.mode.rawValue].compactMap { $0 }.joined(separator: " · ")
    }

    private static func le(_ v: UInt32) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
    private static func le16(_ v: UInt16) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
    private static func u32(_ d: Data, at i: Int) -> UInt32 {
        let b = Array(d[d.startIndex + i ..< d.startIndex + i + 4])
        return UInt32(b[0]) | UInt32(b[1]) << 8 | UInt32(b[2]) << 16 | UInt32(b[3]) << 24
    }
}
