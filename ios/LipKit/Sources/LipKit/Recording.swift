import Foundation
import MLX

// What the app needs between the camera and the model, kept here so that it
// is tested on Linux with the rest: the four face points from Vision's face
// regions, resampling the camera's frames to the model's 25 per second, the
// sentence bank, and the stored form of one recording.

public enum FaceRegions {
    /// The four points the model aligns on (speaker's right eye, left eye,
    /// nose base, mouth centre) from face regions in image pixels, y down,
    /// in the image as the camera sees it (not mirrored).
    ///
    /// - eyes: the two eye outlines, in any order; the one further left in
    ///   the image is the speaker's right eye.
    /// - nose: the nose outline; its base is the mean of its lowest quarter.
    /// - lips: the outer and inner lip outlines together.
    public static func fourPoints(eyes: [[SIMD2<Float>]], nose: [SIMD2<Float>], lips: [SIMD2<Float>]) -> FacePoints? {
        guard eyes.count == 2, eyes.allSatisfy({ !$0.isEmpty }), !nose.isEmpty, !lips.isEmpty else { return nil }
        func mean(_ p: [SIMD2<Float>]) -> SIMD2<Float> { p.reduce(.zero, +) / Float(p.count) }
        var e = eyes.map(mean)
        if e[0].x > e[1].x { e.swapAt(0, 1) }
        let ys = nose.map(\.y)
        let lo = ys.max()!, hi = ys.min()!
        let base = nose.filter { $0.y >= lo - 0.25 * (lo - hi) }
        let points = [e[0], e[1], mean(base), mean(lips)]
        return points.allSatisfy({ $0.x.isFinite && $0.y.isFinite }) ? points : nil
    }

    /// The mouth's width: across the lip outlines.
    public static func lipWidth(_ lips: [SIMD2<Float>]) -> Float {
        let xs = lips.map(\.x)
        return (xs.max() ?? 0) - (xs.min() ?? 0)
    }

    /// Whether the four points have a face's proportions: the eyes about one
    /// to two mouth widths apart, and the mouth about one eye distance below
    /// the eyes. Frames where the face finder got the face wrong (it can, for
    /// a moment) fail this and are left out; their crop then comes from the
    /// frames around them.
    public static func plausible(_ p: FacePoints, lipWidth: Float) -> Bool {
        guard p.count == 4, lipWidth > 0 else { return false }
        let eyes = p[1] - p[0]
        let between = (eyes.x * eyes.x + eyes.y * eyes.y).squareRoot()
        guard between > 0 else { return false }
        let mid = (p[0] + p[1]) / 2
        let down = ((p[3] - mid).x * (p[3] - mid).x + (p[3] - mid).y * (p[3] - mid).y).squareRoot()
        let mouthWidths = between / lipWidth, drop = down / between
        return (0.8...2.5).contains(mouthWidths) && (0.6...1.8).contains(drop)
    }
}

/// Leaves out a frame whose face is suddenly much bigger or smaller than in
/// the frames just before (the face finder sometimes gets it wrong for a few
/// frames). A real change of size, held for longer than `resetAfter`
/// seconds, is accepted.
public struct FaceSteadiness: Sendable {
    public var window = 15
    public var tolerance: Float = 0.3
    public var resetAfter = 1.5
    private var sizes: [Float] = []
    private var rejectedSince: Double?

    public init() {}

    public mutating func reset() {
        sizes.removeAll()
        rejectedSince = nil
    }

    /// Whether to keep this frame's points (t in seconds).
    public mutating func accept(_ p: FacePoints, at t: Double) -> Bool {
        let d = p[1] - p[0]
        let size = (d.x * d.x + d.y * d.y).squareRoot()
        defer { if sizes.count > window { sizes.removeFirst(sizes.count - window) } }
        guard !sizes.isEmpty else { sizes = [size]; return true }
        let median = sizes.sorted()[sizes.count / 2]
        if abs(size / median - 1) <= tolerance {
            sizes.append(size)
            rejectedSince = nil
            return true
        }
        if let since = rejectedSince, t - since >= resetAfter {
            sizes = [size]
            rejectedSince = nil
            return true
        }
        if rejectedSince == nil { rejectedSince = t }
        return false
    }
}

public enum Resample {
    /// For a clip whose frames arrived at `times` (seconds, increasing), the
    /// frame nearest each tick of a `fps` clock starting at the first frame.
    public static func indices(times: [Double], fps: Double = 25) -> [Int] {
        guard let first = times.first, let last = times.last else { return [] }
        let count = Int(((last - first) * fps).rounded(.down)) + 1
        var out: [Int] = []
        out.reserveCapacity(count)
        var j = 0
        for k in 0..<count {
            let t = first + Double(k) / fps
            while j + 1 < times.count, abs(times[j + 1] - t) <= abs(times[j] - t) { j += 1 }
            out.append(j)
        }
        return out
    }
}

public struct SentenceBank: Sendable {
    public let all: [String]
    /// Sentences kept for testing only: never trained on.
    public let test: [String]
    public let train: [String]

    /// One sentence per line; empty lines and lines starting with # are ignored.
    public init(text: String) {
        var seen = Set<String>()
        var all: [String] = []
        for line in text.split(whereSeparator: \.isNewline) {
            let s = line.trimmingCharacters(in: .whitespaces)
            guard !s.isEmpty, !s.hasPrefix("#"), seen.insert(TextNorm.normalize(s)).inserted else { continue }
            all.append(s)
        }
        self.all = all
        test = all.filter(Split.isTestSentence)
        train = all.filter { !Split.isTestSentence($0) }
    }
}

/// One recorded sentence: the encoder's features, never the video.
public struct Recording: Sendable, Identifiable {
    public let id: String
    public let text: String
    public let date: Date
    public let features: Features

    public init(id: String = UUID().uuidString, text: String, date: Date = Date(), features: Features) {
        self.id = id
        self.text = text
        self.date = date
        self.features = features
    }

    public var isTest: Bool { Split.isTestSentence(text) }
    public var sample: Sample { Sample(features: features, text: text) }

    public func toData() throws -> Data {
        let f = MLXArray(features.values, [features.frames, features.width]).asType(.float16)
        return try saveToData(arrays: ["features": f], metadata: [
            "id": id, "text": text, "date": String(date.timeIntervalSince1970), "version": "1",
        ])
    }

    public static func from(data: Data) throws -> Recording {
        let (arrays, meta) = try loadArraysAndMetadata(data: data)
        guard let a = arrays["features"], a.ndim == 2, let id = meta["id"], let text = meta["text"],
              let t = Double(meta["date"] ?? "")
        else { throw ModelError.badFile }
        let f = a.asType(.float32)
        return Recording(id: id, text: text, date: Date(timeIntervalSince1970: t),
                         features: Features(frames: f.dim(0), width: f.dim(1), values: f.asArray(Float.self)))
    }
}
