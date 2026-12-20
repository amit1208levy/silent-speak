// Mouth crops for the visual encoder: the same steps as mouth_crops() in
// silentspeak/engine.py. Each frame is aligned to a mean face with a
// similarity transform (rotation, scale, shift) through four points, then a
// 96x96 grey square around the mouth is cut out; the encoder takes its 88x88
// centre, normalised.
//
// Python fits the transform with OpenCV's robust estimator; with four clean
// points that gives the least-squares similarity used here (checked on real
// clips: the matrices differ by less than 1e-4).

/// A grey image, row by row.
public struct GrayImage: Sendable {
    public let width: Int
    public let height: Int
    public var pixels: [UInt8]

    public init(width: Int, height: Int, pixels: [UInt8]) {
        precondition(pixels.count == width * height, "pixels do not match the size")
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    /// From packed RGB or BGRA bytes, with OpenCV's grey formula
    /// (0.299 R + 0.587 G + 0.114 B, in its fixed-point form).
    public init(width: Int, height: Int, bytes: UnsafeBufferPointer<UInt8>, bytesPerRow: Int, order: ChannelOrder) {
        self.width = width
        self.height = height
        var out = [UInt8](repeating: 0, count: width * height)
        let (r, g, b, step) = order.offsets
        for y in 0..<height {
            let row = y * bytesPerRow
            for x in 0..<width {
                let p = row + x * step
                let v = (Int(bytes[p + r]) * 4899 + Int(bytes[p + g]) * 9617 + Int(bytes[p + b]) * 1868 + 8192) >> 14
                out[y * width + x] = UInt8(v)
            }
        }
        pixels = out
    }

    /// The image turned clockwise by `quarterTurns` quarter turns.
    public func rotated(quarterTurns: Int) -> GrayImage {
        let k = ((quarterTurns % 4) + 4) % 4
        guard k != 0 else { return self }
        let w = width, h = height
        let (nw, nh) = k == 2 ? (w, h) : (h, w)
        var out = [UInt8](repeating: 0, count: w * h)
        pixels.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                for y in 0..<h {
                    let row = y * w
                    for x in 0..<w {
                        // Where (x, y) lands after turning clockwise.
                        let (nx, ny): (Int, Int)
                        switch k {
                        case 1: (nx, ny) = (h - 1 - y, x)
                        case 2: (nx, ny) = (w - 1 - x, h - 1 - y)
                        default: (nx, ny) = (y, w - 1 - x)
                        }
                        dst[ny * nw + nx] = src[row + x]
                    }
                }
            }
        }
        return GrayImage(width: nw, height: nh, pixels: out)
    }

    public enum ChannelOrder: Sendable {
        case rgb, bgra
        var offsets: (Int, Int, Int, Int) {
            switch self {
            case .rgb: return (0, 1, 2, 3)
            case .bgra: return (2, 1, 0, 4)
            }
        }
    }
}

/// Four face points in image pixels: the speaker's right eye, left eye, the
/// base of the nose, and the centre of the mouth. ("Right" is the speaker's
/// right, which is on the left of an unmirrored image.)
public typealias FacePoints = [SIMD2<Float>]

/// x' = a x - b y + tx, y' = b x + a y + ty
public struct Similarity: Sendable, Equatable {
    public var a: Float, b: Float, tx: Float, ty: Float

    public func apply(_ p: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2(a * p.x - b * p.y + tx, b * p.x + a * p.y + ty)
    }

    public var inverse: Similarity {
        let d = a * a + b * b
        let ia = a / d, ib = -b / d
        return Similarity(a: ia, b: ib, tx: -(ia * tx - ib * ty), ty: -(ib * tx + ia * ty))
    }

    /// The least-squares similarity that maps src onto dst.
    public static func fit(from src: [SIMD2<Float>], to dst: [SIMD2<Float>]) -> Similarity? {
        guard src.count == dst.count, src.count >= 2 else { return nil }
        let n = Float(src.count)
        let ms = src.reduce(SIMD2<Float>(0, 0), +) / n, md = dst.reduce(SIMD2<Float>(0, 0), +) / n
        var norm: Float = 0, c: Float = 0, s: Float = 0
        for (p, q) in zip(src, dst) {
            let u = p - ms, v = q - md
            norm += u.x * u.x + u.y * u.y
            c += u.x * v.x + u.y * v.y
            s += u.x * v.y - u.y * v.x
        }
        guard norm > 1e-6 else { return nil }
        let a = c / norm, b = s / norm
        return Similarity(a: a, b: b, tx: md.x - (a * ms.x - b * ms.y), ty: md.y - (b * ms.x + a * ms.y))
    }
}

public enum MouthCrop {
    /// The four points of the mean face (dlib's 68-point layout) that frames
    /// are aligned to, on a 256x256 canvas.
    public static let reference: FacePoints = [
        SIMD2<Float>(102.07394409179688, 94.27230072021484),
        SIMD2<Float>(156.36131286621094, 93.57815551757812),
        SIMD2<Float>(129.0037384033203, 135.90342712402344),
        SIMD2<Float>(129.31336975097656, 157.822998046875),
    ]
    public static let size = 96
    public static let inner = 88
    /// The mean face's mouth width (corners 48 to 54) on the same canvas.
    public static let referenceMouthWidth: Float = 45.03

    /// How wide the mouth comes out in the aligned crop, as a share of the
    /// mean face's: about 1 when the four points are right. Far from 1 (the
    /// whole face in the crop, or only part of the lips) means the points are
    /// wrong and the crop is not what the model was trained on.
    public static func mouthScale(_ p: FacePoints, lips: [SIMD2<Float>]) -> Float? {
        guard !lips.isEmpty, let tf = Similarity.fit(from: p, to: reference) else { return nil }
        let xs = lips.map { tf.apply($0).x }
        return ((xs.max() ?? 0) - (xs.min() ?? 0)) / referenceMouthWidth
    }
    public static let mouthScaleRange: ClosedRange<Float> = 0.6...1.6

    /// The four corners of the part of the frame that becomes the encoder's
    /// 88x88 input, in frame pixels (for drawing it over the frame).
    public static func cropCorners(_ sm: FacePoints) -> [SIMD2<Float>]? {
        guard let tf = Similarity.fit(from: sm, to: reference) else { return nil }
        let mouth = tf.apply(sm[3])
        let cx = min(max((mouth.x.rounded(.toNearestOrEven)) - Float(size / 2), 0), Float(256 - size)) + Float(size / 2)
        let cy = min(max((mouth.y.rounded(.toNearestOrEven)) - Float(size / 2), 0), Float(256 - size)) + Float(size / 2)
        let h = Float(inner) / 2, inv = tf.inverse
        return [SIMD2(cx - h, cy - h), SIMD2(cx + h, cy - h), SIMD2(cx + h, cy + h), SIMD2(cx - h, cy + h)].map(inv.apply)
    }

    /// Frames without a face take their points from the nearest frames with
    /// one (linear in between, held at the ends). nil when no frame has one.
    public static func fillMissing(_ points: [FacePoints?]) -> [FacePoints]? {
        let known = points.indices.filter { points[$0] != nil }
        guard let first = known.first, let last = known.last else { return nil }
        var out = points.map { $0 ?? [] }
        for (a, b) in zip(known, known.dropFirst()) where b > a + 1 {
            for k in (a + 1)..<b {
                let t = Float(k - a) / Float(b - a)
                out[k] = zip(out[a], out[b]).map { $0 + t * ($1 - $0) }
            }
        }
        for k in 0..<first { out[k] = out[first] }
        for k in (last + 1)..<out.count { out[k] = out[last] }
        return out
    }

    public enum Failure: Error, Equatable {
        case noFace, cannotAlign, lengthMismatch
    }

    /// One 96x96 crop per frame, row by row.
    public static func crops(frames: [GrayImage], points: [FacePoints?], smooth: Int = 12) throws -> [[UInt8]] {
        guard frames.count == points.count else { throw Failure.lengthMismatch }
        guard let pts = fillMissing(points) else { throw Failure.noFace }
        let half = smooth / 2
        var out = [[UInt8]]()
        out.reserveCapacity(frames.count)
        for (i, frame) in frames.enumerated() {
            // Average the points over a window around this frame (steadier
            // crops), then move the average back onto this frame's centre.
            let m = min(half, i, pts.count - 1 - i)
            let window = pts[(i - m)...(i + m)]
            var sm = (0..<4).map { k in window.reduce(SIMD2<Float>(0, 0)) { $0 + $1[k] } / Float(window.count) }
            let shift = pts[i].reduce(SIMD2<Float>(0, 0), +) / 4 - sm.reduce(SIMD2<Float>(0, 0), +) / 4
            sm = sm.map { $0 + shift }
            out.append(try crop(frame, points: sm))
        }
        return out
    }

    /// The 96x96 crop of one frame from its (already smoothed) points.
    public static func crop(_ frame: GrayImage, points sm: FacePoints) throws -> [UInt8] {
        guard let tf = Similarity.fit(from: sm, to: reference) else { throw Failure.cannotAlign }
        let mouth = tf.apply(sm[3])
        let cx = Int(mouth.x.rounded(.toNearestOrEven)), cy = Int(mouth.y.rounded(.toNearestOrEven))
        let x0 = min(max(cx - size / 2, 0), 256 - size), y0 = min(max(cy - size / 2, 0), 256 - size)
        return sample(frame, tf.inverse, x0: x0, y0: y0)
    }

    /// The live version of `crops` for one frame: the points are averaged over
    /// the frames before it (the recording also uses the ones after), then
    /// moved back onto this frame's centre. Returns the 88x88 centre the
    /// encoder sees, row by row.
    public static func liveView(_ frame: GrayImage, recent: [FacePoints]) -> [UInt8]? {
        guard let now = recent.last else { return nil }
        var sm = (0..<4).map { k in recent.reduce(SIMD2<Float>(0, 0)) { $0 + $1[k] } / Float(recent.count) }
        let shift = now.reduce(SIMD2<Float>(0, 0), +) / 4 - sm.reduce(SIMD2<Float>(0, 0), +) / 4
        sm = sm.map { $0 + shift }
        guard let c = try? crop(frame, points: sm) else { return nil }
        let off = (size - inner) / 2
        var out = [UInt8]()
        out.reserveCapacity(inner * inner)
        for y in off..<(off + inner) { out += c[(y * size + off)..<(y * size + off + inner)] }
        return out
    }

    /// The crop's pixels: each output pixel looks up its place in the frame
    /// (bilinear; outside the frame counts as black, as in OpenCV).
    static func sample(_ img: GrayImage, _ inv: Similarity, x0: Int, y0: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: size * size)
        img.pixels.withUnsafeBufferPointer { px in
            func at(_ x: Int, _ y: Int) -> Float {
                (x < 0 || y < 0 || x >= img.width || y >= img.height) ? 0 : Float(px[y * img.width + x])
            }
            for v in 0..<size {
                for u in 0..<size {
                    let p = inv.apply(SIMD2(Float(x0 + u), Float(y0 + v)))
                    let fx = p.x.rounded(.down), fy = p.y.rounded(.down)
                    let x = Int(fx), y = Int(fy)
                    let dx = p.x - fx, dy = p.y - fy
                    let top = at(x, y) * (1 - dx) + at(x + 1, y) * dx
                    let bottom = at(x, y + 1) * (1 - dx) + at(x + 1, y + 1) * dx
                    let val = top * (1 - dy) + bottom * dy
                    out[v * size + u] = UInt8(min(max(val.rounded(), 0), 255))
                }
            }
        }
        return out
    }

    /// The encoder's input: the 88x88 centre of each crop, scaled to 0...1
    /// and normalised with the training mean and spread. Shape (T, 88, 88).
    public static func encoderInput(_ crops: [[UInt8]]) -> [Float] {
        let off = (size - inner) / 2
        var out = [Float]()
        out.reserveCapacity(crops.count * inner * inner)
        for c in crops {
            for y in off..<(off + inner) {
                for x in off..<(off + inner) {
                    out.append((Float(c[y * size + x]) / 255 - 0.421) / 0.165)
                }
            }
        }
        return out
    }
}
