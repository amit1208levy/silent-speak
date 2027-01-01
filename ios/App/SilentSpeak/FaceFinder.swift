import CoreImage
import CoreML
import LipKit
import Vision

/// Finds the face in a frame, and in it the model's four points.
///
/// In front, Apple's Vision does it on whatever chip it likes. Behind another
/// app (the keyboard mode) build 152 found no face at all: iOS refuses an app
/// there some of the chips, and nothing says which ways of asking still work.
/// So each is tried there, until one finds a face, and what the others said is
/// kept for the window to show. Used on the camera's queue only.
final class FaceFinder {
    /// What was found in one frame.
    struct Found {
        let points: FacePoints
        /// The face's proportions (nil when they cannot be measured).
        let shape: (mouthWidths: Float, drop: Float)?
        /// The mouth's width in the crop, as a share of the mean face's.
        let scale: Float?
        /// Eye, nose and lip outlines, and the face's box (for the points view).
        let outlines: [[SIMD2<Float>]]
        let box: CGRect
        /// Found by Core Image, which gives no outlines to measure.
        var rough = false
    }

    private enum Way: Int, CaseIterable {
        /// Vision on the processor, stage by stage.
        case processor = 1
        /// The same, asked for in the way that was there before.
        case oldProcessor
        /// Vision on whatever it chooses.
        case usual
        /// Vision without its first step: Core Image finds the face.
        case inBox
        /// Core Image alone, an older and rougher finder.
        case coreImage
    }

    private var way = Way.processor
    private var behind = false
    /// Frames in a row without a face, in the background.
    private var misses = 0
    /// Frames read by Core Image alone.
    private var rough = 0
    /// What each way said when it failed.
    private var said: [Way: String] = [:]

    /// While recording, a face is looked for in every so many frames: each,
    /// unless that takes longer than the camera gives, on the processor, when
    /// frames would be lost.
    var every: Int { behind ? min(4, max(1, Int((took / 0.025).rounded(.up)))) : 1 }
    /// About how long one takes (s).
    private var took = 0.0

    /// For the window while there is no face: the way in use, and what failed.
    var note: String {
        "\(way.rawValue) · " + said.sorted { $0.key.rawValue < $1.key.rawValue }.map { "\($0.key.rawValue): \($0.value)" }.joined(separator: ", ")
    }

    /// Core Image without the GPU.
    private lazy var software = CIContext(options: [.useSoftwareRenderer: true])
    private lazy var detector = CIDetector(ofType: CIDetectorTypeFace, context: software,
                                           options: [CIDetectorAccuracy: CIDetectorAccuracyHigh])

    func find(_ gray: GrayImage) -> Found? {
        guard let image = Camera.grayCGImage(gray.pixels, width: gray.width, height: gray.height) else { return nil }
        guard Compute.inBackground else {
            behind = false
            return try? vision(image, .usual)
        }
        if !behind {
            behind = true
            way = .processor
            misses = 0
            said = [:]
        }
        if let found = attempt(way, image) {
            misses = 0
            // The rough one only while Vision sees nothing.
            guard way == .coreImage else { return found }
            rough += 1
            guard rough % 25 == 0, let better = another(image) else { return found }
            return better
        }
        misses += 1
        // At once, and then about once a second: does another way see a face?
        return misses % 10 == 1 ? another(image) : nil
    }

    private func another(_ image: CGImage) -> Found? {
        for other in Way.allCases where other != way {
            if let found = attempt(other, image) {
                way = other
                misses = 0
                return found
            }
        }
        return nil
    }

    private func attempt(_ way: Way, _ image: CGImage) -> Found? {
        let start = ProcessInfo.processInfo.systemUptime
        defer { if way == self.way { took += 0.2 * (ProcessInfo.processInfo.systemUptime - start - took) } }
        do {
            let found = way == .coreImage ? coreImage(image) : try vision(image, way)
            said[way] = nil
            return found
        } catch {
            // Its kind and number only.
            let e = error as NSError
            said[way] = "\(e.domain.split(separator: ".").last ?? "?") \(e.code)"
            return nil
        }
    }

    // MARK: Vision

    /// Vision's face regions reduced to the model's four points, in pixels
    /// with y down. nil when there is no face.
    private func vision(_ image: CGImage, _ way: Way) throws -> Found? {
        let w = image.width, h = image.height, size = CGSize(width: w, height: h)
        let request = VNDetectFaceLandmarksRequest()
        if way == .processor || way == .inBox {
            for (stage, devices) in try request.supportedComputeStageDevices {
                let processor = devices.first { if case .cpu = $0 { return true } else { return false } }
                if let processor { request.setComputeDevice(processor, for: stage) }
            }
        } else if way == .oldProcessor {
            request.usesCPUOnly = true
        }
        if way == .inBox {
            guard let face = face(in: image) else { return nil }
            request.inputFaceObservations = [VNFaceObservation(boundingBox: VNNormalizedRectForImageRect(face.bounds, w, h))]
        }
        let handler = VNImageRequestHandler(cgImage: image, orientation: .up, options: way == .usual ? [:] : [.ciContext: software])
        try handler.perform([request])
        guard let face = request.results?.max(by: { $0.boundingBox.width < $1.boundingBox.width }),
              let lm = face.landmarks,
              let leftEye = lm.leftEye, let rightEye = lm.rightEye, let nose = lm.nose,
              let outer = lm.outerLips, let inner = lm.innerLips
        else { return nil }
        func px(_ r: VNFaceLandmarkRegion2D) -> [SIMD2<Float>] {
            // Vision's origin is bottom left.
            r.pointsInImage(imageSize: size).map { SIMD2(Float($0.x), Float(CGFloat(h) - $0.y)) }
        }
        let lips = px(outer) + px(inner)
        let eyes = [px(leftEye), px(rightEye)]
        guard let p = FaceRegions.fourPoints(eyes: eyes, nose: px(nose), lips: lips) else { return nil }
        let b = VNImageRectForNormalizedRect(face.boundingBox, w, h)
        return Found(points: p, shape: FaceRegions.proportions(p, lips: lips),
                     scale: MouthCrop.mouthScale(p, lips: lips),
                     outlines: eyes + [px(nose), lips],
                     box: CGRect(x: b.minX, y: CGFloat(h) - b.maxY, width: b.width, height: b.height))
    }

    // MARK: Core Image

    private func face(in image: CGImage) -> CIFaceFeature? {
        detector?.features(in: CIImage(cgImage: image)).compactMap { $0 as? CIFaceFeature }
            .max { $0.bounds.width < $1.bounds.width }
    }

    private func coreImage(_ image: CGImage) -> Found? {
        guard let f = face(in: image), f.hasLeftEyePosition, f.hasRightEyePosition, f.hasMouthPosition else { return nil }
        let h = CGFloat(image.height)
        func px(_ p: CGPoint) -> SIMD2<Float> { SIMD2(Float(p.x), Float(h - p.y)) }
        guard let p = FaceRegions.fourPoints(eyes: [px(f.leftEyePosition), px(f.rightEyePosition)], mouth: px(f.mouthPosition)) else { return nil }
        return Found(points: p, shape: nil, scale: nil, outlines: [],
                     box: CGRect(x: f.bounds.minX, y: h - f.bounds.maxY, width: f.bounds.width, height: f.bounds.height), rough: true)
    }
}
