import AVFoundation
import LipKit
import SwiftUI
import UIKit
import Vision

/// The front camera, upright and not mirrored. Every frame is checked for a
/// face (to show whether the mouth is in view); while recording, the frame
/// in grey and its four face points are kept. Nothing leaves the phone and
/// no video is written anywhere.
final class Camera: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    struct Clip {
        let frames: [GrayImage]
        let points: [FacePoints?]
        var seconds: Double { Double(frames.count) / 25 }
    }

    enum State: Equatable { case idle, denied, unavailable, running }

    let session = AVCaptureSession()
    @Published private(set) var state = State.idle
    @Published private(set) var faceFound = false
    @Published private(set) var recording = false
    /// What the reading model sees (the mouth crop), while showMouth is on.
    @Published private(set) var mouthView: UIImage?
    /// Set by the screen; read on the frame queue.
    var showMouth: Bool {
        get { mouthLock.withLock { wantMouth } }
        set { mouthLock.withLock { wantMouth = newValue }; if !newValue { mouthView = nil } }
    }
    private let mouthLock = NSLock()
    private var wantMouth = false
    /// Recent face points (time, points) for the live crop's smoothing.
    private var recent: [(Double, FacePoints)] = []

    /// Longest recording: a sentence, not a speech (also caps the memory used).
    static let maxSeconds = 8.0

    private let queue = DispatchQueue(label: "camera.frames", qos: .userInitiated)
    // Touched only on `queue`.
    private var isRecording = false
    private var frames: [GrayImage] = []
    private var points: [FacePoints?] = []
    private var times: [Double] = []
    private var lastFace = false
    private var capped = false
    private var frameCount = 0
    private var finish: ((Clip) -> Void)?

    func start() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: configure()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { ok in
                DispatchQueue.main.async { ok ? self.configure() : (self.state = .denied) }
            }
        default: state = .denied
        }
    }

    func stop() {
        queue.async { self.session.stopRunning() }
        state = .idle
    }

    private func configure() {
        guard state != .running else { return }
        queue.async {
            if self.session.inputs.isEmpty {
                guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front),
                      let input = try? AVCaptureDeviceInput(device: device),
                      self.session.canAddInput(input)
                else {
                    DispatchQueue.main.async { self.state = .unavailable }
                    return
                }
                self.session.beginConfiguration()
                self.session.sessionPreset = .vga640x480
                self.session.addInput(input)
                let output = AVCaptureVideoDataOutput()
                output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
                output.alwaysDiscardsLateVideoFrames = true
                output.setSampleBufferDelegate(self, queue: self.queue)
                if self.session.canAddOutput(output) { self.session.addOutput(output) }
                if let c = output.connection(with: .video) {
                    if c.isVideoRotationAngleSupported(90) { c.videoRotationAngle = 90 }
                    if c.isVideoMirroringSupported {
                        c.automaticallyAdjustsVideoMirroring = false
                        c.isVideoMirrored = false
                    }
                }
                // About 30 frames a second; the clip is brought to 25 afterwards.
                try? device.lockForConfiguration()
                device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
                device.unlockForConfiguration()
                self.session.commitConfiguration()
            }
            self.session.startRunning()
            DispatchQueue.main.async { self.state = .running }
        }
    }

    func startRecording() {
        guard !recording else { return }
        recording = true
        queue.async {
            self.frames = []
            self.points = []
            self.times = []
            self.capped = false
            self.isRecording = true
        }
    }

    /// Stops and hands over the clip, at 25 frames a second.
    func stopRecording(_ done: @escaping (Clip) -> Void) {
        queue.async {
            self.isRecording = false
            let idx = Resample.indices(times: self.times)
            let clip = Clip(frames: idx.map { self.frames[$0] }, points: idx.map { self.points[$0] })
            self.frames = []
            self.points = []
            self.times = []
            DispatchQueue.main.async {
                self.recording = false
                done(clip)
            }
        }
    }

    // MARK: frames (on `queue`)

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        frameCount += 1
        // Between recordings the face check only drives the indicator: every
        // third frame is enough and keeps the phone cooler.
        guard isRecording || frameCount % 3 == 0 else { return }
        let face = Self.facePoints(buffer)
        if (face != nil) != lastFace {
            lastFace = face != nil
            let found = lastFace
            DispatchQueue.main.async { self.faceFound = found }
        }
        let t = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
        if showMouth, frameCount % 3 == 0 { updateMouthView(buffer, face: face, time: t) }
        guard isRecording else { return }
        if let first = times.first, t - first > Self.maxSeconds {
            if !capped {
                capped = true
                DispatchQueue.main.async { self.autoStop?() }
            }
            return
        }
        guard let gray = Self.gray(buffer) else { return }
        frames.append(gray)
        points.append(face)
        times.append(t)
    }

    /// The live mouth crop, about ten times a second. Smoothed over the last
    /// quarter of a second, about as a recording is (it also looks ahead).
    private func updateMouthView(_ buffer: CVPixelBuffer, face: FacePoints?, time: Double) {
        guard let face else {
            recent.removeAll()
            DispatchQueue.main.async { self.mouthView = nil }
            return
        }
        recent.append((time, face))
        recent.removeAll { time - $0.0 > 0.25 }
        guard let gray = Self.gray(buffer),
              let pixels = MouthCrop.liveView(gray, recent: recent.map(\.1)),
              let image = Self.grayImage(pixels, side: MouthCrop.inner) else { return }
        DispatchQueue.main.async { if self.showMouth { self.mouthView = image } }
    }

    static func grayImage(_ pixels: [UInt8], side: Int) -> UIImage? {
        guard pixels.count == side * side,
              let provider = CGDataProvider(data: Data(pixels) as CFData),
              let cg = CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: side,
                               space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0),
                               provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        return UIImage(cgImage: cg)
    }

    /// Called when a recording reaches its longest; set by the screen.
    var autoStop: (() -> Void)?

    static func gray(_ buffer: CVPixelBuffer) -> GrayImage? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        let row = CVPixelBufferGetBytesPerRow(buffer)
        let bytes = UnsafeBufferPointer(start: base.assumingMemoryBound(to: UInt8.self), count: row * h)
        return GrayImage(width: w, height: h, bytes: bytes, bytesPerRow: row, order: .bgra)
    }

    /// Vision's face regions reduced to the model's four points, in pixels
    /// with y down. nil when there is no face.
    static func facePoints(_ buffer: CVPixelBuffer) -> FacePoints? {
        let request = VNDetectFaceLandmarksRequest()
        let handler = VNImageRequestHandler(cvPixelBuffer: buffer, orientation: .up)
        guard (try? handler.perform([request])) != nil,
              let face = request.results?.max(by: { $0.boundingBox.width < $1.boundingBox.width }),
              let lm = face.landmarks,
              let leftEye = lm.leftEye, let rightEye = lm.rightEye, let nose = lm.nose,
              let outer = lm.outerLips, let inner = lm.innerLips
        else { return nil }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        let size = CGSize(width: w, height: h)
        func px(_ r: VNFaceLandmarkRegion2D) -> [SIMD2<Float>] {
            // Vision's origin is bottom left.
            r.pointsInImage(imageSize: size).map { SIMD2(Float($0.x), Float(CGFloat(h) - $0.y)) }
        }
        return FaceRegions.fourPoints(eyes: [px(leftEye), px(rightEye)], nose: px(nose), lips: px(outer) + px(inner))
    }
}

/// The camera picture, mirrored like a mirror (the recording is not).
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class View: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var preview: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> View {
        let v = View()
        v.preview.session = session
        v.preview.videoGravity = .resizeAspectFill
        v.backgroundColor = .black
        return v
    }

    func updateUIView(_ uiView: View, context: Context) {}

    /// One picture at a time: a session feeds a single preview reliably.
    static func dismantleUIView(_ uiView: View, coordinator: ()) {
        uiView.preview.session = nil
    }
}
