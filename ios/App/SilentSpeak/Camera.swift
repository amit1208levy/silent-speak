import AVFoundation
import LipKit
import SwiftUI
import UIKit

/// The front camera, upright and not mirrored. Every frame is checked for a
/// face (to show whether the mouth is in view); while recording, the frame
/// in grey and its four face points are kept. In the aloud mode the
/// microphone is on too: the speech is cut at its pauses into pieces of up to
/// 20 s, and each piece's frames and sound are handed over as soon as it ends
/// (and then dropped here), to be transcribed. With the whisper option of the
/// recording mode, each recording comes with the sound under its frames.
/// Nothing leaves the phone and no video or sound is written anywhere here.
final class Camera: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    struct Clip {
        let frames: [GrayImage]
        let points: [FacePoints?]
        /// What was heard (16 kHz mono), in the aloud mode and the whisper
        /// option only.
        var audio: [Float] = []
        /// Where that sound begins, after the first frame (s): the whisper
        /// option's sound starts with the first frame unless the microphone
        /// started late.
        var soundOffset = 0.0
        var seconds: Double { Double(frames.count) / 25 }
    }

    enum State: Equatable { case idle, denied, unavailable, running }

    let session = AVCaptureSession()
    @Published private(set) var state = State.idle
    @Published private(set) var faceFound = false
    @Published private(set) var recording = false
    /// The microphone (the aloud mode, the whisper option): off, on, or not allowed.
    enum Mic: Equatable { case off, on, denied }
    @Published private(set) var mic = Mic.off
    let audio = AudioTap()
    private var micInput: AVCaptureDeviceInput?
    /// What the reading model sees (the mouth crop), while showMouth is on.
    @Published private(set) var mouthView: UIImage?
    /// Set by the screen; read on the frame queue.
    var showMouth: Bool {
        get { mouthLock.withLock { wantMouth || forWindow } }
        set { mouthLock.withLock { wantMouth = newValue }; if !showMouth { mouthView = nil } }
    }
    /// Instead of the crop, the whole frame with what the face finder found
    /// drawn on it (the four points, the outlines, and the square that is
    /// cut out), to see why a crop is wrong. Set by the screen.
    var showPoints: Bool {
        get { mouthLock.withLock { wantPoints && !forWindow } }
        set { mouthLock.withLock { wantPoints = newValue } }
    }
    /// While the person types over the camera's screen, frames are let go
    /// unread: each one draws that screen again, also under the keyboard
    /// (Keyboard). Not while recording, or for the keyboard mode's window.
    var resting: Bool {
        get { mouthLock.withLock { rests && !forWindow } }
        set { mouthLock.withLock { rests = newValue } }
    }
    private var rests = false
    /// The keyboard mode's window shows the crop too, whatever the screen
    /// asks for; a recording that reaches its longest is then its own.
    func showInWindow(_ on: Bool, longest: (() -> Void)? = nil) {
        mouthLock.withLock { forWindow = on }
        windowStop = longest
        if !showMouth { mouthView = nil }
    }
    /// Why there may be no face, for the window (FaceFinder).
    private(set) var noFaceNote = ""
    /// The frames that come are black: iOS has the camera on, and shows it nothing.
    private(set) var black = false
    private var frameAt = ProcessInfo.processInfo.systemUptime
    /// How long no frame has come (s).
    var silence: Double { ProcessInfo.processInfo.systemUptime - mouthLock.withLock { frameAt } }

    /// Starts the camera again if it stopped by itself.
    func revive() {
        guard state == .running else { return }
        queue.async { if !self.session.isRunning { self.session.startRunning() } }
    }
    private var windowStop: (() -> Void)?
    private var forWindow = false
    private var wantPoints = false
    private let mouthLock = NSLock()
    private var wantMouth = false
    /// Recent face points (time, points) for the live crop's smoothing.
    private var recent: [(Double, FacePoints)] = []
    /// Leaves out frames where the face finder got the size of the face wrong.
    private var steady = FaceSteadiness()
    private var lastSeen = -Double.infinity
    /// Clockwise quarter turns that make the camera's frames upright (found
    /// from where the mouth is against the eyes).
    private var turns = 0
    /// Why a found face was kept or left out.
    enum Check { case kept, shape, scale, jump }
    /// The last 30 checks.
    private var leftOut: [Check] = []
    private var leftOutShareSeen = 0.0
    /// Share of recent frames left out as wrong (shown under the mouth view).
    @Published private(set) var leftOutShare = 0.0
    /// When many are left out: why, and the last face's proportions (eye
    /// distance in mouth widths, mouth drop in eye distances), so that a
    /// screenshot says what to change.
    @Published private(set) var leftOutWhy = ""
    /// Whether the mouth is seen well enough to record: a face, and at most
    /// two of the last ten checks left out. Recording starts only then.
    @Published private(set) var faceOK = false
    private var lastOK = false

    /// Longest recording: a sentence, not a speech (also caps the memory used).
    static let maxSeconds = 8.0
    /// Longest aloud session (its pieces are cut as it goes, so memory stays
    /// at one piece's frames).
    static let maxTalkSeconds = 600.0

    private let queue = DispatchQueue(label: "camera.frames", qos: .userInitiated)
    // Touched only on `queue`.
    private var isRecording = false
    private var frames: [GrayImage] = []
    private var points: [FacePoints?] = []
    private var times: [Double] = []
    private var lastFace = false
    private var capped = false
    private var frameCount = 0
    private let finder = FaceFinder()
    /// The points of the last frame that was looked at; nil when left out.
    private var lastPoints: FacePoints?
    private var finish: ((Clip) -> Void)?
    // An aloud session (on `queue`): where the speech is cut, when it began,
    // and who gets each piece.
    private var cuts: SpeechCuts?
    private var talkStart = Double.nan
    private var onPiece: ((Clip) -> Void)?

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

    /// The camera goes on while another app is in front (the keyboard mode).
    @Published private(set) var keepsOn = false

    /// Asks iOS for that, or gives it up. False when this phone does not allow it.
    @MainActor func keepInBackground(_ on: Bool) async -> Bool {
        let ok: Bool = await withCheckedContinuation { done in
            queue.async {
                let allowed = on && self.session.isMultitaskingCameraAccessSupported
                if self.session.isMultitaskingCameraAccessEnabled != allowed {
                    // It counts from the session's next start.
                    let running = self.session.isRunning
                    if running { self.session.stopRunning() }
                    self.session.beginConfiguration()
                    self.session.isMultitaskingCameraAccessEnabled = allowed
                    self.session.commitConfiguration()
                    if running { self.session.startRunning() }
                }
                done.resume(returning: allowed)
            }
        }
        keepsOn = ok
        return ok
    }

    private func configure() {
        guard state != .running else { return }
        queue.async {
            // (The microphone may already be there: the aloud mode asks for it at once.)
            let hasCamera = self.session.inputs.contains { ($0 as? AVCaptureDeviceInput)?.device.hasMediaType(.video) == true }
            if !hasCamera {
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

    /// Turns the microphone on (the aloud mode, the whisper option), asking
    /// for it the first time.
    func enableAudio() {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: addMic()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { ok in
                DispatchQueue.main.async { ok ? self.addMic() : (self.mic = .denied) }
            }
        default: mic = .denied
        }
    }

    /// Set while the keyboard mode reads whispers: the recording screen, which
    /// turns the microphone off as it goes, then leaves it on.
    var keepsAudio = false

    /// Turns the microphone off: it is used only in the aloud mode and the
    /// whisper option.
    func disableAudio() {
        guard !keepsAudio else { return }
        if mic == .denied { mic = .off }
        queue.async {
            guard let input = self.micInput else { return }
            self.session.beginConfiguration()
            self.session.removeInput(input)
            self.session.removeOutput(self.audio.output)
            self.session.commitConfiguration()
            self.micInput = nil
            DispatchQueue.main.async { self.mic = .off }
        }
    }

    private func addMic() {
        queue.async {
            guard self.micInput == nil else { return }
            guard let device = AVCaptureDevice.default(for: .audio),
                  let input = try? AVCaptureDeviceInput(device: device)
            else {
                DispatchQueue.main.async { self.mic = .denied }
                return
            }
            self.session.beginConfiguration()
            let ok = self.session.canAddInput(input) && self.session.canAddOutput(self.audio.output)
            if ok {
                self.session.addInput(input)
                self.session.addOutput(self.audio.output)
                self.micInput = input
            }
            self.session.commitConfiguration()
            // iOS silences the clicks of the keyboard while a microphone is on.
            try? AVAudioSession.sharedInstance().setAllowHapticsAndSystemSoundsDuringRecording(true)
            DispatchQueue.main.async { self.mic = ok ? .on : .denied }
        }
    }

    /// Starts recording. With `pieces` (the aloud mode), the speech is cut at
    /// its pauses and each piece goes to `pieces` as soon as it ends, until
    /// stopTalking().
    func startRecording(pieces: ((Clip) -> Void)? = nil) {
        guard !recording else { return }
        recording = true
        audio.begin()
        queue.async {
            self.frames = []
            self.points = []
            self.times = []
            self.capped = false
            self.cuts = pieces == nil ? nil : SpeechCuts()
            self.onPiece = pieces
            self.talkStart = .nan
            self.isRecording = true
        }
    }

    /// Ends an aloud session: what was still being said becomes its last
    /// piece, handed over before `done`.
    func stopTalking(_ done: @escaping () -> Void) {
        queue.async {
            self.isRecording = false
            self.audio.flush()
            self.listen()
            if let last = self.cuts?.finish() { self.hand(last) }
            _ = self.audio.end()
            self.cuts = nil
            self.onPiece = nil
            self.frames = []
            self.points = []
            self.times = []
            DispatchQueue.main.async {
                self.recording = false
                done()
            }
        }
    }

    // MARK: an aloud session (on `queue`)

    private func talkFrame(_ gray: GrayImage, face: FacePoints?, at t: Double) {
        if talkStart.isNaN { talkStart = t }
        if t - talkStart > Self.maxTalkSeconds {
            if !capped {
                capped = true
                DispatchQueue.main.async { (self.windowStop ?? self.autoStop)?() }
            }
            return
        }
        frames.append(gray)
        points.append(face)
        times.append(t)
        listen()
        // Keep only what a piece may still need: the open one, or the last second.
        let keep = (cuts?.openSince ?? t - 1) - 0.1
        if let i = times.firstIndex(where: { $0 >= keep }), i > 0 {
            frames.removeFirst(i)
            points.removeFirst(i)
            times.removeFirst(i)
        }
        audio.drop(before: keep - 0.5)
    }

    /// Hears the sound so far, and hands over each piece that it closes.
    private func listen() {
        if let heard = audio.takeLevels() { cuts?.hear(heard.levels, from: heard.start) }
        for piece in cuts?.take() ?? [] { hand(piece) }
    }

    /// One piece's frames at 25 a second, and its sound.
    private func hand(_ piece: SpeechCuts.Piece) {
        guard let onPiece,
              let a = times.firstIndex(where: { $0 >= piece.start }),
              let b = times.lastIndex(where: { $0 <= piece.end }), b >= a
        else { return }
        let idx = Resample.indices(times: Array(times[a...b])).prefix(Encoder.maxFrames).map { $0 + a }
        guard idx.count >= Encoder.minFrames else { return }
        let clip = Clip(frames: idx.map { frames[$0] }, points: idx.map { points[$0] },
                        audio: audio.slice(from: piece.start, to: piece.end))
        DispatchQueue.main.async { onPiece(clip) }
    }

    /// What was recorded so far, at 25 frames a second, with the sound under
    /// it when the microphone is on (the whisper option): from the first
    /// frame's tick to the last one's end, as much as has come yet (the last
    /// fraction of a second may still be on its way). It starts over from here.
    private func takeClip() -> Clip {
        let idx = Resample.indices(times: times)
        defer {
            frames = []
            points = []
            times = []
        }
        var clip = Clip(frames: idx.map { frames[$0] }, points: idx.map { points[$0] })
        if micInput != nil, let start = times.first, let last = times.last {
            audio.flush()
            let heard = audio.sound(from: start, to: start + Double(idx.count) / 25)
            clip.audio = heard.samples
            clip.soundOffset = heard.offset
            // The next recording's sound starts after this one's last frame.
            audio.drop(before: last, levels: false)
        }
        return clip
    }

    /// Hands over the clip so far and goes on recording the next one at once.
    func nextRecording(_ done: @escaping (Clip) -> Void) {
        queue.async {
            guard self.isRecording, self.cuts == nil else { return }
            let clip = self.takeClip()
            self.capped = false
            DispatchQueue.main.async { done(clip) }
        }
    }

    /// Stops and hands over the clip.
    func stopRecording(_ done: @escaping (Clip) -> Void) {
        queue.async {
            self.isRecording = false
            let clip = self.takeClip()
            _ = self.audio.end()
            DispatchQueue.main.async {
                self.recording = false
                done(clip)
            }
        }
    }

    // MARK: frames (on `queue`)

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        mouthLock.withLock { frameAt = ProcessInfo.processInfo.systemUptime }
        guard isRecording || !resting, let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        frameCount += 1
        // Between recordings the face check only drives the indicator: every
        // third frame is enough and keeps the phone cooler. The mouth view
        // still gets every frame, from the latest points, so that it moves.
        let detect = frameCount % (isRecording ? finder.every : 3) == 0
        let live = showMouth && !showPoints
        guard detect || isRecording || (live && !recent.isEmpty) else { return }
        guard let raw = Self.gray(buffer) else { return }
        // The camera may hand frames over on their side; everything after
        // this (the face finder, the crops, the recording) gets them upright.
        let gray = raw.rotated(quarterTurns: turns)
        let t = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
        guard detect else {
            if live { updateMouthView(gray, detected: false, found: true, face: nil, time: t) }
            // Between two looks the face is about where it was.
            if isRecording { record(gray, face: lastPoints, at: t) }
            return
        }
        var found = finder.find(gray)
        if let f = found {
            let more = FaceRegions.uprightTurns(f.points)
            if more != 0 {
                // Turn the next frames too; this one's points are not to be trusted.
                turns = (turns + more) % 4
                found = nil
                recent.removeAll()
            }
        }
        if (found != nil) != lastFace {
            lastFace = found != nil
            let f = lastFace
            DispatchQueue.main.async { self.faceFound = f }
        }
        // A face lost for a while may come back at another size.
        if found != nil, t - lastSeen > 1 { steady.reset() }
        var face = found?.points
        if let f = found {
            lastSeen = t
            // Wrong proportions, or a sudden jump in size: left out.
            let plausible = f.shape.map {
                FaceRegions.mouthWidthsRange.contains($0.mouthWidths) && FaceRegions.dropRange.contains($0.drop)
            } ?? f.rough
            // A crop of the wrong size (the whole face, or part of the lips).
            let rightSize = f.scale.map { MouthCrop.mouthScaleRange.contains($0) } ?? f.rough
            let check: Check = !plausible ? .shape : !rightSize ? .scale : steady.accept(f.points, at: t) ? .kept : .jump
            if check != .kept { face = nil }
            leftOut.append(check)
            if leftOut.count > 30 { leftOut.removeFirst() }
            let shape = leftOut.filter { $0 == .shape }.count, scale = leftOut.filter { $0 == .scale }.count
            let jump = leftOut.filter { $0 == .jump }.count
            let share = Double(shape + scale + jump) / Double(leftOut.count)
            if abs(share - leftOutShareSeen) >= 0.05 || (share == 0) != (leftOutShareSeen == 0) || frameCount % 30 == 0 {
                leftOutShareSeen = share
                let why = share < 0.2 && !showPoints ? "" : String(
                    format: "צורה %d · גודל %d · קפיצה %d · %.2f / %.2f / %.2f · %dx%d ↻%d",
                    shape, scale, jump, f.shape?.mouthWidths ?? 0, f.shape?.drop ?? 0, f.scale ?? 0,
                    raw.width, raw.height, turns)
                DispatchQueue.main.async { self.leftOutShare = share; self.leftOutWhy = why }
            }
        }
        let ok = found != nil && leftOut.suffix(10).filter { $0 != .kept }.count <= 2
        if ok != lastOK {
            lastOK = ok
            DispatchQueue.main.async { self.faceOK = ok }
        }
        if showMouth {
            if showPoints {
                updatePointsView(gray, found: found, kept: face != nil)
            } else {
                updateMouthView(gray, detected: true, found: found != nil, face: face, time: t)
            }
        }
        lastPoints = face
        if isRecording { record(gray, face: face, at: t) }
    }

    /// Keeps a frame of what is being recorded.
    private func record(_ gray: GrayImage, face: FacePoints?, at t: Double) {
        if cuts != nil {
            talkFrame(gray, face: face, at: t)
            return
        }
        if let first = times.first, t - first > Self.maxSeconds {
            if !capped {
                capped = true
                DispatchQueue.main.async { (self.windowStop ?? self.autoStop)?() }
            }
            return
        }
        frames.append(gray)
        points.append(face)
        times.append(t)
    }

    /// The live mouth crop, on every frame: the points (found on every third
    /// frame, smoothed over the last quarter of a second, about as a
    /// recording is) place it, and the frame's own pixels fill it, so the
    /// lips move as they do. A left-out frame keeps the points before it.
    private func updateMouthView(_ gray: GrayImage, detected: Bool, found: Bool, face: FacePoints?, time: Double) {
        if detected {
            guard found else {
                recent.removeAll()
                // The window shows what the camera sees then, as a mirror
                // does, for the person to find their place in it.
                let window = mouthLock.withLock { forWindow }
                let whole = window ? Self.grayCGImage(gray.pixels, width: gray.width, height: gray.height) : nil
                let image = whole.map { UIImage(cgImage: $0, scale: 1, orientation: .upMirrored) }, note = window ? finder.note : ""
                // Hardly any light in it, looking at one pixel in 101.
                let some = stride(from: 0, to: gray.pixels.count, by: 101).map { Int(gray.pixels[$0]) }
                let dark = window && some.reduce(0, +) < 4 * some.count
                DispatchQueue.main.async {
                    guard self.showMouth || image == nil else { return }
                    self.noFaceNote = note
                    self.black = dark
                    self.mouthView = image
                }
                return
            }
            if let face { recent.append((time, face)) }
            recent.removeAll { time - $0.0 > 0.25 }
        }
        guard !recent.isEmpty,
              let pixels = MouthCrop.liveView(gray, recent: recent.map(\.1)),
              let image = Self.grayImage(pixels, side: MouthCrop.inner) else { return }
        DispatchQueue.main.async { if self.showMouth { self.mouthView = image } }
    }

    /// The whole frame with the face finder's outlines (yellow), its box
    /// (blue), the four points (red: right eye, blue: left eye, green: nose,
    /// purple: mouth) and the square cut out for the model (green when the
    /// frame is kept, red when it is left out).
    private func updatePointsView(_ gray: GrayImage, found: FaceFinder.Found?, kept: Bool) {
        guard let frame = Self.grayImage(gray.pixels, width: gray.width, height: gray.height) else { return }
        let size = CGSize(width: gray.width, height: gray.height)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let image = UIGraphicsImageRenderer(size: size, format: format).image { ctx in
            frame.draw(in: CGRect(origin: .zero, size: size))
            guard let f = found else { return }
            let c = ctx.cgContext
            func pt(_ p: SIMD2<Float>) -> CGPoint { CGPoint(x: CGFloat(p.x), y: CGFloat(p.y)) }
            c.setLineWidth(2)
            c.setStrokeColor(UIColor.cyan.cgColor)
            c.stroke(f.box)
            UIColor.yellow.setFill()
            for p in f.outlines.joined() { c.fillEllipse(in: CGRect(x: CGFloat(p.x) - 2, y: CGFloat(p.y) - 2, width: 4, height: 4)) }
            for (p, color) in zip(f.points, [UIColor.red, .blue, .green, .magenta]) {
                color.setFill()
                c.fillEllipse(in: CGRect(x: CGFloat(p.x) - 6, y: CGFloat(p.y) - 6, width: 12, height: 12))
            }
            if let corners = MouthCrop.cropCorners(f.points) {
                c.setStrokeColor((kept ? UIColor.green : UIColor.red).cgColor)
                c.setLineWidth(3)
                c.addLines(between: corners.map(pt))
                c.closePath()
                c.strokePath()
            }
        }
        DispatchQueue.main.async { if self.showMouth { self.mouthView = image } }
    }

    static func grayImage(_ pixels: [UInt8], side: Int) -> UIImage? {
        grayImage(pixels, width: side, height: side)
    }

    static func grayImage(_ pixels: [UInt8], width: Int, height: Int) -> UIImage? {
        grayCGImage(pixels, width: width, height: height).map { UIImage(cgImage: $0) }
    }

    static func grayCGImage(_ pixels: [UInt8], width: Int, height: Int) -> CGImage? {
        guard pixels.count == width * height,
              let provider = CGDataProvider(data: Data(pixels) as CFData),
              let cg = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: width,
                               space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0),
                               provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        return cg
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

    func updateUIView(_ uiView: View, context: Context) {
        // Put the session back if a picture that went away took it.
        if uiView.preview.session !== session { uiView.preview.session = session }
    }

    /// One picture at a time: a session feeds a single preview reliably.
    static func dismantleUIView(_ uiView: View, coordinator: ()) {
        uiView.preview.session = nil
    }
}
