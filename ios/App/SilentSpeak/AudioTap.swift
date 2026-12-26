import AVFoundation
import LipKit

/// The microphone, only in the aloud mode and the whisper option, and only
/// while recording: 16 kHz mono samples on the capture clock, for the
/// transcriber (with how loud each fiftieth of a second was, to cut the
/// speech at its pauses) or for a whispered recording's sound (Hush). Nothing
/// is written anywhere here; the samples are dropped once handed over.
final class AudioTap: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate {
    static let rate = 16_000.0
    /// Samples in one loudness window.
    static let window = Int(rate * SpeechCuts.window)

    let output = AVCaptureAudioDataOutput()
    private let queue = DispatchQueue(label: "camera.audio", qos: .userInitiated)
    private let lock = NSLock()
    // Under `lock`.
    private var on = false
    private var samples: [Float] = []
    /// The number of samples dropped from the front (the first kept one's index).
    private var first = 0
    /// Capture time of sample 0.
    private var origin: Double?
    /// Samples whose loudness was handed over.
    private var measured = 0
    // Touched only on `queue`.
    private var converter: AVAudioConverter?
    private var inFormat: AVAudioFormat?
    private let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: AudioTap.rate,
                                          channels: 1, interleaved: false)!

    override init() {
        super.init()
        output.setSampleBufferDelegate(self, queue: queue)
    }

    func begin() {
        lock.withLock {
            samples = []
            first = 0
            origin = nil
            measured = 0
            on = true
        }
    }

    /// Waits for the sound already captured.
    func flush() { queue.sync {} }

    /// Stops and hands over what was kept since begin().
    func end() -> [Float] {
        flush()
        return lock.withLock {
            on = false
            defer { samples = [] }
            return samples
        }
    }

    /// The loudness (RMS) of each window heard since the last call, and the
    /// capture time where the first begins.
    func takeLevels() -> (start: Double, levels: [Float])? {
        lock.withLock {
            guard let origin else { return nil }
            let w = Self.window
            let n = (first + samples.count - measured) / w
            guard n > 0 else { return nil }
            var levels: [Float] = []
            levels.reserveCapacity(n)
            for k in 0..<n {
                let a = measured + k * w - first
                var sum: Float = 0
                for i in a..<(a + w) { sum += samples[i] * samples[i] }
                levels.append((sum / Float(w)).squareRoot())
            }
            let start = origin + Double(measured) / Self.rate
            measured += n * w
            return (start, levels)
        }
    }

    /// The sound between two capture times (as much of it as was kept).
    func slice(from start: Double, to end: Double) -> [Float] {
        lock.withLock {
            guard let origin else { return [] }
            let a = max(first, Int(((start - origin) * Self.rate).rounded()))
            let b = min(first + samples.count, Int(((end - origin) * Self.rate).rounded()))
            guard b > a else { return [] }
            return Array(samples[(a - first)..<(b - first)])
        }
    }

    /// The sound under a clip, from `start` (its first frame's time) to `end`,
    /// as much of it as was kept, and how long after `start` it begins (when
    /// the microphone started late).
    func sound(from start: Double, to end: Double) -> (samples: [Float], offset: Double) {
        lock.withLock {
            guard let origin else { return ([], 0) }
            let want = Int(((start - origin) * Self.rate).rounded())
            let a = max(first, want)
            let b = min(first + samples.count, Int(((end - origin) * Self.rate).rounded()))
            guard b > a else { return ([], 0) }
            return (Array(samples[(a - first)..<(b - first)]), Double(a - want) / Self.rate)
        }
    }

    /// Forgets the sound before a capture time; while the speech is cut at
    /// its pauses (`levels`), never what was not yet measured.
    func drop(before t: Double, levels: Bool = true) {
        lock.withLock {
            guard let origin else { return }
            var a = min(Int((t - origin) * Self.rate), first + samples.count)
            if levels { a = min(a, measured) }
            guard a > first else { return }
            samples.removeFirst(a - first)
            first = a
            measured = max(measured, a)
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard lock.withLock({ on }),
              let desc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(desc)
        else { return }
        let at = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
        let count = AVAudioFrameCount(CMSampleBufferGetNumSamples(sampleBuffer))
        var description = asbd.pointee
        guard count > 0,
              let format = AVAudioFormat(streamDescription: &description),
              let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count)
        else { return }
        pcm.frameLength = count
        guard CMSampleBufferCopyPCMDataIntoAudioBufferList(sampleBuffer, at: 0, frameCount: Int32(count),
                                                          into: pcm.mutableAudioBufferList) == noErr
        else { return }
        if converter == nil || inFormat != format {
            converter = AVAudioConverter(from: format, to: outFormat)
            inFormat = format
        }
        let capacity = AVAudioFrameCount(Double(count) * Self.rate / format.sampleRate) + 64
        guard let converter, let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else { return }
        var given = false
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if given {
                status.pointee = .noDataNow
                return nil
            }
            given = true
            status.pointee = .haveData
            return pcm
        }
        guard error == nil, let channel = out.floatChannelData else { return }
        let heard = Array(UnsafeBufferPointer(start: channel[0], count: Int(out.frameLength)))
        lock.withLock {
            guard on else { return }
            if origin == nil { origin = at }
            // Sound lost on the way (rare): silence in its place, so that the
            // samples stay on the capture clock.
            if let origin, at.isFinite {
                let gap = Int(((at - origin) * Self.rate).rounded()) - (first + samples.count)
                if gap > Int(Self.rate / 20) { samples += [Float](repeating: 0, count: gap) }
            }
            samples += heard
        }
    }
}
