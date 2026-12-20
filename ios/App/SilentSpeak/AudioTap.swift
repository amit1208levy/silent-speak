import AVFoundation

/// The microphone, only in the aloud mode and only while recording: 16 kHz
/// mono samples for the transcriber. Nothing is written anywhere; the
/// samples are dropped once transcribed.
final class AudioTap: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate {
    static let rate = 16_000.0

    let output = AVCaptureAudioDataOutput()
    private let queue = DispatchQueue(label: "camera.audio", qos: .userInitiated)
    private let lock = NSLock()
    private var on = false
    private var samples: [Float] = []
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
            on = true
        }
    }

    /// Stops and hands over what was heard since begin().
    func end() -> [Float] {
        queue.sync {}   // the sound already captured
        return lock.withLock {
            on = false
            defer { samples = [] }
            return samples
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard lock.withLock({ on }),
              let desc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(desc)
        else { return }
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
        lock.withLock { if on { samples += heard } }
    }
}
