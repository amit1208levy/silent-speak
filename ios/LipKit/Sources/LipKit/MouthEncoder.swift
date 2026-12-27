import Foundation
import MLX

/// The lip encoder: a clip's mouth crops in, 768 numbers per frame out. Every
/// recording is learned from by them, in both languages, and English is read
/// from them (StockModel). It is Auto-AVSR's visual encoder, which its authors
/// trained to read English; the file is made by ios/tools/lip_files.py.
public final class MouthEncoder: @unchecked Sendable {
    public enum Failure: Error { case missing, tooShort, tooLong, badOutput }

    public static let minFrames = 8, maxFrames = 500

    private let network: VisualEncoder
    /// False on a device whose GPU did not pass the file's check.
    let gpu: Bool

    /// Throws when the file is not a whole lip encoder, when this device does
    /// not compute with it what PyTorch did, or when iOS refuses the work (the
    /// app left the screen).
    public init(_ file: URL, type: DType = .float16) throws {
        let file = try Tensors(Data(contentsOf: file, options: .alwaysMapped))
        guard file.notes["kind"] == "silent speak lip encoder", file.notes["format"] == "1" else { throw ModelError.badFile }
        let network = try VisualEncoder(Weights(own: file, published: file, type: type))
        let side = MouthCrop.size * MouthCrop.size, mouth = try file.bytes("check.mouth"), frames = mouth.count / side
        let right = try file.array("check.features", [frames, network.width]).asArray(Float.self)
        gpu = try Compute.check {
            let mine = try Self.run(network, (0..<frames).map { [UInt8](mouth[$0 * side ..< ($0 + 1) * side]) })
            return Self.difference(mine, right, network.width) < Self.tolerance
        }
        self.network = network
    }

    /// The largest difference allowed in the check, as a share of the size of
    /// what a frame should give. English reads the same with twice as much
    /// (noise put in the numbers of eight clips); 16 bits make 0.03 at most.
    static let tolerance: Float = 0.2

    /// How far a frame's numbers are from the right ones, at most.
    static func difference(_ a: [Float], _ b: [Float], _ width: Int) -> Float {
        guard a.count == b.count, a.allSatisfy(\.isFinite) else { return .infinity }
        return stride(from: 0, to: b.count, by: width).map { at in
            var off: Float = 0, size: Float = 0
            for i in at ..< at + width {
                off += (a[i] - b[i]) * (a[i] - b[i])
                size += b[i] * b[i]
            }
            return (off / size).squareRoot()
        }.max() ?? .infinity
    }

    /// Crops (96x96 each, from MouthCrop) to features (frames x 768). Throws
    /// when the device refuses the work (the app left the screen).
    public func features(_ crops: [[UInt8]]) throws -> Features {
        guard crops.count >= Self.minFrames else { throw Failure.tooShort }
        guard crops.count <= Self.maxFrames else { throw Failure.tooLong }
        let values = try Compute.run(gpu: gpu) { try Self.run(network, crops) }
        guard values.allSatisfy(\.isFinite) else { throw Failure.badOutput }
        return Features(frames: crops.count, width: network.width, values: values)
    }

    private static func run(_ network: VisualEncoder, _ crops: [[UInt8]]) throws -> [Float] {
        let x = try network(crops)
        return try piece { x.asType(.float32) }.asArray(Float.self)
    }
}
