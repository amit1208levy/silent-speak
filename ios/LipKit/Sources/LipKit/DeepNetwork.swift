// The deep reader's network: ViSpeR's visual encoder, tuned to one person's
// lips on a computer, writing the sounds it sees. The same as SoundNet in
// silentspeak/deep.py; the files are made by silentspeak/phone.py.
import Foundation
import MLX
import MLXNN

final class DeepNetwork {
    /// Outputs of the network: the CTC blank, then a space and the sounds.
    let outputs: Int
    /// How many times it writes an output per video frame.
    let steps: Int

    private let encoder: VisualEncoder
    private let norm: Norm
    private let out: Dense

    /// - encoder: the published encoder's big matrices and image layers.
    /// - person: what training changed in them, and all the small weights.
    init(person: Tensors, encoder: Tensors, type: DType) throws {
        guard let steps = Int(person.notes["steps"] ?? ""), (1...8).contains(steps),
              let wide = person.shape("head.out.weight")?.first, wide % steps == 0
        else { throw ModelError.badFile }
        self.steps = steps
        outputs = wide / steps
        let w = Weights(own: person, published: encoder, type: type)
        self.encoder = try VisualEncoder(w)
        norm = try w.norm("head.norm", self.encoder.width, eps: 1e-5)
        out = try w.dense("head.out", wide, self.encoder.width)
    }

    /// The log-probability of every output at every step (`steps` per frame),
    /// row by row, for a clip's mouth crops (96x96, 25 a second).
    func logProbs(_ crops: [[UInt8]]) throws -> [Float] {
        let x = try encoder(crops)
        return try piece {
            logSoftmax(out(norm(x)).asType(.float32).reshaped(crops.count * steps, outputs), axis: -1)
        }.asArray(Float.self)
    }
}
