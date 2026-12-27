// A whisper's sound beside the lips. A transcriber writes what it heard; the
// lips say whether it was this person who said it, and whether it was a
// sentence that they know.
import Foundation

/// The sound is far surer than the lips for a sentence of any words, and the
/// lips are far surer for one they know. Chosen on recordings that the lips'
/// model never saw, with a made-up voice turned into whispers.
enum Ear {
    /// How well the lips must fit what was heard: log P of its sounds, a
    /// sound, against the ones the network writes by itself. It keeps 99% of
    /// what was right, and lets in 1 in 1000 of other sentences.
    static let fits = -3.0
    /// How far a known sentence may be from what was heard, as a share of the
    /// longer one's sounds: when the lips alone are sure of it, and when not.
    static let nearSure = 0.35, near = 0.25
    /// Such a sentence must fit the lips better than what was heard by this
    /// much (log P): else one that differs by a word would take the place of
    /// what was heard right.
    static let better = 3.0

    /// - line: the sounds of `text`, as the network's outputs.
    /// - sure: the known sentence that the lips alone are sure of.
    static func check(_ text: String, _ line: [Int], _ logProbs: [Float], outputs: Int, itself: [Int], sure: String?,
                      sentences: [(text: String, line: [Int])]) -> DeepReader.Heard {
        let no = DeepReader.Heard(text: text, fits: false, known: nil)
        guard !line.isEmpty, !itself.isEmpty, line.count < logProbs.count / outputs else { return no }
        let p = logProbs.map { exp(Double($0)) }
        let against = Fit.unlikely(p, outputs: outputs, line)
        guard against.isFinite, (Fit.unlikely(p, outputs: outputs, itself) - against) / Double(line.count) >= fits else { return no }
        var best: (text: String, against: Double)?
        for (sentence, its) in sentences {
            let longer = max(its.count, line.count)
            let allowed = Int(Double(longer) * (sentence == sure ? nearSure : near))
            guard !its.isEmpty, its.count < logProbs.count / outputs, abs(its.count - line.count) <= allowed,
                  TextNorm.edits(its, line) <= allowed else { continue }
            if sentence == sure { return DeepReader.Heard(text: text, fits: true, known: sentence) }
            let fit = Fit.unlikely(p, outputs: outputs, its)
            if fit < best?.against ?? .infinity { best = (sentence, fit) }
        }
        if let best, against - best.against >= better { return DeepReader.Heard(text: text, fits: true, known: best.text) }
        // Or it is one of them, but for its commas.
        return DeepReader.Heard(text: text, fits: true, known: sentences.first { TextNorm.normalize($0.text) == TextNorm.normalize(text) }?.text)
    }
}
