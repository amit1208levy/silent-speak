// lipbench: the learning curve of LipKit on saved encoder features, to compare
// with the Python numbers and to time training on a machine.
//
//   lipbench FEATURES.safetensors [--seconds 300] N [N ...]
//
// The file holds one float16 array per clip and two metadata entries:
// "order" (JSON list of clip names, the first 195 are the test set) and
// "texts" (JSON object, clip name -> sentence).
import Foundation
import LipKit
import MLX

/// Print a line at once, even when the output goes to a file.
func say(_ items: Any...) {
    FileHandle.standardOutput.write(Data((items.map { "\($0)" }.joined(separator: " ") + "\n").utf8))
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

@main
struct LipBench {
    static func main() throws {
        var args = Array(CommandLine.arguments.dropFirst())
        guard !args.isEmpty else { fail("usage: lipbench FEATURES.safetensors [--seconds S] N [N ...]") }
        let path = args.removeFirst()
        var seconds = 300.0
        if let i = args.firstIndex(of: "--seconds"), i + 1 < args.count {
            seconds = Double(args[i + 1]) ?? seconds
            args.removeSubrange(i...(i + 1))
        }
        let sizes = args.compactMap(Int.init)

        let (arrays, meta) = try loadArraysAndMetadata(url: URL(fileURLWithPath: path))
        let order = try JSONDecoder().decode([String].self, from: Data(meta["order"]!.utf8))
        let texts = try JSONDecoder().decode([String: String].self, from: Data(meta["texts"]!.utf8))
        func sample(_ name: String) -> Sample? {
            guard let a = arrays[name], let text = texts[name] else { return nil }
            let f = a.asType(.float32)
            return Sample(features: Features(frames: f.dim(0), width: f.dim(1), values: f.asArray(Float.self)), text: text)
        }
        let test = order.prefix(195).compactMap(sample)
        let pool = Array(order.dropFirst(195))
        let vocab = PersonalModel.buildVocab(texts.values)
        let candidates = Array(texts.values)
        say("device:", Device.defaultDevice(), "| test clips:", test.count, "| vocab:", vocab.count)

        var last: PersonalModel?
        for n in sizes {
            let names = Array(pool.prefix(n))
            let dev = n >= 100 ? names.filter(Split.isDev) : []
            let train = names.filter { !dev.contains($0) }.compactMap(sample)
            let (model, info) = Trainer.fit(train: train, dev: dev.compactMap(sample), vocab: vocab, maxSeconds: seconds)
            let r = model.evaluate(test, candidates: candidates)!
            let line = String(format: "N=%4d (train %d, dev %d) | test CER %.1f%% WER %.1f%% | right sentence %.1f%% | %d/%d epochs, %d steps, %.0fs (%.0f ms/step)",
                              n, train.count, dev.count, 100 * r.cer, 100 * r.wer, 100 * (r.sentenceAccuracy ?? 0),
                              info.epochs, info.plannedEpochs, info.steps, info.seconds, 1000 * info.seconds / Double(max(info.steps, 1)))
            say(line)
            last = model
        }
        if let last {
            for s in test.prefix(3) { say("  truth:", s.text, "| read:", last.read(s.features)) }
        }
    }
}
