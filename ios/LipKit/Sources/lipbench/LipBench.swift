// lipbench: the learning curve of LipKit on saved encoder features, to compare
// with the Python numbers and to time training on a machine.
//
//   lipbench FEATURES.safetensors [--seconds 300] N [N ...]
//   lipbench FEATURES.safetensors [--seconds 300] --continue A B [--lr 1e-3] [--steps 600]
//
// --continue: train on the first A clips from scratch, then on the first B
// (A included) both from scratch and continuing from the first model, and
// once more continuing on the same B (a second training without new clips).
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
        func option(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
            defer { args.removeSubrange(i...(i + 1)) }
            return args[i + 1]
        }
        var settings = ContinueSettings()
        if let v = option("--lr").flatMap(Float.init) { settings.maxLR = v }
        if let v = option("--steps").flatMap(Int.init) { settings.steps = v }
        let continueMode = args.contains("--continue")
        args.removeAll { $0 == "--continue" }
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

        func split(_ n: Int) -> ([Sample], [Sample]) {
            let names = Array(pool.prefix(n))
            let dev = n >= 50 ? names.filter(Split.isDev) : []
            return (names.filter { !dev.contains($0) }.compactMap(sample), dev.compactMap(sample))
        }
        func report(_ label: String, _ model: PersonalModel, _ info: TrainInfo) {
            let r = model.evaluate(test, candidates: candidates)!
            say(String(format: "%@ | test CER %.1f%% WER %.1f%% | right sentence %.1f%% | %d epochs, %d steps, %.0fs | kept previous: %@",
                       label, 100 * r.cer, 100 * r.wer, 100 * (r.sentenceAccuracy ?? 0), info.epochs, info.steps,
                       info.seconds, (info.keptPrevious ?? false) ? "yes" : "no"))
        }
        if continueMode {
            guard sizes.count == 2 else { fail("--continue needs A and B") }
            say("continue settings: lr", settings.maxLR, "steps", settings.steps, "| budget", seconds, "s")
            let (trainA, devA) = split(sizes[0])
            let (first, i1) = Trainer.fit(train: trainA, dev: devA, vocab: vocab, maxSeconds: seconds)
            report("scratch  N=\(sizes[0])", first, i1)
            let (trainB, devB) = split(sizes[1])
            let (scratch, i2) = Trainer.fit(train: trainB, dev: devB, vocab: vocab, maxSeconds: seconds)
            report("scratch  N=\(sizes[1])", scratch, i2)
            let (cont, i3) = Trainer.fit(train: trainB, dev: devB, vocab: vocab, maxSeconds: seconds,
                                         from: first, continuing: settings)
            report("continue N=\(sizes[0])->\(sizes[1])", cont, i3)
            let (again, i4) = Trainer.fit(train: trainB, dev: devB, vocab: vocab, maxSeconds: seconds,
                                          seed: 1, from: cont, continuing: settings)
            report("again    N=\(sizes[1]) (no new clips)", again, i4)
            return
        }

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
