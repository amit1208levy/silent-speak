import Combine
import Foundation
import LipKit
import MLX
import os
import UIKit

/// The user's recordings, their model and its scores; the same rules as the
/// Python coach (silentspeak/coach.py): about 15% of the sentences are kept
/// for testing only, the model is never trained on them, and the score that
/// counts is the one on those test recordings.
@MainActor
final class Coach: ObservableObject {
    struct Entry: Codable, Identifiable, Equatable {
        let id: String
        let text: String
        let date: Date
        let frames: Int
        /// Worked out once: it is asked of thousands of recordings at a time.
        let isTest: Bool

        init(id: String, text: String, date: Date, frames: Int) {
            (self.id, self.text, self.date, self.frames) = (id, text, date, frames)
            isTest = Split.isTestSentence(text)
        }

        private enum CodingKeys: String, CodingKey { case id, text, date, frames }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.init(id: try c.decode(String.self, forKey: .id), text: try c.decode(String.self, forKey: .text),
                      date: try c.decode(Date.self, forKey: .date), frames: try c.decode(Int.self, forKey: .frames))
        }
    }

    struct Metrics: Codable, Identifiable {
        var id: String { "\(version)-\(date.timeIntervalSince1970)" }
        let version: Int
        let date: Date
        let trainCount: Int
        let trainMinutes: Double
        var test: Evaluation?
        let dev: Evaluation?
        let info: TrainInfo
        /// Which test recordings `test` was measured on (see testSet()); nil
        /// before this was kept.
        var testSet: String? = nil
    }

    /// The person's own verdict on one reading in the test tab: they said
    /// whatever they chose, saw what the model read, and marked it right or
    /// wrong. Only the verdict and the model's version are kept, not the clip.
    struct Judgment: Codable, Equatable {
        let date: Date
        let version: Int
        let right: Bool
        /// A model from the computer (DeepModels) or the ready reader
        /// (stockReader), which have no version here.
        var model: String? = nil
        /// It was read from a whisper's sound too. Counted apart: that says
        /// nothing of how the lips alone are read.
        var whisper: Bool? = nil
    }

    struct Reading: Equatable {
        /// What the model saw: letters, or sounds in Latin letters.
        let text: String
        var sounds = false
        /// Free reading: the best sentence of real Hebrew words (nil while
        /// the dictionary is not ready).
        var free: String? = nil
        let closest: [Ranked]
        /// For test recordings: whether the closest sentence was the right one.
        let right: Bool?
        /// A model from the computer also knows whether the closest sentence
        /// is surely what was said.
        var sure: Bool? = nil
        /// English: what the ready reader (StockModel) read, with no training.
        var stock: String? = nil
        /// False when there is no personal model yet: only the ready reader read.
        var personal = true
        /// When it was whispered: what its sound gave.
        var whisper: Whispered? = nil

        /// What this says was said: the text that the person marks.
        var answer: String { whisper?.said ?? lipsAnswer }
        /// The same by the lips alone.
        var lipsAnswer: String {
            let known = closest.first?.text
            if sure == true, let known { return known }
            if let free, !free.isEmpty { return free }
            return known ?? stock ?? ""
        }
        /// All of it, the likeliest first, for the keyboard to type and offer.
        var texts: [String] { [answer, free ?? "", stock ?? ""] + closest.map(\.text) }
    }

    /// What the sound of a clip of the test mode gave, beside the lips.
    struct Whispered: Equatable {
        /// What Hush heard; no measures when there was too little sound.
        let sound: Heard
        /// What the transcriber wrote, checked against the lips; nil when it
        /// was not asked, wrote nothing, or failed.
        var text: DeepReader.Heard? = nil
        var failed = false
        /// What was said, by the sound and the lips; nil: the lips alone count.
        var said: String? { text?.said }
    }

    enum Failure: Error { case noFace, leftOut, tooShort, noEncoder }

    /// The share of a recording's frames whose face must be kept for it to
    /// be saved: a crop guessed for most of the frames is not worth training on.
    nonisolated static let minKept = 0.75

    /// The most sentences of their own a person can add.
    nonisolated static let mostPhrases = 2000

    static let minToTrain = 20
    static let trainEvery = 20

    /// The language this coach's recordings and model are in; each language
    /// has its own (see Coaches).
    let language: Language
    let bank: SentenceBank
    /// Words and how often each is said (he_words.txt, en_words.txt), for free reading.
    private let corpus: [(String, Int)]
    /// How words sound (he_sounds.txt, en_sounds.txt): models learn sounds,
    /// not letters, when it is there.
    let pronouncer: Pronouncer?
    /// The dictionary and word model for the current model's letters and
    /// sentences; rebuilt in the background when either changes.
    private var words: WordModel?
    private var wordsKey = ""
    private var wordsTask: Task<Void, Never>?
    private var wordsSoon: Task<Void, Never>?
    @Published private(set) var entries: [Entry] = [] {
        didSet {
            // Usually one more at the end: the others are not counted again.
            if entries.count == oldValue.count + 1, entries.dropLast() == oldValue[...], let new = entries.last {
                if !new.isTest { shownPairs.add(new.text) }
            } else {
                shownPairs = Coverage(texts: trainEntries.map(\.text))
            }
        }
    }
    /// The letter pairs in the training recordings.
    private var shownPairs = Coverage()
    private lazy var bankPairs = Set(bank.train.flatMap(Coverage.pairs))
    @Published private(set) var metrics: [Metrics] = []
    @Published private(set) var judgments: [Judgment] = []
    /// Sentences of the person's own for the models to recognise, besides the
    /// bank's and the recorded ones: typed in, or said in the test mode and
    /// taught there (teach). The newest first.
    @Published private(set) var phrases: [String] = []
    @Published private(set) var model: PersonalModel? { didSet { listVersions() } }
    /// An older version of it, while the person has that one read (choose).
    @Published private var older: PersonalModel?
    /// The older versions whose model is kept, the newest first.
    @Published private(set) var olderVersions: [Int] = []
    /// English: the ready reader reads, not the model trained here.
    @Published private var readyReads = true
    @Published private(set) var training = false
    @Published private(set) var progress = 0.0
    @Published private(set) var status = ""
    @Published private(set) var storageFailed = false
    /// Whether each new recording also keeps its mouth crops (Mouths), to
    /// take to a computer later.
    @Published var keepMouths = UserDefaults.standard.object(forKey: "keepMouths") as? Bool ?? true {
        didSet { UserDefaults.standard.set(keepMouths, forKey: "keepMouths") }
    }
    /// Recordings whose mouth crops are kept, and their size.
    @Published private(set) var mouths: (count: Int, bytes: Int64) = (0, 0)
    /// Whispered recordings whose sound is kept (Sounds), and its size.
    @Published private(set) var sounds: (count: Int, bytes: Int64) = (0, 0)
    /// How many recordings the export being made has gone through.
    @Published private(set) var exported = 0

    /// Models from the computer (Hebrew only). What changes in them is a
    /// change here, for the screens.
    private(set) var deep: DeepModels?
    private var deepChanges: AnyCancellable?

    private var vault: Vault?
    /// Recordings that have only their mouth crops yet: every one starts so,
    /// and the lip encoder reads it when it is in memory (encodeWaiting).
    private var waiting: [Entry] = [] {
        didSet { if preparing { status = "מכין את ההקלטות לאימון: נשארו \(waiting.count)…" } }
    }
    private var encoding: Task<Void, Never>?
    /// Those that it could not read, to try again before a training.
    private var unread: [Entry] = []
    /// A training waits for it.
    private var preparing = false
    private var encoderTask: Task<Encoder, Error>?
    /// English's ready reader, in memory while the test mode uses it.
    private var stockTask: Task<StockModel, Error>?
    @Published private(set) var stockState = DeepModels.State.idle
    /// Whether this language reads with no personal model (English only).
    var hasStock: Bool { language == .english && StockModel.isBundled }
    /// The reading model loads once per launch, in a few seconds.
    @Published private(set) var encoderReady = false
    @Published private(set) var encoderFailed = false
    /// A model waits until iOS has memory for it. The screen says so: the
    /// person could not tell that from a model that does not load.
    @Published private(set) var waitsForMemory = false
    private let stopFlag = Flag()
    /// Set while the app is not in front: training then runs on the CPU.
    private let away = Flag()
    /// Keeps training going when the app goes to the background (iOS 26).
    private var background: AnyObject?
    /// iOS refused GPU work in the background; the GPU's kept error is
    /// cleared when the app is next in front.
    private var gpuNeedsClearing = false
    /// False when iOS would not let the current training go on in the background.
    @Published private(set) var canFinishInBackground = true

    init(language: Language = .hebrew) {
        self.language = language
        let code = language.rawValue
        func resource(_ name: String) -> String {
            Bundle.main.url(forResource: name, withExtension: "txt")
                .flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? ""
        }
        bank = SentenceBank(text: resource(code))
        corpus = WordModel.corpus(text: resource("\(code)_words"))
        let sounds = Pronouncer(text: resource("\(code)_sounds"), language: language)
        pronouncer = sounds.isEmpty ? nil : sounds
        _ = Self.faceCheckSince
        Mouths.clearExports()
        do {
            // Hebrew keeps the folder it had before there was English.
            vault = try Vault(folder: language == .hebrew ? "vault" : "vault-\(code)")
            load()
            refreshMouths()
            refreshWords()
            openDeep()
        } catch {
            storageFailed = true
        }
    }

    private func openDeep() {
        deep = nil
        guard language == .hebrew, DeepModels.isBundled, let vault, let pronouncer else { return }
        let models = DeepModels(vault: vault, pronouncer: pronouncer) { [weak self] in
            guard let self else { return }
            Task { await self.gpuRefused() }
        }
        deepChanges = models.objectWillChange.sink { [weak self] in self?.objectWillChange.send() }
        deep = models
    }

    var trainEntries: [Entry] { entries.filter { !$0.isTest } }
    var testEntries: [Entry] { entries.filter(\.isTest) }
    var newSinceTraining: Int {
        guard let last = metrics.last else { return trainEntries.count }
        return max(0, trainEntries.count - last.trainCount)
    }
    var canRecord: Bool { Encoder.isBundled && vault != nil }

    // MARK: prompts

    /// The next sentence to record, of the right kind: the person's own that
    /// were never recorded come first, in their order (they may be a text to
    /// read), each after the one just said or skipped; then one of the
    /// least-recorded of all. For training, of those the one that adds the
    /// most letter pairs the recordings do not show yet (see Coverage).
    func prompt(test: Bool, skip: String = "") -> String {
        let own = phrases.filter { Split.isTestSentence($0) == test && $0 != skip }
        var counts = queued
        for e in entries where e.isTest == test { counts[e.text, default: 0] += 1 }
        if let first = own.first(where: { counts[$0] == nil }) {
            let after = phrases.drop { $0 != skip }
            return after.first { $0 != skip && counts[$0] == nil && Split.isTestSentence($0) == test } ?? first
        }
        let pool = own + (test ? bank.test : bank.train).filter { $0 != skip }
        var rng = SystemRandomNumberGenerator()
        return (test ? Coverage() : shownPairs).pick(pool, recorded: counts, best: test ? pool.count : 5, using: &rng) ?? ""
    }

    /// Letter pairs in the training sentences: how many the training
    /// recordings show, out of all.
    var pairCoverage: (covered: Int, total: Int) { (shownPairs.covered(bankPairs), bankPairs.count) }

    /// What reading chooses from: the bank, the sentences the person added
    /// and their own training sentences, one of each; never the text of a test
    /// recording that is in neither of the first two.
    var candidates: [String] {
        var seen = Set<String>()
        return (bank.all + phrases + trainEntries.map(\.text)).filter { seen.insert(TextNorm.normalize($0)).inserted }
    }

    // MARK: the person's own sentences

    /// Adds sentences, one a line; a long line, as a pasted text has, is cut
    /// into its sentences. Returns how many were new, and those that the
    /// models cannot read as they are (see textProblem).
    @discardableResult
    func addPhrases(_ text: String) -> (added: Int, refused: [String]) {
        let lines = SentenceBank(text: SentenceBank.sentences(in: text).joined(separator: "\n")).all
        let known = Set((bank.all + phrases).map(TextNorm.normalize))
        let good = lines.filter { Self.textProblem($0, language: language) == nil }
        let new = good.filter { !known.contains(TextNorm.normalize($0)) }
        if !new.isEmpty {
            phrases = Array((new + phrases).prefix(Self.mostPhrases))
            try? savePhrases()
            refreshWords()
        }
        return (new.count, lines.filter { Self.textProblem($0, language: language) != nil })
    }

    func deletePhrase(_ text: String) {
        let gone = TextNorm.normalize(text)
        phrases.removeAll { TextNorm.normalize($0) == gone }
        try? savePhrases()
        refreshWords()
    }

    // MARK: recording

    /// The lip encoder, loaded once. What waits for it is read then.
    @discardableResult
    func loadEncoder() async throws -> Encoder { try await encoder(from: startEncoder()) }

    /// The same when nobody waits for it: it starts before this returns.
    private func wantEncoder() {
        let task = startEncoder()
        Task { _ = try? await encoder(from: task) }
    }

    private func startEncoder() -> Task<Encoder, Error> {
        if let encoderTask { return encoderTask }
        CrashWatch.shared.doing("טוען את מודל הקריאה (פנוי \(Self.freeMB) MB)")
        let task = Task { () async throws -> Encoder in
            // It takes 370 MB, and some more while it reads. After an update
            // iOS may be preparing the transcriber, for minutes, in memory too.
            await room(mb: 700)
            let e = try await alone { try Encoder() }
            CrashWatch.shared.doing("מודל הקריאה נטען")
            return e
        }
        encoderTask = task
        return task
    }

    private func encoder(from task: Task<Encoder, Error>) async throws -> Encoder {
        do {
            let e = try await task.value
            encoderReady = true
            encoderFailed = false
            encodeWaiting()
            return e
        } catch {
            if encoderTask == task { encoderTask = nil }
            encoderFailed = true
            throw error
        }
    }

    /// The memory iOS still lets the app take, in MB.
    nonisolated static var freeMB: Int { Int(os_proc_available_memory() >> 20) }

    /// Waits (at most `seconds`) until iOS lets the app take `mb` more, while
    /// or after another large model holds it. Returns what is free then (0:
    /// not known).
    nonisolated static func waitForMemory(mb: Int, seconds: Double) async -> Int {
        let until = Date().addingTimeInterval(seconds)
        while (1..<mb).contains(freeMB), Date() < until {
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        return freeMB
    }

    /// Waits, at most five minutes, until there is memory for a model.
    private func room(mb: Int) async {
        waitsForMemory = (1..<mb).contains(Self.freeMB)
        _ = await Self.waitForMemory(mb: mb, seconds: 300)
        waitsForMemory = false
    }

    /// Takes over another coach's encoder (the same model for every
    /// language), so that a change of language does not load it again.
    func adoptEncoder(from other: Coach) {
        encoderReady = other.encoderReady                     // also if it was let go of since
        guard encoderTask == nil, let task = other.encoderTask else { return }
        encoderTask = task
        other.encoderTask = nil
        wantEncoder()                                         // it may still be loading
    }

    /// Lets go of the encoder (it loads again when next needed): an aloud
    /// session keeps the transcriber in memory instead, and the phone cannot
    /// hold both (build 97 was closed by iOS at 3.4 GB). Not while a clip is
    /// being read. English's ready reader goes with it.
    func unloadEncoder() {
        guard readings == 0 else { return }
        unloadStock()
        guard encoderTask != nil else { return }
        encoderTask = nil
        Self.clearCache()
        CrashWatch.shared.doing("מודל הקריאה שוחרר")
    }

    /// Gives iOS back what MLX keeps for later of a model that was let go of.
    /// Not on the main thread: it waits for whatever MLX is doing now.
    private static func clearCache() { Task.detached(priority: .utility) { Memory.clearCache() } }

    /// A model's work, while no other runs. When the app leaves the screen in
    /// the middle, iOS stops what uses the GPU: it is done again then, all on
    /// the CPU.
    private func alone<T: Sendable>(_ priority: TaskPriority = .userInitiated,
                                    _ work: @escaping @Sendable () throws -> T) async throws -> T {
        do {
            return try await ModelGate.alone(priority, work)
        } catch where Compute.isBackgroundRefusal(error.localizedDescription) {
            await gpuRefused()
            return try await ModelGate.alone(priority) { try Device.withDefaultDevice(.cpu, work) }
        }
    }

    /// iOS refused GPU work, and MLX would throw that again at the next one:
    /// on the GPU cleared now if the app is back in front, else when it is.
    private func gpuRefused() async {
        let front = !away.isSet
        if !front { gpuNeedsClearing = true }
        try? await ModelGate.alone { Compute.clearStaleErrors(gpu: front) }
    }

    /// A clip of the test mode. It is kept in memory only, and only until the
    /// next one, so that the person can say what it was (teach).
    struct Tested {
        /// Its mouth crops, packed (Mouths).
        let mouth: Data
        let frames: Int
        /// What the lip encoder made of it; nil when a model from the
        /// computer read it, for which the encoder leaves the memory.
        let features: Features?
        /// The whisper's sound, packed (Sounds), when it was the person's.
        var sound: Data? = nil
    }

    /// The outcome of one queued clip.
    enum Outcome {
        /// With what was heard, when it was whispered.
        case saved(Entry, Heard?)
        case read(Reading?, Tested?)
        case failed(String?, Error)
    }

    /// Clips not yet saved, or not yet read (the screen moves on at once).
    @Published private(set) var pending = 0 {
        didSet {
            holdWhileProcessing()
            keepAwake()
        }
    }
    /// Those being read, one after the other, and the last of them.
    private var readings = 0
    private var tail: Task<Void, Never>?
    /// What is being done to read a clip, and since when. The screen says it,
    /// so that the person can tell where it stopped, if it did.
    @Published private(set) var step: (what: String, since: Date)?
    /// The last recording being saved.
    private var saving: Task<Void, Never>?
    /// The sentences of the clips that are not saved yet.
    private var queued: [String: Int] = [:]
    private var processing: UIBackgroundTaskIdentifier = .invalid

    /// Asks iOS for time to finish the queued clips if the app goes to the
    /// background meanwhile (about half a minute), so they are not lost.
    private func holdWhileProcessing() {
        if pending > 0, processing == .invalid {
            processing = UIApplication.shared.beginBackgroundTask(withName: "clips") { [weak self] in
                self?.endProcessingHold()
            }
        } else if pending == 0 {
            endProcessingHold()
        }
    }

    private func endProcessingHold() {
        guard processing != .invalid else { return }
        UIApplication.shared.endBackgroundTask(processing)
        processing = .invalid
    }

    /// What was heard in a whispered recording (Hush); no measures when the
    /// microphone gave too little sound.
    struct Heard: Equatable, Sendable {
        let measures: Hush.Measures?
        var verdict: Hush.Verdict? { measures.map(Hush.verdict) }
        /// Something was said while the lips moved: a whisper, or a voice,
        /// which the lips are then asked about (Ear).
        var withLips: Bool {
            guard let measures else { return false }
            return verdict == .whisper || verdict == .voiced && measures.withMouth >= Hush.leastWithMouth
        }
        /// The sound was kept with the recording.
        var kept: Bool { verdict == .whisper }
    }

    /// The screen stays on meanwhile: a phone that locks itself puts the app
    /// to sleep, and with it a model that was loading or reading.
    private func keepAwake() { UIApplication.shared.isIdleTimerDisabled = training || pending > 0 }

    /// Queues a clip; it is cropped at once, which frees the camera frames.
    /// With text it is saved then and there, by its mouth crops, and the lip
    /// encoder reads them later: iOS may take minutes to load it, or fail to,
    /// and no recording may hang on that. A whispered one (`whisper`) is saved
    /// with its sound too when Hush heard the person's whisper in it. Without
    /// text it is only read, after the clips before it; with a transcriber
    /// (`ears`) from its sound too.
    func enqueue(_ clip: Camera.Clip, text: String?, whisper: Bool = false, ears: Transcriber? = nil,
                 done: @escaping @MainActor (Outcome) -> Void) {
        pending += 1
        guard let text else { return enqueue(reading: clip, ears: ears, done) }
        queued[text, default: 0] += 1
        let previous = saving
        // The microphone it was whispered to, while it still is.
        let mic = whisper ? Sounds.micNow() : ""
        let prepared = Task { try await Coach.prepared(clip, whisper: whisper, mic: mic) }
        saving = Task { @MainActor in
            await previous?.value
            do {
                let p = try await prepared.value
                done(.saved(try self.save(text: text, prepared: p), p.heard))
                if !self.deepInMemory { self.wantEncoder() }
            } catch {
                done(.failed(text, error))
            }
            self.pending -= 1
            if let n = self.queued[text] { self.queued[text] = n > 1 ? n - 1 : nil }
        }
    }

    private func enqueue(reading clip: Camera.Clip, ears: Transcriber?, _ done: @escaping @MainActor (Outcome) -> Void) {
        readings += 1
        let mic = ears == nil ? "" : Sounds.micNow()
        let crops = Task.detached(priority: .userInitiated) { try Coach.crops(clip) }
        let previous = tail
        tail = Task { @MainActor in
            await previous?.value
            do {
                self.now("מוצא את הפה בתמונות")
                let c = try await crops.value
                if let ears, let id = self.deep?.chosen, !self.training {
                    done(try await self.outcome(of: c, clip, ears, id, mic: mic))
                } else {
                    done(try await self.outcome(of: c))
                }
            } catch {
                done(.failed(nil, error))
            }
            self.step = nil
            self.readings -= 1
            self.pending -= 1
        }
    }

    private func now(_ what: String) { step = (what, Date()) }

    /// Reads mouth crops with whatever reads in this language.
    private func outcome(of c: [[UInt8]]) async throws -> Outcome {
        if let deep, let id = deep.chosen {
            guard !training else { return .read(nil, nil) }
            now("המודל קורא את השפתיים")
            let r = try await deep.read(c, with: id, known: candidates)
            return .read(shown(r), await Coach.tested(c, nil))
        }
        now("טוען את מודל הקריאה")
        let encoder = try await loadEncoder()
        now("קורא את השפתיים")
        let f = try await alone { try encoder.features(c) }
        return .read(try await reading(of: f), await Coach.tested(c, f))
    }

    /// The same by what the lip encoder made of them: the ready reader or a
    /// model trained here, whichever the person chose.
    private func reading(of f: Features) async throws -> Reading? {
        if reader == .ready {
            return Reading(text: "", closest: [], right: nil, stock: try await stockRead(f), personal: false)
        }
        // Just chosen: its words may still be on their way.
        if words == nil { await wordsTask?.value }
        return read(f)
    }

    /// Reads a clip of the test mode again, by who reads now, to compare them
    /// on the same clip. By its lips alone, also when it was whispered.
    func again(_ clip: Tested, done: @escaping @MainActor (Outcome) -> Void) {
        pending += 1
        readings += 1
        let previous = tail
        tail = Task { @MainActor in
            await previous?.value
            do {
                if self.deep?.chosen == nil, let f = clip.features {
                    done(.read(try await self.reading(of: f), clip))
                } else {
                    let c = try await Task.detached(priority: .userInitiated) { try Mouths.crops(clip.mouth) }.value
                    if case let .read(r, new) = try await self.outcome(of: c) {
                        done(.read(r, Tested(mouth: clip.mouth, frames: clip.frames, features: new?.features ?? clip.features, sound: clip.sound)))
                    }
                }
            } catch {
                done(.failed(nil, error))
            }
            self.step = nil
            self.readings -= 1
            self.pending -= 1
        }
    }

    // MARK: who reads in the test mode

    /// Who reads what is said in the test mode.
    enum Reader: Hashable {
        /// A model from the computer (DeepModels), by its id.
        case computer(String)
        /// English's ready reader, not trained on the person.
        case ready
        /// The model trained here: the newest, or an older version of it.
        case phone(Int?)
    }

    var reader: Reader {
        if let id = deep?.chosen { return .computer(id) }
        if let older { return .phone(older.version) }
        return hasStock && (readyReads || model == nil) ? .ready : .phone(nil)
    }

    /// All there are to choose from.
    var readers: [Reader] {
        let computers = deep?.all ?? []
        return computers.map { .computer($0.id) } + (hasStock ? [.ready] : [])
            + (model != nil || !computers.isEmpty ? [.phone(nil)] : []) + olderVersions.map { .phone($0) }
    }

    /// Has one of them read from now on, also after the app is opened again.
    /// Not while a clip waits to be read.
    func choose(_ reader: Reader) {
        guard pending == 0, reader != self.reader else { return }
        var old: PersonalModel?
        switch reader {
        case let .computer(id):
            deep?.chosen = id
        case .ready:
            deep?.chosen = nil
            readyReads = true
        case let .phone(version):
            if let version {
                old = opened(version)
                guard old != nil else { return olderVersions.removeAll { $0 == version } }
            }
            deep?.chosen = nil
            readyReads = false
        }
        if reader != .ready { unloadStock() }
        read(with: old)
        let name: String? = old.map { "phone-\($0.version)" } ?? (readyReads ? nil : "phone")
        UserDefaults.standard.set(name, forKey: readerKey)
    }

    private var readerKey: String { "reader.\(language.rawValue)" }

    /// The choice of the last time.
    private func chooseAgain() {
        guard let name = UserDefaults.standard.string(forKey: readerKey) else { return }
        readyReads = false
        if let version = name.split(separator: "-").last.flatMap({ Int($0) }), olderVersions.contains(version) {
            older = opened(version)
        }
    }

    /// There is something that reads what is said in this language.
    var canType: Bool { deep?.chosen != nil || (Encoder.isBundled && (model != nil || hasStock)) }

    /// Whoever reads now in memory, for clips that are read by the lips alone.
    func prepareToRead() async -> Bool {
        guard !training else { return false }
        if let deep, let id = deep.chosen {
            unloadEncoder()
            return (try? await deep.load(id)) != nil
        }
        guard (try? await loadEncoder()) != nil else { return false }
        if reader == .ready { return (try? await loadStock()) != nil }
        if words == nil { await wordsTask?.value }
        return model != nil
    }

    /// Changes the model trained here that reads, and the words it reads with:
    /// those of the other's letters do not fit it.
    private func read(with old: PersonalModel?) {
        let before = older ?? model
        older = old
        guard (older ?? model)?.vocab != before?.vocab else { return refreshWords() }
        words = nil
        wordsKey = ""
        refreshWords()
    }

    private func opened(_ version: Int) -> PersonalModel? {
        ((try? vault?.read(Self.versionFile(version))) ?? nil).flatMap(opened)
    }

    private func opened(_ data: Data) -> PersonalModel? {
        guard let m = try? PersonalModel.from(data: data, pronouncer: pronouncer) else { return nil }
        // Saved before the pace was kept with the model.
        if m.lengthPrior == nil { m.lengthPrior = m.lengthPrior(of: trainEntries.map { ($0.text, $0.frames) }) }
        return m
    }

    private func listVersions() {
        olderVersions = Set(metrics.map(\.version)).filter { v in
            v != model?.version && vault?.has(Self.versionFile(v)) == true
        }.sorted(by: >)
    }

    /// Reads a whispered clip: the transcriber writes what it heard, and the
    /// model from the computer reads the lips and says whether it was theirs
    /// (Ear in LipKit). The lips alone count when Hush did not hear a sound in
    /// step with them, and when the transcriber fails.
    private func outcome(of c: [[UInt8]], _ clip: Camera.Clip, _ ears: Transcriber, _ id: String, mic: String) async throws -> Outcome {
        guard let deep else { return .read(nil, nil) }
        now("בודק את הלחישה")
        let (heard, packed) = await Task.detached(priority: .userInitiated) { () -> (Heard, Data?) in
            let heard = Heard(measures: Hush.measure(sound: clip.audio, offset: clip.soundOffset, crops: c))
            return (heard, heard.kept ? Coach.packedSound(clip.audio, offset: clip.soundOffset, heard: heard, mic: mic) : nil)
        }.value
        var whispered = Whispered(sound: heard), text: String?
        if heard.withLips {
            do {
                if ears.state != .ready {
                    now("טוען את מודל התמלול, אחרי עדכון זה יכול לקחת כמה דקות")
                    await roomToHear(ears)
                    try await ears.load()
                }
                now("מקשיב ללחישה")
                text = try await ears.transcribe(clip.audio, language: language)
            } catch {
                whispered.failed = true
            }
        }
        await roomToRead(ears)
        now("המודל קורא את השפתיים")
        let r = try await deep.read(c, with: id, known: candidates, heard: text)
        whispered.text = r.heard
        var reading = shown(r)
        reading.whisper = whispered
        var tested = await Coach.tested(c, nil)
        tested?.sound = packed
        return .read(reading, tested)
    }

    /// What the transcriber takes as it loads and works, and what a model from
    /// the computer does (DeepModels.needs), with some to spare, in MB.
    nonisolated private static let earsNeed = 1600, lipsNeed = 1200

    /// Makes room for the transcriber: beside the model from the computer when
    /// iOS lets the app have both, else in its place, one after the other.
    private func roomToHear(_ ears: Transcriber) async {
        guard ears.state != .ready, ears.state != .loading, (1..<Self.earsNeed).contains(Self.freeMB) else { return }
        deep?.unload()
        waitsForMemory = true
        _ = await Self.waitForMemory(mb: Self.earsNeed, seconds: 10)
        waitsForMemory = false
    }

    /// Makes room for the model from the computer, if it is not in memory.
    private func roomToRead(_ ears: Transcriber) async {
        if !deepInMemory, (1..<Self.lipsNeed).contains(Self.freeMB) { await ears.unload()?.value }
    }

    /// Both in memory before the first whisper of the test mode, when they fit.
    func prepareToHear(_ ears: Transcriber) async {
        guard let deep, let id = deep.chosen, !training else { return }
        unloadEncoder()
        await roomToRead(ears)
        guard (try? await deep.load(id)) != nil, deep.chosen == id, !(1..<Self.earsNeed).contains(Self.freeMB) else { return }
        _ = try? await ears.load()
    }

    /// A clip cut to its mouth crops and packed (Mouths): what a recording is
    /// saved with. A whispered one also has what Hush heard in its sound, and
    /// the sound itself, packed (Sounds), when it was the person's whisper.
    struct Prepared: Sendable {
        let mouth: Data
        let frames: Int
        var heard: Heard? = nil
        var sound: Data? = nil
    }

    nonisolated static func prepared(_ clip: Camera.Clip, whisper: Bool = false, mic: String = "") async throws -> Prepared {
        try await Task.detached(priority: .userInitiated) {
            let c = try Coach.crops(clip)
            var p = Prepared(mouth: try Mouths.pack(c), frames: c.count)
            if whisper {
                let heard = Heard(measures: Hush.measure(sound: clip.audio, offset: clip.soundOffset, crops: c))
                p.heard = heard
                if heard.kept { p.sound = Coach.packedSound(clip.audio, offset: clip.soundOffset, heard: heard, mic: mic) }
            }
            return p
        }.value
    }

    /// Saves a recording by its mouth crops. If the lip encoder is in memory
    /// it reads them now, else when it next is.
    @discardableResult
    func save(text: String, prepared: Prepared) throws -> Entry {
        let entry = Entry(id: UUID().uuidString, text: text, date: Date(), frames: prepared.frames)
        try save(entry, rec: nil, mouth: prepared.mouth, sound: prepared.sound)
        waiting.append(entry)
        refreshWordsSoon()
        encodeWaiting()
        return entry
    }

    /// Why a text cannot be saved as it is: the model learns the language's
    /// letters (numbers written in words). nil when it can.
    static func textProblem(_ text: String, language: Language = .hebrew) -> String? {
        let t = TextNorm.normalize(text)
        if t.isEmpty { return "אין טקסט." }
        if t.unicodeScalars.contains(where: { ("0"..."9").contains($0) }) {
            return "יש מספרים: כתוב אותם במילים, כמו שאמרת אותם."
        }
        if t.unicodeScalars.contains(where: { $0 != " " && !language.isLetter($0) }) {
            return language == .hebrew ? "יש אותיות שאינן בעברית: כתוב הכל בעברית."
                : "יש אותיות שאינן באנגלית: כתוב הכל באנגלית."
        }
        return nil
    }

    nonisolated static func crops(_ clip: Camera.Clip) throws -> [[UInt8]] {
        let found = clip.points.filter { $0 != nil }.count
        guard found >= 2 else { throw Failure.noFace }
        guard Double(found) >= minKept * Double(clip.points.count) else { throw Failure.leftOut }
        guard clip.frames.count >= Encoder.minFrames else { throw Failure.tooShort }
        return try MouthCrop.crops(frames: clip.frames, points: clip.points)
    }

    nonisolated private static func tested(_ crops: [[UInt8]], _ features: Features?) async -> Tested? {
        await packed(crops).map { Tested(mouth: $0, frames: crops.count, features: features) }
    }

    /// Packed mouth crops (Mouths), off the main thread; nil if they cannot
    /// be packed (the recording is still saved, without them).
    nonisolated static func packed(_ crops: [[UInt8]]) async -> Data? {
        await Task.detached(priority: .utility) { try? Mouths.pack(crops) }.value
    }

    /// The sound packed for the vault (Sounds), with what was measured and the
    /// microphone; nil if it cannot be (the recording is saved without it).
    nonisolated static func packedSound(_ sound: [Float], offset: Double, heard: Heard, mic: String) -> Data? {
        guard let m = heard.measures else { return nil }
        return try? Sounds.pack(sound, info: Sounds.Info(offset: offset, measures: m, mic: mic))
    }

    /// Saves a recording (with its mouth crops, when given). Nothing slow is
    /// done here: the next sentence may already be being recorded.
    @discardableResult
    func add(text: String, features: Features, mouth: Data? = nil) throws -> Entry {
        let r = Recording(text: text, features: features)
        let entry = Entry(id: r.id, text: r.text, date: r.date, frames: features.frames)
        try save(entry, rec: try r.toData(), mouth: mouth)
        refreshWordsSoon()
        if r.isTest { rescoreAll() }
        return entry
    }

    /// Writes a new recording and its place in the index: all of it or none.
    /// A full phone would else leave out the crops, which are the most of it,
    /// and nobody would know.
    private func save(_ entry: Entry, rec: Data?, mouth: Data?, sound: Data? = nil) throws {
        guard let vault else { throw Failure.noEncoder }
        do {
            if let mouth { try vault.write(mouth, as: "\(entry.id).mouth") }
            if let sound { try vault.write(sound, as: "\(entry.id).sound") }
            if let rec { try vault.write(rec, as: "\(entry.id).rec") }
            entries.append(entry)
            try saveIndex()
        } catch {
            entries.removeAll { $0.id == entry.id }
            try? vault.delete("\(entry.id).rec")
            try? vault.delete("\(entry.id).mouth")
            try? vault.delete("\(entry.id).sound")
            throw error
        }
        if let mouth { mouths = (mouths.count + 1, mouths.bytes + Int64(mouth.count)) }
        if let sound { sounds = (sounds.count + 1, sounds.bytes + Int64(sound.count)) }
    }

    /// What was learned from a clip of the test mode.
    struct Taught: Equatable {
        let entry: Entry
        /// The sentence was not one of the person's own before.
        let added: Bool
    }

    /// Learns what was said in a clip of the test mode: the clip becomes a
    /// recording with that text, for the next training here or on a computer,
    /// and the sentence is one that the models recognise from now on.
    ///
    /// The phone does not hold the lip encoder beside a model from the
    /// computer, so what such a model read is saved with its mouth crops
    /// alone; the encoder reads them when it is next in memory.
    @discardableResult
    func teach(_ text: String, _ clip: Tested) throws -> Taught {
        let text = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard Self.textProblem(text, language: language) == nil else { throw Failure.noEncoder }
        let entry: Entry
        if let f = clip.features {
            entry = try add(text: text, features: f, mouth: keepMouths ? clip.mouth : nil)
        } else {
            entry = try save(text: text, prepared: Prepared(mouth: clip.mouth, frames: clip.frames, sound: clip.sound))
            refreshWords()
        }
        return Taught(entry: entry, added: addPhrases(text).added > 0)
    }

    /// Takes that back.
    func forget(_ taught: Taught) {
        delete(taught.entry)
        if taught.added { deletePhrase(taught.entry.text) }
    }

    /// A model from the computer has the lip encoder's place in memory.
    private var deepInMemory: Bool { deep.map { $0.state == .loading || $0.state == .ready } ?? false }

    /// Has the lip encoder read the recordings that wait for it, one after
    /// the other, for as long as it is in memory. A clip of the test mode,
    /// which the person waits for, goes before them.
    private func encodeWaiting() {
        guard let vault, encoding == nil, !waiting.isEmpty else { return }
        encoding = Task { @MainActor in
            defer { self.encoding = nil }
            while !self.waiting.isEmpty, !self.deepInMemory, let task = self.encoderTask {
                if self.readings > 0 { await self.tail?.value; continue }
                guard let encoder = try? await task.value else { return }
                guard self.encoderTask == task, let e = self.waiting.first else { continue }      // let go of meanwhile
                self.waiting.removeFirst()
                guard self.entries.contains(e) else { continue }          // deleted meanwhile
                do {
                    let f = try await self.alone(.utility) {
                        try vault.read("\(e.id).mouth").map { try encoder.features(try Mouths.crops($0)) }
                    }
                    guard let f, self.entries.contains(e) else { continue }
                    try vault.write(try Recording(id: e.id, text: e.text, date: e.date, features: f).toData(), as: "\(e.id).rec")
                    // Kept until now only for this, unless it was whispered: a
                    // whisper's sound goes out with its crops (Mouths.export).
                    if !self.keepMouths, !vault.has("\(e.id).sound") {
                        try? vault.delete("\(e.id).mouth")
                        self.refreshMouths()
                    }
                    if e.isTest { self.rescoreAll() }
                } catch {
                    self.unread.append(e)
                }
            }
        }
    }

    /// Finishes what waits for the lip encoder, before a training.
    func finishWaiting() async {
        await saving?.value
        waiting += unread
        unread = []
        guard !waiting.isEmpty || encoding != nil else { return }
        deep?.unload()
        preparing = true
        status = "מכין את ההקלטות לאימון…"
        _ = try? await loadEncoder()
        await encoding?.value
        preparing = false
        status = ""
    }

    /// What the model reads in a clip, without keeping it: the letters it
    /// sees, and the closest sentences. nil while there is no model, or
    /// while it is training.
    func read(_ features: Features, truth: String? = nil) -> Reading? {
        guard !training, let model = older ?? model else { return nil }
        let cands = candidates
        // Not on the GPU when the app is not in front: iOS would end it.
        return onDevice {
            let lp = model.logProbs(features)
            let closest = model.rank(features, candidates: cands, top: 3, logProbs: lp)
            let right = truth.map { t in closest.first.map { TextNorm.normalize($0.text) == TextNorm.normalize(t) } ?? false }
            let free = words.flatMap { model.freeRead(lp, words: $0).first }
            let seen = model.decode(lp)
            return Reading(text: model.pronouncer?.shown(seen) ?? seen,
                           sounds: model.pronouncer != nil, free: free, closest: closest, right: right)
        }
    }

    /// What a model from the computer read, as the screen shows it.
    private func shown(_ r: DeepReader.Reading) -> Reading {
        Reading(text: pronouncer?.shown(r.sounds) ?? r.sounds, sounds: true, free: r.free, closest: r.closest, right: nil, sure: r.sure)
    }

    /// English: the ready reader in memory (once). The test mode loads it when
    /// it opens, so that the first reading does not wait for it.
    @discardableResult
    func loadStock() async throws -> StockModel {
        if stockTask == nil {
            stockState = .loading
            CrashWatch.shared.doing("טוען את הקורא המוכן לאנגלית (פנוי \(Self.freeMB) MB)")
            stockTask = Task {
                await room(mb: 300)
                let stock = try await alone { try StockModel() }
                CrashWatch.shared.doing("הקורא המוכן נטען")
                return stock
            }
        }
        let mine = stockTask!
        do {
            let stock = try await mine.value
            if stockTask == mine { stockState = .ready }
            return stock
        } catch {
            if stockTask == mine {
                stockTask = nil
                stockState = .failed
            }
            throw error
        }
    }

    private func unloadStock() {
        guard stockTask != nil || stockState != .idle else { return }
        stockTask = nil
        stockState = .idle
        Self.clearCache()
    }

    /// What it reads in a clip.
    private func stockRead(_ f: Features) async throws -> String {
        now("טוען את הקורא לאנגלית")
        let stock = try await loadStock()
        now("כותב את המילים")
        CrashWatch.shared.doing("הקורא המוכן קורא (\(f.frames) פריימים)")
        defer { CrashWatch.shared.doing("הקורא המוכן סיים") }
        return try await alone { try stock.read(f) }
    }

    /// Runs MLX work on the CPU while the app is not in front, or the keyboard
    /// mode is on, else on the GPU.
    private func onDevice<R>(_ body: () -> R) -> R {
        away.isSet || Compute.onlyCPU ? Device.withDefaultDevice(.cpu, body) : body()
    }

    // MARK: free reading

    /// The sentences free reading favours: the bank and the person's own
    /// training sentences (never the text of a test recording that is not in
    /// the bank, as for `candidates`).
    nonisolated static func wordModel(corpus: [(String, Int)], sentences: [String], vocab: [String],
                                      pronouncer: Pronouncer?) -> WordModel {
        WordModel(corpus: corpus, sentences: sentences, vocab: vocab, pronouncer: pronouncer)
    }

    /// Rebuilds the word model in the background if the model's letters or
    /// the sentences changed; readings use the old one meanwhile.
    func refreshWords() {
        guard let model = older ?? model, !corpus.isEmpty else { return }
        let sentences = candidates, vocab = model.vocab, corpus = corpus, pronouncer = model.pronouncer
        let key = "\(vocab.joined())|\(sentences.count)|\(entries.last?.id ?? "")|\(phrases.first ?? "")"
        guard key != wordsKey else { return }
        wordsKey = key
        let previous = wordsTask
        wordsTask = Task.detached(priority: .utility) { [weak self] in
            await previous?.value
            let w = Coach.wordModel(corpus: corpus, sentences: sentences, vocab: vocab, pronouncer: pronouncer)
            await MainActor.run {
                guard let self, self.wordsKey == key else { return }
                self.words = w
            }
        }
    }

    /// The same once no sentence was saved for some seconds: while one is
    /// recorded after the other, nothing reads.
    private func refreshWordsSoon() {
        wordsSoon?.cancel()
        wordsSoon = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 5_000_000_000)
            if !Task.isCancelled { self?.refreshWords() }
        }
    }

    // MARK: the person's verdicts

    /// Keeps the person's verdict on what the model of the test mode just read
    /// (`whisper`: by the sound too).
    @discardableResult
    func judge(right: Bool, whisper: Bool = false) -> Judgment? {
        let j: Judgment
        switch reader {
        case let .computer(id):
            j = Judgment(date: Date(), version: 0, right: right, model: id, whisper: whisper ? true : nil)
        case .ready:
            j = Judgment(date: Date(), version: 0, right: right, model: Self.stockReader)
        case .phone:
            guard let model = older ?? model else { return nil }
            j = Judgment(date: Date(), version: model.version, right: right)
        }
        judgments.append(j)
        try? saveJudgments()
        return j
    }

    /// The ready reader's name in the verdicts.
    static let stockReader = "ready-english"

    /// Takes back the last verdict (a wrong tap).
    func undoJudgment(_ j: Judgment) {
        guard let i = judgments.lastIndex(of: j) else { return }
        judgments.remove(at: i)
        try? saveJudgments()
    }

    /// Right and total verdicts for one version of the model trained here.
    func verdicts(version: Int) -> (right: Int, total: Int) { verdicts { $0.model == nil && $0.version == version } }

    /// The same for a model from the computer: by the lips alone, or by a
    /// whisper's sound too.
    func verdicts(model: String, whisper: Bool = false) -> (right: Int, total: Int) {
        verdicts { $0.model == model && ($0.whisper ?? false) == whisper }
    }

    /// The same for any of those that can read in the test mode, by the lips.
    func verdicts(_ reader: Reader) -> (right: Int, total: Int) {
        switch reader {
        case let .computer(id): return verdicts(model: id)
        case .ready: return verdicts(model: Self.stockReader)
        case let .phone(version): return (version ?? model?.version).map { verdicts(version: $0) } ?? (0, 0)
        }
    }

    private func verdicts(_ of: (Judgment) -> Bool) -> (right: Int, total: Int) {
        let js = judgments.filter(of)
        return (js.filter(\.right).count, js.count)
    }

    func delete(_ entry: Entry) {
        try? vault?.delete("\(entry.id).rec")
        try? vault?.delete("\(entry.id).mouth")
        try? vault?.delete("\(entry.id).sound")
        refreshMouths()
        entries.removeAll { $0.id == entry.id }
        try? saveIndex()
        refreshWords()
        if entry.isTest { rescoreAll() }
    }

    /// When a version that leaves out wrong face frames first ran on this
    /// phone. Recordings from before it were cut partly from wrong face
    /// points (some frames show the whole face instead of the mouth).
    static let faceCheckSince: Date = {
        let key = "faceCheckSince"
        if let d = UserDefaults.standard.object(forKey: key) as? Date { return d }
        let now = Date()
        UserDefaults.standard.set(now, forKey: key)
        return now
    }()

    /// Recordings made before the face check.
    var oldEntries: [Entry] { entries.filter { $0.date < Self.faceCheckSince } }

    /// Deletes the recordings made before the face check; the model and
    /// scores stay (train again, from scratch, to leave them behind too).
    func deleteOld() {
        guard !training else { return }
        let old = oldEntries
        for e in old {
            try? vault?.delete("\(e.id).rec")
            try? vault?.delete("\(e.id).mouth")
            try? vault?.delete("\(e.id).sound")
        }
        refreshMouths()
        let ids = Set(old.map(\.id))
        entries.removeAll { ids.contains($0.id) }
        try? saveIndex()
        rescoreAll()
    }

    /// Everything on this phone: recordings, models, scores and the key.
    func eraseAll() {
        guard !training else { return }
        try? vault?.eraseAll()
        entries = []
        metrics = []
        judgments = []
        phrases = []
        waiting = []
        unread = []
        model = nil
        older = nil
        readyReads = true
        UserDefaults.standard.removeObject(forKey: readerKey)
        words = nil
        wordsKey = ""
        vault = try? Vault(folder: language == .hebrew ? "vault" : "vault-\(language.rawValue)")
        storageFailed = vault == nil
        refreshMouths()
        openDeep()
    }

    // MARK: mouth crops

    /// The kept mouth crops and sounds, counted again.
    func refreshMouths() {
        mouths = vault?.usage(suffix: ".mouth") ?? (0, 0)
        sounds = vault?.usage(suffix: ".sound") ?? (0, 0)
    }

    /// Every recording's mouth crops, to share (see Mouths.export).
    func exportMouths() async throws -> Mouths.Exported {
        guard let vault else { throw Failure.noEncoder }
        let es = entries, language = language
        exported = 0
        // A locked phone's recordings cannot be read.
        UIApplication.shared.isIdleTimerDisabled = true
        defer { keepAwake() }
        return try await Task.detached(priority: .userInitiated) { [weak self] in
            try Mouths.export(es, language: language, from: vault) { done in
                if done % 10 == 0 { Task { @MainActor in self?.exported = done } }
            }
        }.value
    }

    /// Deletes the kept mouth crops; the recordings themselves stay (one that
    /// the lip encoder has not read yet is nothing but its crops, and keeps them).
    func deleteMouths() {
        let read = Set((vault?.names(suffix: ".rec") ?? []).map { $0.dropLast(4) })
        for n in vault?.names(suffix: ".mouth") ?? [] where read.contains(n.dropLast(6)) { try? vault?.delete(n) }
        refreshMouths()
    }

    /// Deletes the kept sounds of the whispered recordings; the recordings
    /// themselves, and their mouth crops, stay.
    func deleteSounds() {
        for n in vault?.names(suffix: ".sound") ?? [] { try? vault?.delete(n) }
        refreshMouths()
    }

    // MARK: training

    func stopTraining() { stopFlag.set(true) }

    /// The app left the front (or came back). Training keeps going on the CPU
    /// if iOS gave it time to finish in the background; otherwise it stops
    /// and keeps the best model so far, as before.
    func moved(active: Bool, background: Bool) {
        away.set(!active)
        // Every piece of MLX work checks this just before it starts.
        Compute.inBackground = !active
        // Back in front after iOS refused GPU work: MLX still holds that
        // error for the GPU and would throw it at the next reading.
        if active, gpuNeedsClearing {
            gpuNeedsClearing = false
            Compute.clearStaleErrors(gpu: true)
        }
        guard training, background else { return }
        if #available(iOS 26.0, *), let bg = self.background as? BackgroundTraining, bg.running {
            Diagnostics.stage("ממשיך ברקע על המעבד")
        } else {
            Diagnostics.stage("האפליקציה עברה לרקע")
            stopTraining()
        }
    }

    /// Trains on all training recordings. By default it continues from the
    /// current model (faster, and the result is kept only if it does better
    /// on the held-back recordings); fromScratch starts a new one.
    func train(seconds: Double, fromScratch: Bool = false) {
        guard !training, let vault, trainEntries.count >= Self.minToTrain else { return }
        deep?.unload()                                        // training needs the memory
        unloadStock()
        training = true
        stopFlag.set(false)
        progress = 0
        status = "טוען הקלטות…"
        keepAwake()
        let train = trainEntries, test = testEntries
        let devIDs = Set(train.count >= 50 ? train.map(\.id).filter(Split.isDev) : [])
        let pronouncer = pronouncer
        let vocab = pronouncer?.vocab ?? PersonalModel.buildVocab(bank.all + entries.map(\.text))
        let cands = candidates
        let corpus = corpus, bankTexts = bank.all
        let version = (metrics.last?.version ?? 0) + 1
        let current = model
        let previous = fromScratch ? nil : current
        let flag = stopFlag, away = away
        let minFit = Self.minToTrain / 2
        Diagnostics.begin("אימון (\(train.count) הקלטות)")
        if #available(iOS 26.0, *) {
            let bg = BackgroundTraining(title: "אימון המודל", stop: { [weak self] in self?.stopTraining() })
            background = bg
            canFinishInBackground = bg.start()
        }
        let bg = background
        Task.detached(priority: .userInitiated) { [weak self] in
            func attempt(_ mlxError: Diagnostics.Message) -> (PersonalModel, Metrics)? {
              Diagnostics.guarded(mlxError, stop: { flag.set(true) }) {
                func load(_ es: [Entry]) -> [Sample] { es.compactMap { Coach.sample(vault, $0) } }
                Diagnostics.stage("טוען הקלטות")
                // Everything is read now: the phone may be locked by the end
                // (training in the background), and then files cannot be read.
                let fit = load(train.filter { !devIDs.contains($0.id) })
                let dev = load(train.filter { devIDs.contains($0.id) })
                let tests = load(test)
                guard fit.count >= minFit else { return nil }
                Diagnostics.stage("מתחיל אימון: \(fit.count) לאימון, \(dev.count) לבחירה")
                // In the background, MLX runs on the CPU.
                func here<R>(_ body: () -> R) -> R { away.isSet ? Device.withDefaultDevice(.cpu, body) : body() }
                var (model, info) = Trainer.fit(train: fit, dev: dev, vocab: vocab, maxSeconds: seconds,
                    pronouncer: pronouncer, from: previous,
                    progress: { epoch, epochs, score in
                        Diagnostics.stage("סבב \(epoch) מתוך \(epochs)")
                        Task { @MainActor in
                            self?.progress = Double(epoch) / Double(epochs)
                            self?.status = "סבב \(epoch) מתוך \(epochs)"
                            if #available(iOS 26.0, *) {
                                (bg as? BackgroundTraining)?.report(epoch, of: epochs)
                            }
                        }
                    },
                    onStep: { k in if k <= 3 || k % 20 == 0 { Diagnostics.stage("אימון, צעד \(k)") } },
                    shouldContinue: { !flag.isSet },
                    device: { away.isSet ? .cpu : nil })
                if mlxError.value != nil { return nil }
                Diagnostics.stage("בודק")
                // A training from scratch that was stopped early can be worse
                // than the model it would replace: keep whichever reads the
                // held-back recordings better.
                if previous == nil, let current, current.vocab == model.vocab, !dev.isEmpty,
                   let old = here({ current.evaluate(dev)?.cer }), let new = here({ model.evaluate(dev)?.cer }),
                   old <= new {
                    model = current
                    info.keptPrevious = true
                }
                // A model from before the pace was kept learns it now.
                if model.lengthPrior == nil {
                    model.lengthPrior = model.lengthPrior(of: train.map { ($0.text, $0.frames) })
                }
                // Free reading: how much words count against letters, chosen on
                // the held-back recordings, with a word model that has not seen
                // their sentences (else it would only remember them).
                let words = corpus.isEmpty ? nil
                    : Coach.wordModel(corpus: corpus, sentences: cands, vocab: model.vocab, pronouncer: model.pronouncer)
                if !corpus.isEmpty, !dev.isEmpty, info.keptPrevious != true || model.freeWeights == nil {
                    Diagnostics.stage("מכוון את התמלול החופשי")
                    let devTexts = Set(dev.map { TextNorm.normalize($0.text) })
                    let fitTexts = bankTexts + fit.map(\.text)
                    let blind = Coach.wordModel(corpus: corpus,
                                                sentences: fitTexts.filter { !devTexts.contains(TextNorm.normalize($0)) },
                                                vocab: model.vocab, pronouncer: model.pronouncer)
                    here { model.tuneFreeReading(dev, words: blind) }
                }
                // Kept the previous model: it keeps its version number.
                model.version = info.keptPrevious == true ? (current?.version ?? version) : version
                let m = here {
                    Metrics(version: model.version, date: Date(), trainCount: train.count,
                            trainMinutes: Double(train.map(\.frames).reduce(0, +)) / 25 / 60,
                            test: model.evaluate(tests, candidates: cands, words: words),
                            dev: model.evaluate(dev, candidates: cands, words: words), info: info,
                            testSet: Coach.testSet(test))
                }
                guard let data = here({ try? model.toData() }), (try? vault.write(data, as: "model.safetensors")) != nil
                else { return nil }
                // Each version is also kept on its own, so that the chart can
                // score them all on the same test recordings.
                if info.keptPrevious != true { try? vault.write(data, as: Coach.versionFile(model.version)) }
                return (model, m)
              }
            }
            var mlxError = Diagnostics.Message()
            // On a thread with a big stack: see Compute.onBigStack.
            let first = mlxError
            var result = Compute.onBigStack { attempt(first) }
            // iOS refused GPU work because the app had just left the screen
            // (a piece of work that started a moment before): train again,
            // all on the CPU, in the same background task.
            if result == nil, let e = mlxError.value, Compute.isBackgroundRefusal(e) {
                Diagnostics.stage("חוזר על האימון על המעבד")
                Task { @MainActor in
                    self?.status = "ממשיך על המעבד…"
                    self?.progress = 0
                    self?.gpuNeedsClearing = true
                }
                // MLX keeps the refusal in its streams and would throw it again
                // at the first step of the retry: throw it away first.
                Compute.clearStaleErrors(gpu: false)
                flag.set(false)
                mlxError = Diagnostics.Message()
                let again = mlxError
                result = Compute.onBigStack { Device.withDefaultDevice(.cpu) { attempt(again) } }
            }
            let failure = mlxError.value
            Diagnostics.end()
            await MainActor.run {
                if #available(iOS 26.0, *) {
                    (bg as? BackgroundTraining)?.finish(success: result != nil)
                }
                guard let self else { return }
                self.training = false
                self.keepAwake()
                if self.gpuNeedsClearing, !self.away.isSet {
                    self.gpuNeedsClearing = false
                    Compute.clearStaleErrors(gpu: true)
                }
                self.background = nil
                if let result {
                    self.metrics.append(result.1)
                    try? self.saveMetrics()
                    self.pruneVersions()
                    self.model = result.0
                    // The new one reads, not the older version chosen before it.
                    if self.older != nil {
                        self.older = nil
                        UserDefaults.standard.set("phone", forKey: self.readerKey)
                    }
                    self.refreshWords()
                    self.rescoreAll()
                    self.status = result.1.info.keptPrevious == true
                        ? "המודל הקודם נשאר: המודל החדש לא יצא טוב יותר בבדיקה." : ""
                } else {
                    self.status = "האימון נכשל." + (failure.map { " \(String($0.prefix(200)))" } ?? "")
                }
            }
        }
    }

    // MARK: scores of every version

    /// The most versions whose model is kept for the chart (about 9 MB each).
    static let keptVersions = 20
    nonisolated static func versionFile(_ version: Int) -> String { "model-v\(version).safetensors" }

    /// Names a set of test recordings: it changes when one is added or deleted.
    /// The scoring rule's name is part of it, so that a change of rule
    /// scores every version again (pace: reading sets aside sentences too
    /// short or too long for the clip; free: free reading is measured too).
    nonisolated static func testSet(_ tests: [Entry]) -> String {
        "\(tests.count)-\(tests.last?.id ?? "")-free"
    }

    /// True while older versions are being scored on the current test recordings.
    @Published private(set) var rescoring = false
    private var rescoreAgain = false

    /// Scores every kept version on all the current test recordings, so the
    /// chart compares them on the same recordings. Versions whose model was
    /// not kept (from before this) keep the score they had.
    func rescoreAll() {
        guard let vault, !training, !testEntries.isEmpty, !metrics.isEmpty else { return }
        if rescoring { rescoreAgain = true; return }
        let tests = testEntries, cands = candidates, away = away, current = model
        let pace = trainEntries.map { ($0.text, $0.frames) }
        let corpus = corpus, pronouncer = pronouncer
        let set = Coach.testSet(tests)
        let todo = metrics.indices.filter { metrics[$0].testSet != set }.map { ($0, metrics[$0].version) }
        guard !todo.isEmpty else { return }
        rescoring = true
        Task.detached(priority: .utility) { [weak self] in
            let samples = tests.compactMap { Coach.sample(vault, $0) }
            var scores: [Int: Evaluation] = [:]
            var models: [Int: PersonalModel] = [:]
            // One word model per set of letters (versions may differ).
            var wordModels: [[String]: WordModel] = [:]
            for (i, version) in todo {
                let m: PersonalModel? = models[version]
                    ?? (current?.version == version ? current : nil)
                    ?? ((try? vault.read(Coach.versionFile(version))) ?? nil).flatMap {
                        try? PersonalModel.from(data: $0, pronouncer: pronouncer)
                    }
                guard let m else { continue }
                if m.lengthPrior == nil { m.lengthPrior = m.lengthPrior(of: pace) }
                models[version] = m
                var words: WordModel?
                if !corpus.isEmpty {
                    let w = wordModels[m.vocab]
                        ?? Coach.wordModel(corpus: corpus, sentences: cands, vocab: m.vocab, pronouncer: m.pronouncer)
                    wordModels[m.vocab] = w
                    words = w
                }
                // An MLX error (iOS refusing GPU work as the app leaves the
                // screen) loses this version's new score, not the app.
                let failed = Diagnostics.Message()
                let e = withErrorHandler({ failed.set($0) }) {
                    away.isSet ? Device.withDefaultDevice(.cpu) { m.evaluate(samples, candidates: cands, words: words) }
                               : m.evaluate(samples, candidates: cands, words: words)
                }
                if let e, failed.value == nil { scores[i] = e }
            }
            await MainActor.run {
                guard let self else { return }
                for (i, e) in scores where i < self.metrics.count {
                    self.metrics[i].test = e
                    self.metrics[i].testSet = set
                }
                try? self.saveMetrics()
                self.rescoring = false
                if self.rescoreAgain {
                    self.rescoreAgain = false
                    self.rescoreAll()
                }
            }
        }
    }

    /// Keeps the models of the last keptVersions versions only.
    private func pruneVersions() {
        let versions = Set(metrics.map(\.version)).sorted()
        for v in versions.dropLast(Self.keptVersions) { try? vault?.delete(Self.versionFile(v)) }
    }

    // MARK: storage

    nonisolated static func sample(_ vault: Vault, _ e: Entry) -> Sample? {
        guard let d = (try? vault.read("\(e.id).rec")) ?? nil else { return nil }
        return (try? Recording.from(data: d))?.sample
    }

    private func load() {
        guard let vault else { return }
        if let d = try? vault.read("index.json"), let e = try? JSONDecoder().decode([Entry].self, from: d) {
            entries = e
        }
        if let d = try? vault.read("metrics.json"), let m = try? JSONDecoder().decode([Metrics].self, from: d) {
            metrics = m
        }
        if let d = try? vault.read("judgments.json"), let j = try? JSONDecoder().decode([Judgment].self, from: d) {
            judgments = j
        }
        if let d = try? vault.read("phrases.json"), let p = try? JSONDecoder().decode([String].self, from: d) {
            phrases = p
        }
        let encoded = Set(vault.names(suffix: ".rec"))
        waiting = entries.filter { !encoded.contains("\($0.id).rec") }
        if let d = try? vault.read("model.safetensors") { model = opened(d) }
        listVersions()
        chooseAgain()
    }

    private func saveIndex() throws { try vault?.write(try JSONEncoder().encode(entries), as: "index.json") }
    private func saveMetrics() throws { try vault?.write(try JSONEncoder().encode(metrics), as: "metrics.json") }
    private func savePhrases() throws { try vault?.write(try JSONEncoder().encode(phrases), as: "phrases.json") }
    private func saveJudgments() throws { try vault?.write(try JSONEncoder().encode(judgments), as: "judgments.json") }
}

/// A yes/no the main thread sets and a running training reads (stop; the app
/// is in the background).
final class Flag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
    func set(_ v: Bool) { lock.lock(); value = v; lock.unlock() }
}

/// The coach of the language in use. A change of language makes a new coach
/// (its own recordings, sentences, dictionary and model); not while one is
/// training or has clips waiting.
@MainActor
final class Coaches: ObservableObject {
    @Published private(set) var current: Coach
    /// A model file from the computer is being checked (DeepViews.swift).
    @Published var opening = false
    /// How that went, to tell the person.
    @Published var notice: String?

    init() {
        let saved = UserDefaults.standard.string(forKey: "language").flatMap(Language.init(rawValue:))
        current = Coach(language: saved ?? .hebrew)
    }

    var canSwitch: Bool { !current.training && current.pending == 0 }

    func use(_ language: Language) {
        guard language != current.language, canSwitch else { return }
        UserDefaults.standard.set(language.rawValue, forKey: "language")
        let next = Coach(language: language)
        next.adoptEncoder(from: current)
        // Back to the lip encoder, if a model from the computer took its place.
        if let deep = current.deep, deep.state != .idle {
            deep.unload()
            Task { _ = try? await next.loadEncoder() }
        }
        current = next
    }
}
