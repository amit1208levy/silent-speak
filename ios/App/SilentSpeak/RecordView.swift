import Combine
import LipKit
import SwiftUI
import UIKit

/// The one camera screen. Three modes:
/// - Recording: a training sentence to say without a voice; saved for
///   training. One at a time, or one after the other without stopping, with a
///   tap at the end of each. Or whispered (the whisper option): the sound is
///   kept with the recording when it is the person's whisper (Hush), for a
///   whisper model that is to read together with the lips.
/// - Aloud: talk freely, aloud, for as long as you like; the speech is cut at
///   its pauses into pieces of up to 20 s, each is transcribed (Hebrew
///   Whisper, on the phone) while you go on talking, and at the end you
///   correct the texts and the pieces are saved for training with them. The
///   sound is not kept.
/// - Script: read a long text aloud from a prompter; as in Aloud, but each
///   piece's transcription only finds where in the text it was read, and the
///   piece is saved with the text's own words (exact, whatever the
///   transcription got wrong).
/// - Test: say whatever you choose; the screen shows what the model read and
///   you mark it right or wrong (the chart of progress is drawn from that).
///   The clip is kept only if you then say what it was, for the model to
///   learn from (TeachView). With a model from the computer it can be
///   whispered: then it is read from the sound and the lips together.
/// One screen (not one per tab) so that there is only ever one camera picture.
/// Tap to start and tap again at the end of the sentence; the next sentence
/// appears at once and the clip is processed in the background.
struct RecordView: View {
    enum Mode: String, CaseIterable, Identifiable {
        case train = "הקלטה", voice = "בקול", script = "תסריט", test = "מבחן"
        var id: Self { self }
        /// Said aloud, with the microphone on.
        var aloud: Bool { self == .voice || self == .script }
    }

    @EnvironmentObject var coach: Coach
    @EnvironmentObject var camera: Camera
    @EnvironmentObject var transcriber: Transcriber
    /// Shows the mouth crop the reading model sees, to check it is centred and steady.
    @AppStorage("showMouth") private var showMouth = false
    /// Tapping the mouth view switches it to the whole frame with the points.
    @State private var showPoints = false
    // Kept when iOS closes the app in the background (it does, to free
    // memory), so coming back shows the same mode and sentence.
    @SceneStorage("record.mode") private var mode = Mode.train
    @SceneStorage("record.sentence") private var sentence = ""
    /// Recording mode: sentence after sentence without stopping.
    @AppStorage("record.running") private var running = false
    /// Recording mode: whispered, the microphone on.
    @AppStorage("record.whisper") private var whisper = false
    /// Test mode: whispered, and read from the sound too.
    @AppStorage("test.whisper") private var testWhisper = false
    /// What was measured in the last whispered recording.
    @State private var heardLine = ""
    /// Recording was asked for (a tap, or a press still held) and starts as
    /// soon as the mouth is seen well.
    @State private var armed = false
    /// The current touch on the button: when it began, and whether it asked
    /// to record (a touch that stops a recording asks nothing on release).
    @State private var touchAt: Date?
    @State private var touchArmed = false
    @State private var startedAt = Date()
    @State private var message = ""
    @State private var reading: Coach.Reading?
    @State private var last: Coach.Entry?
    @State private var readingFor: String?
    /// The verdict given on the reading on screen (test mode), if any.
    @State private var verdict: Coach.Judgment?
    /// The clip of that reading, and what was learned from it, if it was.
    @State private var tested: Coach.Tested?
    /// Who read it.
    @State private var readBy: Coach.Reader?
    @State private var taught: Coach.Taught?
    @State private var showPhrases = false
    /// The pieces of the aloud session, and whether their texts are being checked.
    @StateObject private var talk = Talk()
    @State private var reviewing = false
    /// The script mode's text (kept on the phone) and where the reader is in it.
    @AppStorage("script.text") private var scriptText = ""
    @AppStorage("script.pos") private var scriptPos = 0
    @State private var script = Script(text: "")
    @State private var editingScript = false
    @EnvironmentObject var coaches: Coaches

    /// Each language keeps its own script (the view is made again when the
    /// language changes; the choice is saved before that).
    init() {
        let english = UserDefaults.standard.string(forKey: "language") == Language.english.rawValue
        _scriptText = AppStorage(wrappedValue: "", english ? "script.text.en" : "script.text")
        _scriptPos = AppStorage(wrappedValue: 0, english ? "script.pos.en" : "script.pos")
    }

    var body: some View {
        ScrollView {
            VStack(spacing: 14) {
                Picker("מצב", selection: $mode) {
                    ForEach(Mode.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .disabled(camera.recording)

                ZStack(alignment: .topLeading) {
                    CameraPreview(session: camera.session)
                        .frame(maxWidth: .infinity)
                        .frame(height: showMouth ? 460 : 340)
                        .clipShape(RoundedRectangle(cornerRadius: 16))
                    Label(faceLabel, systemImage: camera.faceOK ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                        .font(.footnote.bold())
                        .padding(8)
                        .background(.ultraThinMaterial, in: Capsule())
                        .foregroundStyle(camera.faceOK ? .green : .orange)
                        .padding(10)
                }
                // Everything about the picture sits on it, at fixed places,
                // so nothing moves when a caption changes length.
                .overlay(alignment: .bottomTrailing) {
                    if showMouth { mouthView.padding(10) }
                }
                .overlay(alignment: .topTrailing) {
                    Button { showMouth.toggle() } label: {
                        Label(showMouth ? "הסתר שפתיים" : "הצג מה שהמודל רואה",
                              systemImage: showMouth ? "eye.slash" : "mouth")
                            .font(.footnote.bold())
                            .padding(.horizontal, 10).padding(.vertical, 8)
                            .background(.ultraThinMaterial, in: Capsule())
                    }
                    .padding(10)
                }
                .overlay {
                    if camera.state == .denied || (micWanted && camera.mic == .denied) {
                        Text(camera.state == .denied ? "אין גישה למצלמה. אפשר לתת אותה בהגדרות ← Silent Speak."
                             : "אין גישה למיקרופון. אפשר לתת אותה בהגדרות ← Silent Speak.")
                            .multilineTextAlignment(.center).padding()
                            .background(.background, in: RoundedRectangle(cornerRadius: 12))
                    }
                }

                prompt

                status

                if let reading {
                    ReadingView(reading: reading, said: readingFor, big: mode != .train)
                    if mode == .test { judge }
                }
            }
            .padding()
        }
        // The button is outside the scroll view: a touch on a scroll view is
        // held back a moment (it may be the start of a scroll), which made
        // the press feel like it needed a long hold.
        .safeAreaInset(edge: .bottom) {
            recordButton
                .padding(.horizontal)
                .padding(.vertical, 8)
                .background(.bar)
        }
        .navigationTitle("מצלמה")
        .toolbar {
            ToolbarItem(placement: .topBarLeading) {
                Menu {
                    Picker("שפה", selection: Binding(get: { coach.language }, set: { coaches.use($0) })) {
                        Text("עברית").tag(Language.hebrew)
                        Text("English").tag(Language.english)
                    }
                } label: {
                    Label(coach.language == .hebrew ? "עברית" : "English", systemImage: "globe")
                        .labelStyle(.titleAndIcon)
                }
                .disabled(camera.recording || reviewing || !coaches.canSwitch)
            }
        }
        .navigationBarTitleDisplayMode(.inline)
        // Asked for while the mouth was not yet seen well: start as soon as it is.
        .onChange(of: canRecord) { _, can in
            if can, armed, !camera.recording { start() }
        }
        .onDisappear {
            armed = false
            camera.disableAudio()
        }
        .sheet(isPresented: $reviewing) {
            VoiceListSheet(talk: talk, save: saveTalk, discard: {
                talk.drafts = []
                reviewing = false
                message = "ההקלטות נמחקו."
            })
            .restsCamera(camera)
        }
        .onAppear {
            if mode.aloud { voiceOn() } else if micWanted { camera.enableAudio() }
            if mode == .test { useReader() }
            script = Script(text: scriptText)
            camera.showMouth = showMouth
            camera.showPoints = showPoints
            // Empty, or a sentence of the other language, or one that was here
            // before the person added their own, which come first.
            if mode == .train, !coach.phrases.contains(sentence) {
                let next = coach.prompt(test: false)
                if !coach.bank.all.contains(sentence) || coach.phrases.contains(next) { sentence = next }
            }
            camera.autoStop = {
                armed = false
                guard camera.recording else { return }
                if goesOn {
                    finish()
                    message = "עצרתי: עברו \(Int(Camera.maxSeconds)) שניות בלי הקשה. המשפט האחרון לא נשמר."
                } else {
                    stop()
                }
            }
            camera.start()
        }
        .onChange(of: showMouth) { _, on in camera.showMouth = on }
        .onChange(of: whisper) { _, on in
            guard mode == .train else { return }
            if on { camera.enableAudio() } else { camera.disableAudio() }
        }
        // Also when another reader is chosen, which reads the lips alone.
        .onChange(of: hears) { _, on in
            guard mode == .test else { return }
            if on { camera.enableAudio() } else { camera.disableAudio() }
            if on { useReader() } else { transcriber.unload() }
        }
        .onChange(of: mode) { _, m in
            clearReading()
            last = nil
            sentence = m == .train ? coach.prompt(test: false) : ""
            // The transcriber takes a gigabyte that only the aloud modes need.
            let freed = m.aloud ? nil : transcriber.unload()
            if m.aloud { voiceOn() } else if (m == .train && whisper) || (m == .test && hears) { camera.enableAudio() } else { camera.disableAudio() }
            if m == .test { useReader(after: freed) } else if m == .train { leaveDeep() }
        }
        .onChange(of: coach.reader) { _, reader in
            if readBy != reader { clearReading() }
            if mode == .test { useReader() }
        }
        .onChange(of: scriptText) { _, t in
            script = Script(text: t)
            // A fix in the text keeps the place (about); a new text starts over.
            scriptPos = min(scriptPos, script.words.count)
        }
        .sheet(isPresented: $editingScript) { ScriptEditor(text: $scriptText, language: coach.language).restsCamera(camera) }
        .sheet(isPresented: $showPhrases) {
            NavigationStack {
                PhrasesView()
                    .toolbar {
                        ToolbarItem(placement: .confirmationAction) { Button("סגור") { Keyboard.close { showPhrases = false } } }
                    }
            }
            .restsCamera(camera)
        }
    }

    private func clearReading() {
        reading = nil
        verdict = nil
        tested = nil
        taught = nil
        message = ""
        heardLine = ""
    }

    /// Whispering in the recording mode.
    private var whispering: Bool { mode == .train && whisper }
    /// A clip of the test mode is read from its sound too: the person asked
    /// for it, and a model from the computer reads, which checks the sound.
    private var hears: Bool { testWhisper && canHear }
    private var canHear: Bool { Transcriber.isBundled && coach.deep?.chosen != nil }
    /// The microphone is needed: the aloud modes, and whispering.
    private var micWanted: Bool { mode.aloud || whispering || (mode == .test && hears) }

    private var faceLabel: String {
        if camera.faceOK { return "רואה את הפה" }
        return camera.faceFound ? "הפה לא נראה טוב: התיישר מול המצלמה" : "לא רואה פנים"
    }

    private var mouthCaption: String {
        var text = showPoints ? "נקודות" : "המודל רואה"
        if camera.leftOutShare > 0 { text += " · \(Int((camera.leftOutShare * 100).rounded()))% נפסלו" }
        return text
    }

    private static let mouthSide: CGFloat = 200

    /// The model's view of the mouth, as it will be cropped from a recording
    /// (the mouth should sit at the cross, and stay there). Tap to switch to
    /// the whole frame with the face points. Its captions sit inside it, so
    /// its size never changes.
    private var mouthView: some View {
        let side = Self.mouthSide
        return Group {
                if let img = camera.mouthView {
                    Image(uiImage: img).resizable().interpolation(showPoints ? .medium : .none)
                        .aspectRatio(contentMode: .fit)
                } else {
                    Color.black.overlay { Image(systemName: "mouth").foregroundStyle(.gray) }
                }
            }
            .frame(width: side, height: side)
            .background(.black)
            .overlay {
                if !showPoints { Path { p in
                    let c = side / 2
                    p.move(to: CGPoint(x: c, y: c - 15)); p.addLine(to: CGPoint(x: c, y: c + 15))
                    p.move(to: CGPoint(x: c - 15, y: c)); p.addLine(to: CGPoint(x: c + 15, y: c))
                }
                .stroke(.green.opacity(0.6), lineWidth: 1) }
            }
            .overlay(alignment: .bottom) {
                Text(mouthCaption).font(.caption).foregroundStyle(.white)
                    .lineLimit(1).minimumScaleFactor(0.7)
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background(.black.opacity(0.55), in: Capsule())
                    .padding(4)
            }
            .overlay(alignment: .top) {
                if !camera.leftOutWhy.isEmpty {
                    Text(camera.leftOutWhy).font(.system(size: 9).monospacedDigit()).foregroundStyle(.white)
                        .lineLimit(1).minimumScaleFactor(0.5)
                        .environment(\.layoutDirection, .leftToRight)
                        .padding(.horizontal, 4)
                        .background(.black.opacity(0.55), in: Capsule())
                        .padding(4)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .contentShape(Rectangle())
            .onTapGesture {
                showPoints.toggle()
                camera.showPoints = showPoints
            }
    }

    @ViewBuilder private var prompt: some View {
        switch mode {
        case .train:
            Text(whispering ? "תלחש:" : "תגיד בלי קול:")
                .font(.subheadline).foregroundStyle(.secondary)
            Text(sentence)
                .font(.system(size: 30, weight: .bold))
                .multilineTextAlignment(.center)
                .minimumScaleFactor(0.5)
                .frame(minHeight: 70)
            if camera.recording, running {
                HStack {
                    Button("טעיתי, שוב") {
                        startedAt = Date()
                        camera.nextRecording { _ in }
                    }
                    Spacer()
                    Button("סיום") { finish() }.bold()
                }
                .buttonStyle(.bordered)
            } else {
                Toggle("ברצף: הקשה בסוף כל משפט, והבא מיד מתחיל", isOn: $running)
                    .font(.callout)
                    .disabled(camera.recording)
                Toggle("לחישה: להקליט גם את הקול", isOn: $whisper)
                    .font(.callout)
                    .disabled(camera.recording)
                if whisper {
                    Text("תלחש, בלי מיתרי קול, מול הטלפון כרגיל. הלחישה נשמרת עם ההקלטה, מוצפנת ורק בטלפון, אם שמעתי אותה בזמן שהפה שלך זז. היא נועדה לאימון מודל לחישה, שיקרא בהמשך יחד עם מודל השפתיים.")
                        .font(.footnote).foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }
            }
            HStack {
                Button("משפט אחר") { sentence = coach.prompt(test: false, skip: sentence) }
                    .disabled(camera.recording)
                Spacer()
                if let last {
                    Button("מחק את האחרונה", role: .destructive) {
                        coach.delete(last)
                        self.last = nil
                        reading = nil
                        message = "נמחקה: \(last.text)"
                    }
                    .disabled(camera.recording)
                }
            }
            .font(.callout)
        case .voice:
            Text("דבר בקול על מה שאתה רוצה, כמה זמן שאתה רוצה, ותזיז את השפתיים כרגיל. הטלפון יחתוך את הדיבור בהפסקות לקטעים של עד 20 שניות ויתמלל כל קטע. בסוף תתקן את הטקסטים, והקטעים יישמרו לאימון. הקול עצמו לא נשמר ולא יוצא מהטלפון.")
                .font(.subheadline).foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(minHeight: 70)
            transcriberStatus
            deleteLast
        case .script:
            if script.words.isEmpty {
                Text("הדבק טקסט ארוך ותקריא אותו בקול מול המצלמה. הטלפון יתמלל כל קטע רק כדי למצוא איפה אתה בטקסט, וישמור את הקטע עם המילים המדויקות מהטקסט. הקול עצמו לא נשמר ולא יוצא מהטלפון.")
                    .font(.subheadline).foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                Button("הוסף טקסט") { editingScript = true }
                    .buttonStyle(.borderedProminent)
            } else {
                ScriptPrompter(script: script, position: $scriptPos, recording: camera.recording)
                    .environment(\.layoutDirection, coach.language.isRTL ? .rightToLeft : .leftToRight)
                if camera.recording {
                    Text("סיימת שורה? הקש על הטקסט כדי לעבור לשורה הבאה.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                HStack {
                    Button("ערוך טקסט") { editingScript = true }
                    Spacer()
                    Button("מההתחלה") { scriptPos = 0 }
                }
                .font(.callout)
                .disabled(camera.recording)
            }
            transcriberStatus
            deleteLast
        case .test:
            Text(coach.language == .english
                 ? "תגיד בלי קול מה שאתה רוצה באנגלית. מי שקורא יכתוב מה הוא חושב שאמרת, ואתה תסמן אם צדק או טעה. ההקלטה נשמרת רק אם תלמד ממנה את המודל."
                 : "תגיד משהו, והמודל יכתוב מה הוא חושב שאמרת. משפטים מהרשימה או מ\"המשפטים שלי\" הוא מזהה הכי טוב. במשפט חופשי יהיו עוד הרבה טעויות. אם הוא טעה, תסמן ותכתוב מה אמרת, והוא ילמד.")
                .font(.subheadline).foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(minHeight: 70)
            Button("המשפטים שלי (\(coach.phrases.count))") { showPhrases = true }
                .font(.callout)
                .disabled(camera.recording)
            whoReads
            if canHear {
                Toggle("לחישה: לקרוא גם מהקול", isOn: $testWhisper)
                    .font(.callout)
                    .disabled(camera.recording || coach.pending > 0)
                if testWhisper {
                    Text("תלחש, בלי מיתרי קול. הטלפון יקשיב ללחישה, והשפתיים יבדקו שזה אתה ולא מישהו לידך. הקול לא יוצא מהטלפון, ונשמר רק אם תשמור את ההקלטה לאימון.")
                        .font(.footnote).foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                    transcriberStatus
                }
            }
        }
    }

    /// The choice of who reads, with how often each was right by the person's
    /// marks. Another one chosen right after a clip reads that clip again.
    @ViewBuilder private var whoReads: some View {
        let readers = coach.readers
        if readers.count > 1 {
            VStack(spacing: 4) {
                Menu {
                    Picker("מי קורא", selection: Binding(get: { coach.reader }, set: { choose($0) })) {
                        ForEach(readers, id: \.self) { r in
                            let v = coach.verdicts(r)
                            Text(name(r) + (v.total > 0 ? " · צדק \(v.right) מתוך \(v.total)" : "")).tag(r)
                        }
                    }
                } label: {
                    Label("מי קורא: \(name(coach.reader))", systemImage: "chevron.up.chevron.down")
                }
                .font(.callout)
                .disabled(camera.recording || coach.pending > 0 || coach.training)
                if tested != nil, taught == nil {
                    Text("אם תבחר מודל אחר, הוא יקרא שוב את אותה הקלטה.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
            }
        }
    }

    private func name(_ reader: Coach.Reader) -> String {
        switch reader {
        case let .computer(id): return coach.deep?.all.first { $0.id == id }?.name ?? "מודל מהמחשב"
        case .ready: return "הקורא המוכן"
        case let .phone(version):
            if let version { return "המודל מהטלפון, גרסה \(version)" }
            return "המודל מהטלפון" + (coach.model.map { ", גרסה \($0.version)" } ?? "")
        }
    }

    private func choose(_ reader: Coach.Reader) {
        let clip = taught == nil ? tested : nil
        coach.choose(reader)
        guard let clip, coach.reader == reader else { return }
        clearReading()
        coach.again(clip) { outcome in
            // Not over what was said, or opened, in the meantime.
            guard mode == .test, coach.reader == reader, tested == nil else { return }
            show(outcome)
        }
    }

    /// The transcriber: missing, loading, or failed to load.
    @ViewBuilder private var transcriberStatus: some View {
        if !Transcriber.isBundled {
            Text(mode == .script ? "בגרסה הזו אין מודל תמלול, אז הטלפון לא יכול למצוא איפה אתה בטקסט: תכתוב בעצמך מה אמרת."
                 : "בגרסה הזו אין מודל תמלול: תכתוב בעצמך מה אמרת.")
                .font(.footnote).foregroundStyle(.orange)
        } else if transcriber.state == .loading {
            HStack(spacing: 8) {
                ProgressView()
                Text("טוען את מודל התמלול… בפעם הראשונה אחרי עדכון זה יכול לקחת כמה דקות.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        } else if transcriber.state == .failed {
            Button("לא הצלחתי לטעון את מודל התמלול. לנסות שוב") { Task { try? await transcriber.load() } }
                .font(.footnote)
        }
    }

    @ViewBuilder private var deleteLast: some View {
        if let last {
            Button("מחק את האחרונה", role: .destructive) {
                coach.delete(last)
                self.last = nil
                message = "נמחקה: \(last.text)"
            }
            .font(.callout)
            .disabled(camera.recording)
        }
    }

    /// Right or wrong, for the reading on screen; the chart is drawn from these.
    @ViewBuilder private var judge: some View {
        if let verdict {
            HStack {
                Label(verdict.right ? "סימנת: צדק" : "סימנת: טעה",
                      systemImage: verdict.right ? "checkmark.circle.fill" : "xmark.circle.fill")
                    .foregroundStyle(verdict.right ? .green : .red)
                Spacer()
                if taught == nil {
                    Button("בטל סימון") {
                        coach.undoJudgment(verdict)
                        self.verdict = nil
                    }
                }
            }
            .font(.callout)
            if let tested, let reading {
                TeachView(clip: tested, reading: reading, right: verdict.right, taught: $taught)
            }
        } else if coach.model != nil || deepModel != nil || reading?.stock != nil {
            // What the model wrote is what counts: reading anything is the aim.
            // The closest sentence from the list only when there is no such
            // text, or when the model is sure of it (ReadingView).
            Text(reading?.whisper?.said != nil ? "מה שכתוב למעלה נכון, כל המשפט?"
                 : reading?.sure == true ? "זה המשפט שאמרת?"
                 : reading?.personal == false ? "מה שהקורא כתב נכון, כל המשפט?"
                 : reading?.free?.isEmpty == false ? "מה שהמודל כתב נכון, כל המשפט?" : "המשפט מהרשימה נכון?")
                .font(.headline)
            HStack(spacing: 12) {
                Button { verdict = coach.judge(right: true, whisper: reading?.whisper?.said != nil) } label: {
                    Label("צדק", systemImage: "checkmark")
                        .frame(maxWidth: .infinity, minHeight: 44)
                }
                .buttonStyle(.borderedProminent).tint(.green)
                Button { verdict = coach.judge(right: false, whisper: reading?.whisper?.said != nil) } label: {
                    Label("טעה", systemImage: "xmark")
                        .frame(maxWidth: .infinity, minHeight: 44)
                }
                .buttonStyle(.borderedProminent).tint(.red)
            }
            .font(.headline)
        }
    }

    /// Why a model takes long to load, if it is known.
    private var heldUp: String {
        coach.waitsForMemory ? " מחכה שיתפנה זיכרון בטלפון." : transcriber.state == .loading ? " גם מודל התמלול נטען עכשיו, וזה מאט." : ""
    }

    /// The model from the computer that reads in this mode, if any.
    private var deepModel: DeepModels.Model? { mode == .test ? coach.deep?.current : nil }

    @ViewBuilder private var status: some View {
        if deepModel != nil {
            EmptyView()                                       // it does not need the encoder
        } else if coach.canRecord, coach.encoderFailed {
            Button("לא הצלחתי לטעון את מודל הקריאה. לנסות שוב") { Task { try? await coach.loadEncoder() } }
                .font(.footnote)
            if mode != .test { Text("ההקלטות נשמרות גם בלעדיו.").font(.footnote).foregroundStyle(.secondary) }
        } else if coach.canRecord, !coach.encoderReady {
            HStack(spacing: 8) {
                ProgressView()
                Text("מכין את מודל הקריאה…" + heldUp + (mode == .test ? "" : " אפשר להקליט בינתיים, הכול נשמר."))
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
        if !coach.canRecord {
            Text(Encoder.isBundled ? "אין גישה לאחסון בטלפון." : "בגרסה הזו אין מודל קריאה.")
                .font(.footnote).foregroundStyle(.secondary)
        }
        if mode == .test {
            if let deep = coach.deep, let m = deep.current {
                let v = coach.verdicts(model: m.id)
                Text("אומן במחשב על \(m.clips) הקלטות" + (v.total > 0 ? " · לפי הסימון שלך: צדק \(v.right) מתוך \(v.total)" : ""))
                    .font(.footnote).foregroundStyle(.secondary)
                let w = coach.verdicts(model: m.id, whisper: true)
                if w.total > 0 {
                    Text("בלחישה, עם הקול: צדק \(w.right) מתוך \(w.total)").font(.footnote).foregroundStyle(.secondary)
                }
                if deep.state == .loading {
                    HStack(spacing: 8) {
                        ProgressView()
                        Text("טוען את המודל… בפעם הראשונה אחרי עדכון זה יכול לקחת כמה דקות.")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                } else if deep.state == .failed {
                    Button("לא הצלחתי לטעון את המודל. לנסות שוב") { useReader() }.font(.footnote)
                }
            } else if case let .phone(version) = coach.reader, let m = coach.metrics.last(where: { $0.version == version ?? coach.model?.version }) {
                let v = coach.verdicts(version: m.version)
                Text("מודל גרסה \(m.version), אומן על \(m.trainCount) הקלטות"
                     + (v.total > 0 ? " · לפי הסימון שלך: צדק \(v.right) מתוך \(v.total)" : ""))
                    .font(.footnote).foregroundStyle(.secondary)
            } else if coach.hasStock {
                let v = coach.verdicts(model: Coach.stockReader)
                Text("קורא מוכן, שלא אומן עליך" + (v.total > 0 ? " · לפי הסימון שלך: צדק \(v.right) מתוך \(v.total)" : "")
                     + (coach.model != nil ? "" : ". כדי שיהיה גם מודל אישי, הקלט לפחות \(Coach.minToTrain) משפטים ואמן. יש כרגע \(coach.trainEntries.count)."))
                    .font(.footnote).foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            } else {
                Text("עוד אין מודל. הקלט לפחות \(Coach.minToTrain) משפטים במצב הקלטה, ואז אמן בלשונית אימון. "
                     + "יש כרגע \(coach.trainEntries.count).")
                    .font(.footnote).foregroundStyle(.orange)
                    .multilineTextAlignment(.center)
            }
        }
        if mode == .test, coach.reader == .ready {
            if coach.stockState == .loading {
                HStack(spacing: 8) {
                    ProgressView()
                    Text("טוען את הקורא לאנגלית…" + heldUp)
                        .font(.footnote).foregroundStyle(.secondary)
                }
            } else if coach.stockState == .failed {
                Button("לא הצלחתי לטעון את הקורא לאנגלית. לנסות שוב") { useReader() }.font(.footnote)
            }
        }
        if coach.training {
            Text("המודל מתאמן עכשיו; הקריאה תחזור בסוף האימון.").font(.footnote).foregroundStyle(.secondary)
        }
        if coach.pending > 0 {
            HStack(spacing: 6) {
                ProgressView()
                Text("מעבד ברקע: \(coach.pending)").font(.footnote).foregroundStyle(.secondary)
            }
            if let step = coach.step {
                TimelineView(.periodic(from: step.since, by: 1)) { now in
                    let seconds = Int(now.date.timeIntervalSince(step.since))
                    Text(step.what + "…" + (seconds < 3 ? "" : " \(seconds) שניות"))
                        .font(.footnote.monospacedDigit()).foregroundStyle(.secondary)
                }
            }
        }
        if mode.aloud, camera.recording {
            Text(talk.drafts.isEmpty ? "מקשיב… דבר, ועצור כשתסיים."
                 : "מקשיב… \(talk.drafts.count) קטעים עד עכשיו. עצור כשתסיים.")
                .font(.callout).foregroundStyle(.secondary)
        }
        if !message.isEmpty { Text(message).font(.callout).foregroundStyle(.secondary) }
        if !heardLine.isEmpty {
            Text(heardLine).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        }
    }

    private var canRecord: Bool {
        coach.canRecord && camera.state == .running && !(mode == .test && coach.model == nil && deepModel == nil && !coach.hasStock)
            && !(micWanted && camera.mic != .on) && !reviewing && camera.faceOK
            && !(mode == .script && script.words.isEmpty)
    }

    /// The aloud mode: the microphone on, and the transcriber loading meanwhile.
    private func voiceOn() {
        camera.enableAudio()
        loadTranscriber()
    }

    /// The transcriber in memory, and the lip encoder out of it: the phone
    /// cannot hold both (see Coach.unloadEncoder).
    private func loadTranscriber() {
        guard Transcriber.isBundled else { return }
        coach.unloadEncoder()
        coach.deep?.unload()
        Task { try? await transcriber.load() }
    }

    /// What reads in the test mode (Coach.reader) in memory before the first
    /// clip, with the other large models out of it.
    private func useReader(after freed: Task<Void, Never>? = nil) {
        if coach.deep?.chosen == nil, !coach.training {
            let freed = freed ?? transcriber.unload()
            Task {
                await freed?.value
                _ = try? await coach.loadEncoder()
                if coach.reader == .ready { _ = try? await coach.loadStock() }
            }
        }
        guard let deep = coach.deep, let id = deep.chosen, !coach.training else { return }
        if hears {
            Task { await coach.prepareToHear(transcriber) }
            return
        }
        coach.unloadEncoder()
        transcriber.unload()
        Task { _ = try? await deep.load(id) }
    }

    /// Back to the lip encoder, if a model from the computer took its place.
    private func leaveDeep() {
        guard let deep = coach.deep, deep.state != .idle else { return }
        deep.unload()
        Task { _ = try? await coach.loadEncoder() }
    }

    /// A tap starts recording and the next tap stops it. A press held while
    /// speaking also works: releasing it after a hold stops the recording.
    /// The touch counts the moment the finger lands, not when it lifts.
    private var recordButton: some View {
        Text(buttonTitle)
            .font(.title2.bold())
            .foregroundStyle(.white)
            .frame(maxWidth: .infinity, minHeight: 64)
            .background(camera.recording ? Color.red : Color.accentColor, in: RoundedRectangle(cornerRadius: 16))
            .opacity(canRecord || armed || camera.recording ? 1 : 0.4)
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged { _ in
                    guard touchAt == nil else { return }
                    touchDown()
                }
                .onEnded { _ in touchUp() })
            .accessibilityLabel(buttonTitle)
            .accessibilityAddTraits(.isButton)
            .accessibilityAction { touchDown(); touchUp() }
    }

    private var buttonTitle: String {
        if camera.recording { return goesOn ? "הקש בסוף המשפט" : "הקש לסיום" }
        if armed { return "מתחיל כשהפה ייראה טוב (הקש לביטול)" }
        if camera.state == .running && !camera.faceOK { return "קודם שהפה ייראה טוב" }
        return "הקש ודבר"
    }

    /// Hold at least this long for the release to end the recording.
    private static let hold: TimeInterval = 0.6

    private func touchDown() {
        let now = Date()
        touchAt = now
        touchArmed = false
        if camera.recording {
            armed = false
            if goesOn { next() } else { stop() }
        } else if armed {
            armed = false
        } else {
            armed = true
            touchArmed = true
            if canRecord { start() }
        }
    }

    private func touchUp() {
        defer { touchAt = nil; touchArmed = false }
        guard touchArmed, camera.recording, !goesOn, let touchAt else { return }
        // Held while speaking: the release ends it. A short tap leaves it
        // recording until the next tap.
        let since = max(touchAt, startedAt)
        if Date().timeIntervalSince(since) >= Self.hold {
            armed = false
            stop()
        }
    }

    private func start() {
        armed = false
        clearReading()
        startedAt = Date()
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        CrashWatch.shared.doing("מקליט (\(mode.rawValue)\(whispering ? ", בלחישה" : ""))")
        if mode.aloud {
            talk.drafts = []
            talk.script = mode == .script ? script : nil
            talk.language = coach.language
            talk.at = scriptPos
            talk.lastEnd = nil
            loadTranscriber()
            camera.startRecording(pieces: { clip in addPiece(clip) })
        } else {
            camera.startRecording()
        }
    }

    /// Recording goes on after a tap, with the next sentence.
    private var goesOn: Bool { mode == .train && running }

    /// The end of a sentence, while recording one after the other: it is
    /// saved in the background, and the next one is already being recorded.
    private func next() {
        guard Date().timeIntervalSince(startedAt) >= 0.3 else { return }      // the same tap twice
        let said = sentence
        // First of all, so that the cut is where the tap was.
        camera.nextRecording { keep($0, text: said) }
        startedAt = Date()
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        sentence = coach.prompt(test: false, skip: said)
    }

    /// Ends that, without the sentence that was not finished.
    private func finish() {
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        camera.stopRecording { _ in }
    }

    private func stop() {
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        let m = mode
        if m.aloud {
            camera.stopTalking { endTalk() }
            return
        }
        // Stopped at once: nothing was said.
        if Date().timeIntervalSince(startedAt) < 0.3 {
            camera.stopRecording { _ in }
            message = "קצר מדי."
            return
        }
        let text: String? = m == .test ? nil : sentence
        camera.stopRecording { keep($0, text: text) }
        // The next sentence at once; this one is processed in the background.
        if m == .train { sentence = coach.prompt(test: false, skip: sentence) }
    }

    /// A clip that ended: saved with its sentence, or read (no text).
    private func keep(_ clip: Camera.Clip, text: String?) {
        let m = mode
        coach.enqueue(clip, text: text, whisper: whispering, ears: m == .test && hears ? transcriber : nil) { outcome in
            if m == mode { show(outcome) }
        }
    }

    /// What became of a clip.
    private func show(_ outcome: Coach.Outcome) {
        switch outcome {
        case let .saved(entry, heard):
            last = entry
            if let heard {
                message = heardNote(heard)
                heardLine = heard.measures.map(Self.heardNumbers) ?? ""
            } else {
                message = "נשמרה (\(coach.trainEntries.count) הקלטות אימון)."
            }
        case let .read(r, clip):
            clearReading()
            reading = r
            readBy = coach.reader
            tested = clip
            readingFor = nil
            if r == nil { message = "אין עדיין מודל לקריאה." }
            if let w = r?.whisper {
                message = Self.whisperNote(w)
                heardLine = w.sound.measures.map(Self.heardNumbers) ?? ""
            }
        case let .failed(t, error):
            message = Self.failure(error, text: t, reading: t == nil)
            // The same sentence again (unless another one is being said).
            if (error as? Coach.Failure) == .leftOut, let t, mode == .train, !camera.recording { sentence = t }
        }
    }
}

extension RecordView {
    /// What became of a whispered recording's sound, for the person.
    func heardNote(_ h: Coach.Heard) -> String {
        switch h.verdict {
        case .whisper?: return "נשמרה עם הלחישה (\(coach.sounds.count) לחישות עם קול)."
        case .quiet?: return "נשמרה בלי הקול: לא שמעתי לחישה. תלחש קצת חזק יותר, או במקום שקט יותר."
        case .voiced?: return "נשמרה בלי הקול: שמעתי קול רגיל, שלך או של מישהו לידך. תלחש בלי מיתרי קול."
        case .apart?: return "נשמרה בלי הקול: הצליל לא היה בזמן שהפה שלך זז. אולי מישהו אחר דיבר."
        case nil: return "נשמרה בלי הקול: המיקרופון לא הקליט אותה."
        }
    }

    /// Why the sound of a whisper did not count in a reading, if it did not.
    static func whisperNote(_ w: Coach.Whispered) -> String {
        if w.said != nil { return "" }
        let lips = "קראתי מהשפתיים בלבד: "
        if w.failed { return lips + "התמלול לא הצליח. נסה שוב." }
        if w.text != nil { return lips + "מה ששמעתי לא התאים לתנועות הפה שלך." }
        switch w.sound.verdict {
        case .quiet?: return lips + "לא שמעתי לחישה. תלחש קצת חזק יותר, או במקום שקט יותר."
        case .apart?: return lips + "הצליל לא היה בזמן שהפה שלך זז. אולי מישהו אחר דיבר."
        case nil: return lips + "המיקרופון לא הקליט."
        case .voiced? where !w.sound.withLips: return lips + "שמעתי קול, אבל לא בזמן שהפה שלך זז."
        case .whisper?, .voiced?: return lips + "לא זיהיתי מילים בלחישה."
        }
    }

    /// What Hush measured, to compare recordings (and set its limits) without
    /// the sound ever leaving the phone.
    static func heardNumbers(_ m: Hush.Measures) -> String {
        String(format: "לחישה %.0f dB מעל החדר · קול %ld%% · עם הפה %ld%% · תנועת שפתיים %.0f dB",
               m.lift, Int((m.voiced * 100).rounded()), Int((m.withMouth * 100).rounded()), m.mouth)
    }

    /// Why a clip was not saved, or not read, for the person.
    static func failure(_ error: Error, text: String?, reading: Bool = false) -> String {
        let what = text.map { "\"\($0)\": " } ?? ""
        if (error as? Coach.Failure) == .noFace {
            return what + "לא נמצאו פנים בהקלטה. נסה שוב מול המצלמה."
        } else if (error as? Coach.Failure) == .leftOut {
            return "ההקלטה נפסלה ולא נשמרה: בחלק גדול ממנה הפה לא נראה טוב. נסה שוב."
        } else if (error as? Coach.Failure) == .tooShort || (error as? Encoder.Failure) == .tooShort {
            return what + "קצר מדי."
        } else if reading {
            return "המודל לא הצליח לקרוא את ההקלטה. נסה שוב."
        } else if (error as? CocoaError)?.code == .fileWriteOutOfSpace {
            return what + "ההקלטה לא נשמרה: אין מספיק מקום פנוי בטלפון."
        }
        return what + "ההקלטה לא נשמרה."
    }

    /// A piece of the aloud session: its video is prepared and its sound
    /// transcribed while the talk goes on.
    func addPiece(_ clip: Camera.Clip) {
        CrashWatch.shared.doing("מכין קטע \(talk.drafts.count + 1) (\(clip.frames.count) פריימים)")
        let d = VoiceDraft()
        talk.drafts.append(d)
        let sound = clip.audio
        Task {
            do {
                d.prepared = try await Coach.prepared(clip)
            } catch {
                d.failure = Self.failure(error, text: nil)
            }
        }
        Task {
            defer { d.transcribing = false }
            guard Transcriber.isBundled else {
                d.note = "אין בגרסה הזו מודל תמלול: כתוב מה אמרת."
                return
            }
            // Under a quarter of a second of sound, or near silence.
            let loud = sound.isEmpty ? 0 : sqrt(sound.reduce(0) { $0 + $1 * $1 } / Float(sound.count))
            guard sound.count >= Int(AudioTap.rate / 4), loud > 0.003 else {
                d.note = "לא שמעתי קול. כתוב מה אמרת, או מחק."
                return
            }
            do {
                d.text = try await transcriber.transcribe(sound, language: talk.language)
                if d.text.isEmpty { d.note = "לא זיהיתי מילים. כתוב מה אמרת, או מחק." }
            } catch {
                d.note = "התמלול לא הצליח. כתוב מה אמרת."
            }
            if let s = talk.script { place(d, in: s) }
        }
    }

    /// The script mode: finds where in the text the piece was read and puts
    /// the text's own words in place of the transcription. Pieces come in the
    /// order they were said, so a piece that starts a word or two from where
    /// the last one ended starts right there (the transcription may have
    /// missed or added a word at the edge).
    func place(_ d: VoiceDraft, in s: Script) {
        let heard = TextNorm.normalize(d.text).split(separator: " ").map(String.init)
        guard let m = ScriptAlign.locate(heard, in: s.words, from: talk.at) else {
            talk.lastEnd = nil
            if !heard.isEmpty { d.note = "לא מצאתי את הקטע בטקסט: זה התמלול, בדוק אותו." }
            return
        }
        var start = m.start
        if let prev = talk.lastEnd, abs(start - prev) <= 2, prev < m.end { start = prev }
        d.text = s.words[start..<m.end].joined(separator: " ")
        d.fromScript = true
        d.note = nil
        talk.at = m.end
        talk.lastEnd = m.end
        // Never back: the reader may have moved it on by hand meanwhile.
        scriptPos = max(scriptPos, m.end)
    }

    /// The talk ended: its pieces' texts to check, if any.
    func endTalk() {
        CrashWatch.shared.doing("בדיקת קטעים (\(talk.drafts.count))")
        if talk.drafts.isEmpty {
            message = "לא שמעתי דיבור. דבר בקול, ונסה שוב."
        } else {
            reviewing = true
            swapModels(after: talk.drafts)
        }
    }

    /// Once every piece is transcribed, the lip encoder takes the
    /// transcriber's place, to read the pieces that are saved: the phone
    /// cannot hold both at once (build 97 was closed by iOS at 3.4 GB while
    /// both were in memory). The next session loads the transcriber again.
    func swapModels(after drafts: [VoiceDraft]) {
        Task {
            while drafts.contains(where: \.transcribing) { try? await Task.sleep(nanoseconds: 200_000_000) }
            await transcriber.unload()?.value
            // iOS takes a moment to give back what the transcriber held.
            _ = await Coach.waitForMemory(mb: 1600, seconds: 5)
            _ = try? await coach.loadEncoder()
        }
    }

    /// Saves every piece kept, each with its text as corrected.
    func saveTalk() {
        let ready = talk.drafts.filter { $0.failure == nil }
        guard talk.canSave else { return }
        var saved = 0
        for d in ready {
            guard let p = d.prepared else { continue }
            let text = d.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if let entry = try? coach.save(text: text, prepared: p) {
                last = entry
                saved += 1
            }
        }
        reviewing = false
        talk.drafts = []
        message = saved == ready.count
            ? "נשמרו \(saved) קטעים (\(coach.trainEntries.count) הקלטות אימון)."
            : "נשמרו \(saved) מתוך \(ready.count) קטעים."
    }
}

/// The pieces of one aloud session, until they are saved or thrown away.
@MainActor
final class Talk: ObservableObject {
    @Published var drafts: [VoiceDraft] = [] { didSet { watch() } }
    /// The script mode: the text, where in it the next piece is looked for,
    /// and where the last piece placed ended.
    var script: Script?
    /// The language the pieces are said in.
    var language = Language.hebrew
    var at = 0
    var lastEnd: Int?
    /// A change in any piece is a change here (for the save button).
    private var watching: [AnyCancellable] = []

    private func watch() {
        watching = drafts.map { d in
            d.objectWillChange.sink { [weak self] _ in self?.objectWillChange.send() }
        }
    }

    /// Every piece that can be saved is ready, with a text that can be saved,
    /// and at least one is.
    var canSave: Bool {
        let kept = drafts.filter { $0.failure == nil }
        return !kept.isEmpty && kept.allSatisfy {
            !$0.transcribing && $0.prepared != nil && Coach.textProblem($0.text, language: language) == nil
        }
    }
}

/// A piece said aloud, until it is saved or thrown away.
@MainActor
final class VoiceDraft: ObservableObject, Identifiable {
    @Published var text = ""
    @Published var transcribing = true
    /// Something to tell about the transcription (no sound, failed).
    @Published var note: String?
    /// The piece, ready to save (nil while it is being cut to its mouth crops).
    @Published var prepared: Coach.Prepared?
    /// Why the piece cannot be saved (the mouth was not seen well, …).
    @Published var failure: String?
    /// The text is the script's own words.
    @Published var fromScript = false
}

/// The texts of an aloud session's pieces, to correct before they are saved:
/// the model learns exactly these texts for these lip movements.
struct VoiceListSheet: View {
    @ObservedObject var talk: Talk
    let save: () -> Void
    let discard: () -> Void
    @EnvironmentObject var transcriber: Transcriber

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Text("תקן כל מילה שלא נכונה: המודל ילמד את הטקסט הזה בדיוק. מספרים כתוב במילים. קטע שלא יצא טוב, מחק.")
                        .font(.footnote).foregroundStyle(.secondary)
                    if transcriber.state == .loading {
                        HStack(spacing: 8) {
                            ProgressView()
                            Text("טוען את מודל התמלול…").foregroundStyle(.secondary)
                        }
                    }
                }
                Section {
                    ForEach(Array(talk.drafts.enumerated()), id: \.element.id) { i, d in
                        VoiceRow(number: i + 1, draft: d, language: talk.language) {
                            talk.drafts.removeAll { $0 === d }
                        }
                    }
                    .onDelete { talk.drafts.remove(atOffsets: $0) }
                }
            }
            .navigationTitle("בדוק לפני שמירה")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("מחק הכל", role: .destructive) { Keyboard.close(then: discard) }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("שמור") { Keyboard.close(then: save) }
                        .bold()
                        .disabled(!talk.canSave)
                }
            }
        }
        .interactiveDismissDisabled()
        .presentationDetents([.large])
    }
}

/// One piece: its text to correct, or why it cannot be saved.
struct VoiceRow: View {
    let number: Int
    @ObservedObject var draft: VoiceDraft
    var language = Language.hebrew
    let delete: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("קטע \(number)").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("מחק", role: .destructive, action: delete)
                    .font(.caption)
                    .buttonStyle(.borderless)
            }
            content
        }
        .padding(.vertical, 4)
    }

    @ViewBuilder private var content: some View {
        if let failure = draft.failure {
            Label(failure, systemImage: "xmark.circle")
                .foregroundStyle(.secondary)
            Text("הקטע הזה לא יישמר.").font(.footnote).foregroundStyle(.secondary)
        } else {
            if draft.transcribing {
                HStack(spacing: 8) {
                    ProgressView()
                    Text("מתמלל…").foregroundStyle(.secondary)
                }
            }
            TextField("מה אמרת", text: $draft.text, axis: .vertical)
                .environment(\.layoutDirection, language.isRTL ? .rightToLeft : .leftToRight)
                .font(.title3)
                .lineLimit(1...6)
                .disabled(draft.transcribing)
            if draft.fromScript {
                Label("מהטקסט", systemImage: "checkmark.circle").font(.footnote).foregroundStyle(.green)
            }
            if let note = draft.note { Text(note).font(.footnote).foregroundStyle(.orange) }
            if !draft.transcribing, !draft.text.isEmpty, let problem = Coach.textProblem(draft.text, language: language) {
                Text(problem).font(.footnote).foregroundStyle(.orange)
            }
            if draft.prepared == nil {
                HStack(spacing: 8) {
                    ProgressView()
                    Text("מכין את הווידאו…").font(.footnote).foregroundStyle(.secondary)
                }
            }
        }
    }
}

/// The script as a prompter: the line the reader is at, large and marked
/// (scrolled to the top when it opens; the person scrolls it after that);
/// the lines read, dimmed. The mark follows the reader as each piece is
/// placed, a few seconds behind; while recording, a tap anywhere on
/// it moves on a line at once (only the mark: the pieces are still placed by
/// their transcription). Otherwise a tap on a line moves there.
struct ScriptPrompter: View {
    let script: Script
    @Binding var position: Int
    var recording = false

    private func next(after line: Int) {
        position = line + 1 < script.lines.count ? script.lines[line + 1].words.lowerBound : script.words.count
    }

    var body: some View {
        let current = script.line(of: position) ?? 0
        let done = position >= script.words.count
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(Array(script.lines.enumerated()), id: \.offset) { i, line in
                        Text(line.text)
                            .font(i == current && !done ? .title3.bold() : .title3)
                            .foregroundStyle(i < current || done ? .secondary : .primary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(6)
                            .background(i == current && !done ? Color.accentColor.opacity(0.15) : .clear,
                                        in: RoundedRectangle(cornerRadius: 8))
                            .contentShape(Rectangle())
                            .onTapGesture {
                                if recording { next(after: current) } else { position = line.words.lowerBound }
                            }
                            .id(i)
                    }
                    if done {
                        Text("סיימת את הטקסט.").font(.callout).foregroundStyle(.green)
                    }
                }
            }
            .frame(height: 220)
            .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 12))
            // Opens at the current line; after that the person scrolls the
            // text themselves (it no longer follows the current line).
            .onAppear { proxy.scrollTo(current, anchor: .top) }
        }
    }
}

/// The script's text, pasted or typed. It stays on the phone.
struct ScriptEditor: View {
    @Binding var text: String
    var language = Language.hebrew
    @Environment(\.dismiss) private var dismiss
    @State private var draft = ""

    var body: some View {
        let problems = Script(text: draft).problems(language)
        NavigationStack {
            Form {
                Section {
                    TextEditor(text: $draft)
                        .environment(\.layoutDirection, language.isRTL ? .rightToLeft : .leftToRight)
                        .frame(minHeight: 280)
                    if !draft.isEmpty {
                        Button("מחק הכל", role: .destructive) { draft = "" }
                    }
                } footer: {
                    VStack(alignment: .leading, spacing: 6) {
                        if !problems.isEmpty {
                            Text("מילים שהמודל לא יכול ללמוד כמו שהן: \(problems.prefix(10).joined(separator: ", "))"
                                 + (problems.count > 10 ? " ועוד" : "")
                                 + (language == .hebrew ? ". כתוב מספרים במילים, ומילים בלועזית באותיות עבריות."
                                    : ". כתוב מספרים במילים, והכל באותיות אנגליות."))
                                .foregroundStyle(.orange)
                        }
                        Text("טקסט ארוך, כמו פרק מספר או כתבה. שורות נגמרות בנקודה או בירידת שורה. הטקסט נשמר רק בטלפון.")
                    }
                }
            }
            .navigationTitle("טקסט להקראה")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("ביטול") { Keyboard.close { dismiss() } } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("שמור") {
                        Keyboard.close {
                            text = draft
                            dismiss()
                        }
                    }
                    .bold()
                }
            }
            .onAppear { draft = text }
        }
    }
}

struct ReadingView: View {
    let reading: Coach.Reading
    var said: String?
    var big = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let said { Text("אמרת: \(said)").font(.footnote).foregroundStyle(.secondary) }
            if let right = reading.right {
                Label(right ? "המודל זיהה נכון" : "המודל טעה", systemImage: right ? "checkmark.seal.fill" : "xmark.seal.fill")
                    .foregroundStyle(right ? .green : .red).font(.headline)
            }
            if let whisper = reading.whisper?.text, let said = whisper.said {
                Text(whisper.known != nil ? "משפט שהמודל מכיר, לפי הלחישה והשפתיים:" : "לפי הלחישה, והשפתיים מתאימות:")
                    .font(.footnote).foregroundStyle(.secondary)
                Text(said).font(big ? .title.bold() : .title3.bold())
                if TextNorm.normalize(whisper.text) != TextNorm.normalize(said) {
                    Text("מהקול בלבד: \(whisper.text)").font(.callout)
                }
                Text("מהשפתיים בלבד: \(reading.lipsAnswer.isEmpty ? "—" : reading.lipsAnswer)").font(.callout)
            } else {
                byLips
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 12))
    }

    /// Read from the lips, without a sound or where it did not count.
    @ViewBuilder private var byLips: some View {
        Group {
            if reading.sure == true, let top = reading.closest.first {
                Text("המודל זיהה משפט שהוא מכיר:").font(.footnote).foregroundStyle(.secondary)
                Text(top.text).font(big ? .title.bold() : .title3.bold())
            }
            // English: the ready reader, trained on English talks, not on this person.
            if let stock = reading.stock {
                Text("הקורא המוכן כתב:").font(.footnote).foregroundStyle(.secondary)
                Text(stock.isEmpty ? "—" : stock).font(big ? .title.bold() : .title3.bold())
            }
            // Free reading: any sentence of real Hebrew words.
            if let free = reading.free, !free.isEmpty {
                Text(reading.sure == true ? "בלי הרשימה הוא כתב:" : "המודל כתב:").font(.footnote).foregroundStyle(.secondary)
                Text(free).font(reading.sure == true ? .headline : big ? .title.bold() : .title3.bold())
            }
            if reading.sure == false, let top = reading.closest.first {
                Text("מהמשפטים שהוא מכיר, הכי קרוב (לא בטוח):").font(.footnote).foregroundStyle(.secondary)
                Text(top.text).font(.headline)
            }
            if reading.sure == nil, let top = reading.closest.first {
                if reading.free == nil, top.p < 0.5 {
                    Label("המודל לא בטוח. אם אמרת משפט שלא ברשימה, הוא לא יכול לבחור אותו: תסתכל על מה שהמודל ראה.",
                          systemImage: "questionmark.circle")
                        .font(.footnote).foregroundStyle(.orange)
                }
                Text(top.p < 0.5 ? "מהרשימה, הכי קרוב (לא בטוח):" : "המשפט הקרוב ברשימה:")
                    .font(.footnote).foregroundStyle(.secondary)
                Text(top.text).font(reading.free == nil ? (big ? .title.bold() : .title3.bold()) : .headline)
            }
            if !reading.personal {
                EmptyView()
            } else if reading.sounds {
                // Sounds, in Latin letters: left to right.
                HStack(spacing: 4) {
                    Text("הצלילים שהמודל ראה:")
                    Text(reading.text.isEmpty ? "—" : reading.text).environment(\.layoutDirection, .leftToRight)
                }
                .font(.callout)
            } else {
                Text("האותיות שהמודל ראה: \(reading.text.isEmpty ? "—" : reading.text)")
                    .font(.callout)
            }
            if reading.sure == nil, reading.closest.count > 1 {
                Text("עוד אפשרויות מהרשימה:").font(.footnote).foregroundStyle(.secondary)
                ForEach(Array(reading.closest.enumerated()), id: \.offset) { i, r in
                    HStack {
                        Text("\(i + 1). \(r.text)")
                        Spacer()
                        Text("\(Int((r.p * 100).rounded()))%").monospacedDigit().foregroundStyle(.secondary)
                    }
                    .font(.callout)
                }
            }
        }
    }
}
