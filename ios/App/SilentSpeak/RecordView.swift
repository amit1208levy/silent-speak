import LipKit
import SwiftUI
import UIKit

/// The one camera screen. Two modes:
/// - Recording: a training sentence to say; saved for training.
/// - Test: say whatever you choose; the screen shows what the model read and
///   you mark it right or wrong. Only that verdict is kept (the chart of
///   progress is drawn from it); the clip is not.
/// One screen (not one per tab) so that there is only ever one camera picture.
/// Tap to start and tap again at the end of the sentence; the next sentence
/// appears at once and the clip is processed in the background.
struct RecordView: View {
    enum Mode: String, CaseIterable, Identifiable {
        case train = "הקלטה", test = "מבחן"
        var id: Self { self }
    }

    @EnvironmentObject var coach: Coach
    @EnvironmentObject var camera: Camera
    /// Shows the mouth crop the reading model sees, to check it is centred and steady.
    @AppStorage("showMouth") private var showMouth = false
    /// Tapping the mouth view switches it to the whole frame with the points.
    @State private var showPoints = false
    // Kept when iOS closes the app in the background (it does, to free
    // memory), so coming back shows the same mode and sentence.
    @SceneStorage("record.mode") private var mode = Mode.train
    @SceneStorage("record.sentence") private var sentence = ""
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
                    if camera.state == .denied {
                        Text("אין גישה למצלמה. אפשר לתת אותה בהגדרות ← Silent Speak.")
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
        .navigationBarTitleDisplayMode(.inline)
        // Asked for while the mouth was not yet seen well: start as soon as it is.
        .onChange(of: canRecord) { _, can in
            if can, armed, !camera.recording { start() }
        }
        .onDisappear { armed = false }
        .onAppear {
            camera.showMouth = showMouth
            camera.showPoints = showPoints
            if sentence.isEmpty, mode == .train { sentence = coach.prompt(test: false) }
            camera.autoStop = { armed = false; if camera.recording { stop() } }
            camera.start()
        }
        .onChange(of: showMouth) { _, on in camera.showMouth = on }
        .onChange(of: mode) { _, m in
            reading = nil
            message = ""
            last = nil
            verdict = nil
            sentence = m == .train ? coach.prompt(test: false) : ""
        }
    }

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
            Text("תגיד בלי קול:")
                .font(.subheadline).foregroundStyle(.secondary)
            Text(sentence)
                .font(.system(size: 30, weight: .bold))
                .multilineTextAlignment(.center)
                .minimumScaleFactor(0.5)
                .frame(minHeight: 70)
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
        case .test:
            Text("תגיד בלי קול מה שאתה רוצה. המודל יכתוב מה הוא חושב שאמרת, ואתה תסמן אם הוא צדק או טעה. ההקלטה עצמה לא נשמרת.")
                .font(.subheadline).foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(minHeight: 70)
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
                Button("בטל סימון") {
                    coach.undoJudgment(verdict)
                    self.verdict = nil
                }
            }
            .font(.callout)
        } else if coach.model != nil {
            Text("המודל צדק?").font(.headline)
            HStack(spacing: 12) {
                Button { verdict = coach.judge(right: true) } label: {
                    Label("צדק", systemImage: "checkmark")
                        .frame(maxWidth: .infinity, minHeight: 44)
                }
                .buttonStyle(.borderedProminent).tint(.green)
                Button { verdict = coach.judge(right: false) } label: {
                    Label("טעה", systemImage: "xmark")
                        .frame(maxWidth: .infinity, minHeight: 44)
                }
                .buttonStyle(.borderedProminent).tint(.red)
            }
            .font(.headline)
        }
    }

    @ViewBuilder private var status: some View {
        if coach.canRecord, coach.encoderFailed {
            Button("לא הצלחתי לטעון את מודל הקריאה. לנסות שוב") { Task { try? await coach.loadEncoder() } }
                .font(.footnote)
        } else if coach.canRecord, !coach.encoderReady {
            HStack(spacing: 8) {
                ProgressView()
                Text("מכין את מודל הקריאה… בפעם הראשונה אחרי התקנה זה יכול לקחת עד דקה.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
        if !coach.canRecord {
            Text(Encoder.isBundled ? "אין גישה לאחסון בטלפון." : "בגרסה הזו אין מודל קריאה.")
                .font(.footnote).foregroundStyle(.secondary)
        }
        if mode != .train {
            if let m = coach.metrics.last {
                let v = coach.verdicts(version: m.version)
                Text("מודל גרסה \(m.version), אומן על \(m.trainCount) הקלטות"
                     + (v.total > 0 ? " · לפי הסימון שלך: צדק \(v.right) מתוך \(v.total)" : ""))
                    .font(.footnote).foregroundStyle(.secondary)
            } else {
                Text("עוד אין מודל. הקלט לפחות \(Coach.minToTrain) משפטים במצב הקלטה, ואז אמן בלשונית אימון. "
                     + "יש כרגע \(coach.trainEntries.count).")
                    .font(.footnote).foregroundStyle(.orange)
                    .multilineTextAlignment(.center)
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
        }
        if !message.isEmpty { Text(message).font(.callout).foregroundStyle(.secondary) }
    }

    private var canRecord: Bool {
        coach.canRecord && camera.state == .running && !(mode == .test && coach.model == nil) && camera.faceOK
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
        if camera.recording { return "הקש לסיום" }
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
            stop()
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
        guard touchArmed, camera.recording, let touchAt else { return }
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
        reading = nil
        verdict = nil
        message = ""
        startedAt = Date()
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        camera.startRecording()
    }

    private func stop() {
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        // Stopped at once: nothing was said.
        if Date().timeIntervalSince(startedAt) < 0.3 {
            camera.stopRecording { _ in }
            message = "קצר מדי."
            return
        }
        let m = mode
        let text: String? = m == .test ? nil : sentence
        camera.stopRecording { clip in
            coach.enqueue(clip, text: text) { outcome in
                guard m == mode else { return }
                switch outcome {
                case let .saved(entry, _):
                    last = entry
                    message = "נשמרה (\(coach.trainEntries.count) הקלטות אימון)."
                case let .read(r):
                    reading = r
                    readingFor = nil
                    verdict = nil
                    if r == nil { message = "אין עדיין מודל לקריאה." }
                case let .failed(t, error):
                    let what = t.map { "\"\($0)\": " } ?? ""
                    if (error as? Coach.Failure) == .noFace {
                        message = what + "לא נמצאו פנים בהקלטה. נסה שוב מול המצלמה."
                    } else if (error as? Coach.Failure) == .leftOut {
                        message = "ההקלטה נפסלה ולא נשמרה: בחלק גדול ממנה הפה לא נראה טוב. נסה שוב."
                        // The same sentence again.
                        if let t, m == .train { sentence = t }
                    } else if (error as? Coach.Failure) == .tooShort || (error as? Encoder.Failure) == .tooShort {
                        message = what + "קצר מדי."
                    } else {
                        message = what + "ההקלטה לא נשמרה."
                    }
                }
            }
        }
        // The next sentence at once; this one is processed in the background.
        if m == .train { sentence = coach.prompt(test: false, skip: sentence) }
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
            if let top = reading.closest.first {
                if top.p < 0.5 {
                    Label("המודל לא בטוח. אם אמרת משפט שלא ברשימה, הוא לא יכול לבחור אותו: תסתכל על האותיות.",
                          systemImage: "questionmark.circle")
                        .font(.footnote).foregroundStyle(.orange)
                }
                Text(top.p < 0.5 ? "הניחוש הקרוב ביותר:" : "המשפט הקרוב ביותר:").font(.footnote).foregroundStyle(.secondary)
                Text(top.text).font(big ? .title.bold() : .title3.bold())
            }
            Text("האותיות שהמודל ראה: \(reading.text.isEmpty ? "—" : reading.text)")
                .font(.callout)
            if reading.closest.count > 1 {
                Text("עוד אפשרויות:").font(.footnote).foregroundStyle(.secondary)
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
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 12))
    }
}
