import LipKit
import SwiftUI

/// The one camera screen. Three modes:
/// - Recording: a training sentence to say; saved for training.
/// - Test: a sentence the model never trains on; saved, and the screen shows
///   what the model read and whether it was right (this is the score).
/// - Free: say any sentence; the screen shows what the model read. Nothing
///   is kept.
/// One screen (not one per tab) so that there is only ever one camera picture.
struct RecordView: View {
    enum Mode: String, CaseIterable, Identifiable {
        case train = "הקלטה", test = "מבחן", free = "חופשי"
        var id: Self { self }
    }

    @EnvironmentObject var coach: Coach
    @EnvironmentObject var camera: Camera
    @State private var mode = Mode.train
    @State private var sentence = ""
    @State private var busy = false
    @State private var message = ""
    @State private var reading: Coach.Reading?
    @State private var last: Coach.Entry?

    var body: some View {
        ScrollView {
            VStack(spacing: 14) {
                Picker("מצב", selection: $mode) {
                    ForEach(Mode.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .disabled(camera.recording || busy)

                ZStack(alignment: .topLeading) {
                    CameraPreview(session: camera.session)
                        .frame(maxWidth: .infinity)
                        .frame(height: 240)
                        .clipShape(RoundedRectangle(cornerRadius: 16))
                    Label(camera.faceFound ? "רואה את הפנים" : "לא רואה פנים",
                          systemImage: camera.faceFound ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                        .font(.footnote.bold())
                        .padding(8)
                        .background(.ultraThinMaterial, in: Capsule())
                        .foregroundStyle(camera.faceFound ? .green : .orange)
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

                Button(action: toggle) {
                    Text(camera.recording ? "סיום" : busy ? "מעבד…" : mode == .free ? "דבר" : "הקלטה")
                        .font(.title2.bold())
                        .frame(maxWidth: .infinity, minHeight: 56)
                }
                .buttonStyle(.borderedProminent)
                .tint(camera.recording ? .red : .accentColor)
                .disabled(busy || !coach.canRecord || !coach.encoderReady || camera.state != .running
                          || (mode == .free && coach.model == nil))

                status

                if let reading { ReadingView(reading: reading, big: mode != .train) }
            }
            .padding()
        }
        .navigationTitle("מצלמה")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            if sentence.isEmpty { sentence = coach.prompt(test: mode == .test) }
            camera.autoStop = { if camera.recording { toggle() } }
            camera.start()
        }
        .onChange(of: mode) { _, m in
            reading = nil
            message = ""
            last = nil
            sentence = m == .free ? "" : coach.prompt(test: m == .test)
        }
    }

    @ViewBuilder private var prompt: some View {
        switch mode {
        case .train, .test:
            Text(mode == .test ? "משפט מבחן (המודל לא מתאמן עליו). תגיד בלי קול:" : "תגיד בלי קול:")
                .font(.subheadline).foregroundStyle(.secondary)
            Text(sentence)
                .font(.system(size: 30, weight: .bold))
                .multilineTextAlignment(.center)
                .minimumScaleFactor(0.5)
                .frame(minHeight: 70)
            HStack {
                Button("משפט אחר") { sentence = coach.prompt(test: mode == .test, skip: sentence) }
                    .disabled(camera.recording || busy)
                Spacer()
                if let last {
                    Button("מחק את האחרונה", role: .destructive) {
                        coach.delete(last)
                        self.last = nil
                        reading = nil
                        message = "נמחקה."
                    }
                    .disabled(camera.recording || busy)
                }
            }
            .font(.callout)
        case .free:
            Text("תגיד בלי קול משפט מהרשימה, והמודל יכתוב מה הוא חושב שאמרת. שום דבר לא נשמר.")
                .font(.subheadline).foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(minHeight: 70)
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
                Text("מודל גרסה \(m.version), אומן על \(m.trainCount) הקלטות"
                     + (m.test?.sentenceAccuracy.map { " · במבחן: \(Int(($0 * 100).rounded()))% משפטים נכונים" } ?? ""))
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
        if !message.isEmpty { Text(message).font(.callout).foregroundStyle(.secondary) }
    }

    private func toggle() {
        if !camera.recording {
            reading = nil
            message = ""
            camera.startRecording()
            return
        }
        busy = true
        let m = mode
        let text = sentence
        let started = Date()
        camera.stopRecording { clip in
            Task {
                defer { busy = false }
                do {
                    let f = try await coach.features(clip)
                    let took = String(format: "%.1f", Date().timeIntervalSince(started))
                    if m == .free {
                        reading = coach.read(f)
                        message = reading == nil ? "אין עדיין מודל לקריאה." : "עיבוד \(took) שנ׳"
                        return
                    }
                    reading = try coach.add(text: text, features: f)
                    last = coach.entries.last
                    let n = coach.entries.filter { $0.isTest == (m == .test) }.count
                    message = "נשמרה (\(n) \(m == .test ? "הקלטות מבחן" : "הקלטות אימון")) · עיבוד \(took) שנ׳"
                    sentence = coach.prompt(test: m == .test, skip: text)
                } catch Coach.Failure.noFace {
                    message = "לא נמצאו פנים בהקלטה. נסה שוב מול המצלמה."
                } catch Coach.Failure.tooShort, Encoder.Failure.tooShort {
                    message = "קצר מדי. נסה שוב."
                } catch {
                    message = "ההקלטה לא נשמרה. נסה שוב."
                }
            }
        }
    }
}

struct ReadingView: View {
    let reading: Coach.Reading
    var big = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let right = reading.right {
                Label(right ? "המודל זיהה נכון" : "המודל טעה", systemImage: right ? "checkmark.seal.fill" : "xmark.seal.fill")
                    .foregroundStyle(right ? .green : .red).font(.headline)
            }
            if let top = reading.closest.first {
                Text("המשפט הקרוב ביותר:").font(.footnote).foregroundStyle(.secondary)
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
