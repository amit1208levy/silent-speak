import LipKit
import SwiftUI

/// Record a sentence: training sentences on one tab, test sentences on the
/// other. Tap to start, say the sentence (no voice needed), tap to stop.
struct RecordView: View {
    let test: Bool
    @EnvironmentObject var coach: Coach
    @EnvironmentObject var camera: Camera
    @State private var sentence = ""
    @State private var busy = false
    @State private var message = ""
    @State private var reading: Coach.Reading?
    @State private var last: Coach.Entry?
    @State private var startedAt: Date?
    @State private var visible = false

    var body: some View {
        VStack(spacing: 14) {
            ZStack(alignment: .topLeading) {
                Group {
                    // Only the tab on screen shows the camera: a session feeds one picture.
                    if visible { CameraPreview(session: camera.session) } else { Color.black }
                }
                    .frame(maxWidth: .infinity)
                    .frame(height: 260)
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

            Text(test ? "משפט למבחן (לא מתאמנים עליו)" : "תגיד בלי קול:")
                .font(.subheadline).foregroundStyle(.secondary)
            Text(sentence)
                .font(.system(size: 30, weight: .bold))
                .multilineTextAlignment(.center)
                .minimumScaleFactor(0.5)
                .frame(minHeight: 80)

            Button(action: toggle) {
                Text(camera.recording ? "סיום" : busy ? "מעבד…" : "הקלטה")
                    .font(.title2.bold())
                    .frame(maxWidth: .infinity, minHeight: 56)
            }
            .buttonStyle(.borderedProminent)
            .tint(camera.recording ? .red : .accentColor)
            .disabled(busy || !coach.canRecord || !coach.encoderReady || camera.state != .running)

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

            HStack {
                Button("משפט אחר") { sentence = coach.prompt(test: test, skip: sentence) }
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

            if !message.isEmpty { Text(message).font(.callout).foregroundStyle(.secondary) }
            if let reading { ReadingView(reading: reading) }
            if !coach.canRecord {
                Text(Encoder.isBundled ? "אין גישה לאחסון בטלפון." : "בגרסה הזו אין מודל קריאה; ההקלטה תיפתח בגרסה הבאה.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
        .padding()
        .navigationTitle(test ? "מבחן" : "הקלטה")
        .onDisappear { visible = false }
        .onAppear {
            visible = true
            if sentence.isEmpty { sentence = coach.prompt(test: test) }
            camera.autoStop = { if camera.recording { toggle() } }
            camera.start()
        }
    }

    private func toggle() {
        if !camera.recording {
            reading = nil
            message = ""
            startedAt = Date()
            camera.startRecording()
            return
        }
        busy = true
        let text = sentence
        let started = Date()
        camera.stopRecording { clip in
            Task {
                defer { busy = false }
                do {
                    let f = try await coach.features(clip)
                    reading = try coach.add(text: text, features: f)
                    last = coach.entries.last
                    let n = coach.entries.filter { $0.isTest == test }.count
                    let took = Date().timeIntervalSince(started)
                    message = "נשמרה (\(n) \(test ? "הקלטות מבחן" : "הקלטות אימון")) · עיבוד \(String(format: "%.1f", took)) שנ׳"
                    sentence = coach.prompt(test: test, skip: text)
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

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let right = reading.right {
                Label(right ? "המודל זיהה נכון" : "המודל טעה", systemImage: right ? "checkmark.seal.fill" : "xmark.seal.fill")
                    .foregroundStyle(right ? .green : .red).font(.headline)
            }
            Text("המודל קרא: \(reading.text.isEmpty ? "—" : reading.text)").font(.callout)
            ForEach(Array(reading.closest.enumerated()), id: \.offset) { i, r in
                HStack {
                    Text("\(i + 1). \(r.text)")
                    Spacer()
                    Text("\(Int((r.p * 100).rounded()))%").monospacedDigit().foregroundStyle(.secondary)
                }
                .font(.callout)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 12))
    }
}
