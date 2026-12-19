import SwiftUI
import UIKit

struct SelfTestView: View {
    @StateObject private var test = SelfTest()
    @Environment(\.scenePhase) private var phase
    @State private var recordings = 100
    @State private var minutes = 5.0

    var body: some View {
        Form {
            Section {
                Text("הבדיקה מאמנת מודל אישי בתוך הטלפון על הקלטות של דובר אמיתי (GRID, באנגלית) ובודקת אותו על 100 הקלטות אחרות. כך נדע אם אפשר לאמן את המודל שלך ישירות באייפון.")
                    .font(.callout)
            }
            Section("הגדרות") {
                Picker("מספר הקלטות לאימון", selection: $recordings) {
                    ForEach([20, 50, 100, 200], id: \.self) { Text("\($0)").tag($0) }
                }
                Picker("זמן מקסימלי", selection: $minutes) {
                    Text("דקה").tag(1.0)
                    Text("5 דקות").tag(5.0)
                    Text("10 דקות").tag(10.0)
                }
            }
            .disabled(test.running)
            Section {
                if test.running {
                    ProgressView(value: test.progress)
                    Text(test.status).font(.footnote).monospacedDigit()
                    Button("עצור", role: .destructive) { test.stop() }
                } else {
                    Button("התחל בדיקה") {
                        UIApplication.shared.isIdleTimerDisabled = true
                        test.run(recordings: recordings, seconds: minutes * 60)
                    }
                    if test.failed { Text(test.status).foregroundStyle(.red).textSelection(.enabled) }
                }
            }
            ForEach(test.results) { r in
                Section("\(r.recordings) הקלטות") {
                    row("משפט נכון מתוך רשימה", percent(r.sentence))
                    row("שגיאות במילים", percent(r.wer))
                    row("שגיאות באותיות", percent(r.cer))
                    row("זמן אימון", String(format: "%.0f שניות", r.seconds))
                    row("צעדים", "\(r.steps) (\(String(format: "%.0f", 1000 * r.seconds / Double(max(r.steps, 1)))) מ\"ש לצעד)")
                    row("מעבד", r.device)
                    ForEach(Array(r.examples.enumerated()), id: \.offset) { _, e in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(e.0).font(.footnote)
                            Text(e.1).font(.footnote).foregroundStyle(.secondary)
                        }
                        .environment(\.layoutDirection, .leftToRight)
                    }
                }
            }
        }
        .navigationTitle("בדיקת אימון")
        .onChange(of: test.running) { _, running in
            if !running { UIApplication.shared.isIdleTimerDisabled = false }
        }
        .onChange(of: phase) { _, p in
            // iOS ends apps that use the GPU in the background.
            if p == .background, test.running {
                Diagnostics.stage("האפליקציה עברה לרקע")
                test.stop()
            }
        }
    }

    private func row(_ title: String, _ value: String) -> some View {
        LabeledContent(title) { Text(value).monospacedDigit() }
    }

    private func percent(_ v: Double) -> String { String(format: "%.1f%%", 100 * v) }
}
