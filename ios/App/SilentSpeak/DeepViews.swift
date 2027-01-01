import LipKit
import SwiftUI
import UniformTypeIdentifiers

// What the person sees of the models from the computer (DeepModels).

extension Coaches {
    /// Takes in a model file from the computer, and leaves in `notice` what to
    /// tell the person.
    func open(_ url: URL, transcriber: Transcriber) async {
        defer { DeepModels.deleteCopy(url) }
        guard !opening else { return }
        opening = true
        defer { opening = false }
        use(.hebrew)                                          // these models read Hebrew
        guard current.language == .hebrew, !current.training, current.deep?.scoring == nil else {
            notice = "האפליקציה עסוקה עכשיו באימון או בבדיקה. נסה שוב כשזה ייגמר."
            return
        }
        guard let deep = current.deep else {
            notice = "הגרסה הזו של האפליקציה לא יודעת לקרוא מודלים מהמחשב."
            return
        }
        // One large model in memory at a time.
        transcriber.unload()
        current.unloadEncoder()
        do {
            let m = try await deep.add(url)
            notice = "\"\(m.name)\" נוסף, והוא יקרא מעכשיו במצב מבחן. הוא שמור מוצפן בטלפון, אז אפשר למחוק את הקובץ עצמו."
        } catch is ModelError {
            notice = "זה לא קובץ של מודל שהגרסה הזו של האפליקציה יודעת לקרוא."
        } catch DeepModels.Failure.badFile {
            notice = "זה לא קובץ של מודל שהגרסה הזו של האפליקציה יודעת לקרוא."
        } catch {
            notice = "לא הצלחתי להוסיף את המודל. השאר את האפליקציה פתוחה ונסה שוב."
        }
    }
}

/// Opens model files with the app (from Files, AirDrop, a message), and shows
/// on any screen that a file is being checked and how it went.
struct OpensModels: ViewModifier {
    @EnvironmentObject var coaches: Coaches
    @EnvironmentObject var transcriber: Transcriber

    func body(content: Content) -> some View {
        content
            .onOpenURL { url in
                guard url.isFileURL else { return WindowRequest.shared.opened(by: url) }
                Task { await coaches.open(url, transcriber: transcriber) }
            }
            .overlay(alignment: .top) {
                if coaches.opening {
                    HStack(spacing: 8) {
                        ProgressView()
                        Text("בודק את המודל ושומר אותו… מיד אחרי עדכון של האפליקציה זה יכול לקחת כמה דקות.")
                            .font(.footnote)
                    }
                    .padding(12)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
                    .padding()
                }
            }
            .alert("מודל מהמחשב", isPresented: Binding(get: { coaches.notice != nil }, set: { if !$0 { coaches.notice = nil } })) {
                Button("סגור", role: .cancel) {}
            } message: {
                Text(coaches.notice ?? "")
            }
    }
}

/// The training tab's part on models from the computer.
struct DeepSection: View {
    let deep: DeepModels
    @EnvironmentObject var coach: Coach
    @EnvironmentObject var coaches: Coaches
    @EnvironmentObject var transcriber: Transcriber
    @State private var picking = false

    var body: some View {
        Section {
            ForEach(deep.all) { DeepRow(model: $0, deep: deep) }
            Button("הוסף מודל מקובץ") { picking = true }
                .disabled(coach.training || coaches.opening || deep.scoring != nil)
                .fileImporter(isPresented: $picking, allowedContentTypes: [.data]) { result in
                    guard case let .success(url) = result else { return }
                    Task { await coaches.open(url, transcriber: transcriber) }
                }
        } header: {
            Text("מודלים מהמחשב")
        } footer: {
            Text("מודל שאומן במחשב על ההקלטות שלך, בקובץ lips. הוא נשמר מוצפן ורק בטלפון. במצב מבחן בוחרים מי קורא. "
                 + "מודל הבסיס שבתוך האפליקציה הוא ViSpeR של TII (Narayan ואחרים, 2024), דחוס ל־8 ביט, "
                 + "ברישיון CC BY-NC 2.0: לשימוש לא מסחרי. המילים: מכתוביות של OpenSubtitles.org.")
        }
    }
}

/// One model from the computer: what it learned from, and how it reads.
struct DeepRow: View {
    let model: DeepModels.Model
    let deep: DeepModels
    @EnvironmentObject var coach: Coach
    @EnvironmentObject var transcriber: Transcriber
    @State private var deleting = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(model.name).font(.headline)
            Text("\(model.clips) הקלטות (\(String(format: "%.1f", model.minutes)) דק׳) · אומן ב־\(day)")
                .font(.footnote).foregroundStyle(.secondary)
            let v = coach.verdicts(model: model.id)
            if v.total > 0 {
                Text("לפי הסימון שלך: צדק \(v.right) מתוך \(v.total)").font(.callout)
            }
            if let s = model.score {
                Text("הקלטות המבחן שלך (\(s.clips)): משפט נכון מהרשימה \(pct(s.picked)) · תמלול חופשי: שגיאות מילים \(pct(s.words))")
                    .font(.callout)
            }
            if let scoring = deep.scoring, scoring.id == model.id {
                ProgressView(value: scoring.done)
            } else {
                HStack {
                    if !coach.testEntries.isEmpty {
                        Button("בדוק על הקלטות המבחן") {
                            transcriber.unload()
                            coach.unloadEncoder()
                            Task { await deep.score(model.id, tests: coach.testEntries, known: coach.candidates) }
                        }
                    }
                    Spacer()
                    Button("מחק", role: .destructive) { deleting = true }
                        .confirmationDialog("למחוק את \"\(model.name)\" מהטלפון?", isPresented: $deleting, titleVisibility: .visible) {
                            Button("מחק את המודל", role: .destructive) { deep.delete(model) }
                        }
                }
                .font(.callout)
                .buttonStyle(.borderless)
                .disabled(coach.training || coach.pending > 0 || deep.scoring != nil)
            }
        }
        .padding(.vertical, 2)
    }

    /// 2026-12-25 as 25.12.2026.
    private var day: String { model.trained.split(separator: "-").reversed().joined(separator: ".") }

    private func pct(_ x: Double) -> String { "\(Int((x * 100).rounded()))%" }
}
