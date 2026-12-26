import LipKit
import SwiftUI

/// Train the personal model on the phone and see how each version does: by
/// the person's own verdicts in the test tab, and on the test sentences.
struct TrainView: View {
    @EnvironmentObject var coach: Coach
    @EnvironmentObject var coaches: Coaches
    @EnvironmentObject var transcriber: Transcriber
    @State private var minutes = 5.0
    @State private var confirmErase = false
    @State private var confirmOld = false
    @State private var fromScratch = false
    @State private var confirmMouths = false
    @State private var confirmSounds = false
    @State private var exporting = false
    @State private var exported: ExportedFiles?
    @State private var exportNote: String?

    var body: some View {
        Form {
            Section {
                Picker("שפה", selection: Binding(get: { coach.language }, set: { coaches.use($0) })) {
                    Text("עברית").tag(Language.hebrew)
                    Text("English").tag(Language.english)
                }
                .pickerStyle(.segmented)
                .disabled(!coaches.canSwitch)
            } footer: {
                Text("לכל שפה הקלטות, משפטים ומודל משלה. כל מה שבמסך הזה הוא של השפה שנבחרה.")
            }

            Section("ההקלטות שלך") {
                LabeledContent("הקלטות אימון", value: "\(coach.trainEntries.count)")
                LabeledContent("סימונים במבחן", value: "\(coach.judgments.count)")
                if !coach.testEntries.isEmpty {
                    LabeledContent("הקלטות של משפטי מבחן", value: "\(coach.testEntries.count)")
                }
                LabeledContent("חדשות מאז האימון האחרון", value: "\(coach.newSinceTraining)")
                let pairs = coach.pairCoverage
                LabeledContent("צירופי אותיות שהוקלטו", value: "\(pairs.covered) מתוך \(pairs.total)")
            }

            Section {
                Picker("זמן אימון", selection: $minutes) {
                    Text("דקה").tag(1.0)
                    Text("3 דקות").tag(3.0)
                    Text("5 דקות").tag(5.0)
                    Text("10 דקות").tag(10.0)
                }
                .disabled(coach.training)
                if coach.training {
                    ProgressView(value: coach.progress)
                    Text(coach.status).font(.footnote).foregroundStyle(.secondary)
                    if !coach.canFinishInBackground {
                        Text("הפעם האימון לא יוכל להמשיך ברקע: אם תצא מהאפליקציה הוא ייעצר וישמור את הטוב ביותר עד אז.")
                            .font(.footnote).foregroundStyle(.orange)
                    }
                    Button("עצור (שומר את הטוב ביותר עד עכשיו)", role: .destructive) { coach.stopTraining() }
                } else {
                    if coach.model != nil {
                        Toggle("להתחיל מאפס (במקום להמשיך מהמודל הנוכחי)", isOn: $fromScratch)
                    }
                    Button("אמן עכשיו") {
                        // Training needs the memory the transcription model holds.
                        let release = transcriber.unload()
                        let (seconds, scratch) = (minutes * 60, fromScratch)
                        Task {
                            await release?.value
                            await coach.finishWaiting()
                            coach.train(seconds: seconds, fromScratch: scratch)
                        }
                    }
                    .disabled(coach.trainEntries.count < Coach.minToTrain)
                    if coach.trainEntries.count < Coach.minToTrain {
                        Text("צריך לפחות \(Coach.minToTrain) הקלטות אימון (עוד \(Coach.minToTrain - coach.trainEntries.count)).")
                            .font(.footnote).foregroundStyle(.secondary)
                    } else if coach.model != nil, coach.newSinceTraining >= Coach.trainEvery {
                        Text("יש \(coach.newSinceTraining) הקלטות חדשות: כדאי לאמן שוב.")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                    if !coach.status.isEmpty { Text(coach.status).font(.footnote).foregroundStyle(.secondary) }
                }
            } header: {
                Text("אימון")
            } footer: {
                if #available(iOS 26.0, *) {
                    Text("אפשר לצאת מהאפליקציה באמצע: האימון ימשיך ברקע, לאט יותר, ותראה את ההתקדמות במסך הנעילה. כדאי לחבר למטען.")
                } else {
                    Text("המסך נשאר דולק בזמן האימון. כדאי לחבר למטען.")
                }
            }

            if let deep = coach.deep { DeepSection(deep: deep) }

            Section {
                ProgressChart()
            } header: {
                Text("השתפרות")
            } footer: {
                Text("\"הסימון שלך\": כמה פעמים סימנת בלשונית מבחן שהגרסה צדקה. שאר המדדים נמדדים לבד על הקלטות של משפטי מבחן, שהמודל אף פעם לא מתאמן עליהם.")
            }

            Section {
                if coach.metrics.isEmpty {
                    Text("עוד אין מודל.").foregroundStyle(.secondary)
                }
                ForEach(coach.metrics.reversed()) { m in
                    VStack(alignment: .leading, spacing: 4) {
                        Text("גרסה \(m.version) · \(m.date.formatted(date: .abbreviated, time: .shortened))").font(.headline)
                        Text(details(m)).font(.footnote).foregroundStyle(.secondary)
                        if m.info.keptPrevious == true {
                            Text("החדש לא יצא טוב יותר, אז נשאר המודל הקודם.").font(.footnote).foregroundStyle(.orange)
                        }
                        let v = coach.verdicts(version: m.version)
                        if v.total > 0 {
                            Text("לפי הסימון שלך: צדק \(v.right) מתוך \(v.total) (\(pct(Double(v.right) / Double(v.total))))")
                                .font(.callout)
                        }
                        if let t = m.test {
                            Text("משפטי מבחן (\(t.n)): "
                                 + (t.freeWER.map { "תמלול חופשי: שגיאות מילים \(pct($0)) · " } ?? "")
                                 + "משפט נכון מהרשימה \(pct(t.sentenceAccuracy)) · שגיאות מילים \(pct(t.wer)) · "
                                 + "\(coach.model?.pronouncer == nil ? "אותיות" : "צלילים") \(pct(t.cer))")
                                .font(.callout)
                        }
                    }
                }
            } header: {
                Text("תוצאות")
            } footer: {
                Text("משפטי המבחן הם משפטים שהמודל לא התאמן עליהם. \"משפט נכון\" הוא כמה פעמים המשפט הקרוב ביותר היה הנכון.")
            }

            if !coach.oldEntries.isEmpty {
                Section {
                    Button("מחק \(coach.oldEntries.count) הקלטות ישנות", role: .destructive) { confirmOld = true }
                        .disabled(coach.training)
                } header: {
                    Text("הקלטות מלפני תיקון זיהוי הפנים")
                } footer: {
                    Text("בהקלטות שלפני העדכון חלק מהפריימים נחתכו רחב מדי (כל הפנים במקום השפתיים). כדאי להקליט חדשות ואז למחוק את הישנות, ולאמן מאפס.")
                }
            }

            Section {
                Toggle("לשמור את תמונות הפה מכל הקלטה", isOn: $coach.keepMouths)
                LabeledContent("הקלטות עם תמונות פה",
                               value: "\(coach.mouths.count) · \(ByteCountFormatter.string(fromByteCount: coach.mouths.bytes, countStyle: .file))")
                if exporting {
                    HStack {
                        ProgressView()
                        Text("מכין קובץ… \(coach.exported) מתוך \(coach.entries.count)").foregroundStyle(.secondary)
                    }
                } else {
                    Button("ייצא קובץ למחשב") { export() }
                        .disabled(coach.mouths.count == 0)
                }
                if let exportNote { Text(exportNote).font(.footnote).foregroundStyle(.secondary) }
                if coach.mouths.count > 0 {
                    Button("מחק את תמונות הפה (ההקלטות נשארות)", role: .destructive) { confirmMouths = true }
                }
                if coach.sounds.count > 0 {
                    LabeledContent("לחישות עם קול",
                                   value: "\(coach.sounds.count) · \(ByteCountFormatter.string(fromByteCount: coach.sounds.bytes, countStyle: .file))")
                    Button("מחק את הקול של הלחישות (ההקלטות נשארות)", role: .destructive) { confirmSounds = true }
                }
            } header: {
                Text("ייצוא למחשב")
            } footer: {
                Text("כל הקלטה חדשה שומרת גם את תמונות הפה שלה (מוצפנות, רק בטלפון), כדי שאפשר יהיה לאמן במחשב גם את מודל הקריאה עצמו. הקלטות ישנות שמרו רק את מה שהמודל הפיק, בלי התמונות. הקלטה בלחישה שומרת תמיד את תמונות הפה, וגם את הקול כששמעתי בו את הלחישה שלך. הקובץ המיוצא (zip) אינו מוצפן ויש בו וידאו של הפה שלך, ובלחישות גם את הקול שלך: שלח אותו רק למחשב שלך (AirDrop או \"שמור בקבצים\"). הוא נמחק מהטלפון כשסוגרים את חלון השיתוף.")
            }

            Section("עוד") {
                NavigationLink("המשפטים שלי (\(coach.phrases.count))") { PhrasesView() }
                NavigationLink("כל המשפטים") { SentencesView() }
                Button("מחק את כל ההקלטות והמודלים", role: .destructive) { confirmErase = true }
                    .disabled(coach.training)
            }
        }
        .navigationTitle("אימון")
        .confirmationDialog("למחוק את תמונות הפה של \(coach.mouths.count) הקלטות? ההקלטות והמודל נשארים.",
                            isPresented: $confirmMouths, titleVisibility: .visible) {
            Button("מחק את תמונות הפה", role: .destructive) { coach.deleteMouths() }
        }
        .confirmationDialog("למחוק את הקול של \(coach.sounds.count) לחישות? ההקלטות, תמונות הפה והמודל נשארים.",
                            isPresented: $confirmSounds, titleVisibility: .visible) {
            Button("מחק את הקול", role: .destructive) { coach.deleteSounds() }
        }
        .sheet(item: $exported, onDismiss: { Mouths.clearExports() }) { files in
            ShareSheet(urls: files.urls) { exported = nil }
        }
        .confirmationDialog("למחוק הכול? אי אפשר לשחזר.", isPresented: $confirmErase, titleVisibility: .visible) {
            Button("מחק הכול", role: .destructive) { coach.eraseAll() }
        }
        .confirmationDialog("למחוק את \(coach.oldEntries.count) ההקלטות הישנות? אי אפשר לשחזר. ההקלטות החדשות נשארות.",
                            isPresented: $confirmOld, titleVisibility: .visible) {
            Button("מחק את הישנות", role: .destructive) {
                coach.deleteOld()
                fromScratch = true
            }
        }
    }

    private func export() {
        exporting = true
        exportNote = nil
        Task {
            defer { exporting = false }
            do {
                let made = try await coach.exportMouths()
                exportNote = (made.files.count == 1 ? "בקובץ \(made.count) הקלטות."
                              : "\(made.count) הקלטות ב־\(made.files.count) קבצים: שלח את כולם.")
                    + (made.sounds == 0 ? "" : " \(made.sounds) מהן לחישות עם קול.")
                    + (made.lost == 0 ? "" : " \(made.lost) הקלטות לא נקראו ואינן שם.")
                exported = ExportedFiles(urls: made.files)
            } catch {
                Mouths.clearExports()
                exportNote = (error as? CocoaError)?.code == .fileWriteOutOfSpace
                    ? "לא הצלחתי להכין את הקובץ: אין מספיק מקום פנוי בטלפון." : "לא הצלחתי להכין את הקובץ."
            }
        }
    }

    private func details(_ m: Coach.Metrics) -> String {
        let minutes = String(format: "%.1f", m.trainMinutes)
        let how = m.info.continued == true ? "המשך מהקודם" : "מאפס"
        return "\(m.trainCount) הקלטות (\(minutes) דק׳) · \(m.info.epochs) סבבים · \(Int(m.info.seconds)) שנ׳ · \(how)"
    }

    private func pct(_ x: Double?) -> String {
        guard let x else { return "—" }
        return "\(Int((x * 100).rounded()))%"
    }
}

/// The sentence bank, with how often each was recorded; test sentences marked.
struct SentencesView: View {
    @EnvironmentObject var coach: Coach

    var body: some View {
        let counts = Dictionary(coach.entries.map { ($0.text, 1) }, uniquingKeysWith: +)
        List(coach.bank.all, id: \.self) { s in
            HStack {
                Text(s)
                Spacer()
                if Split.isTestSentence(s) { Text("מבחן").font(.caption).foregroundStyle(.orange) }
                Text("\(counts[s] ?? 0)").monospacedDigit().foregroundStyle(.secondary)
            }
        }
        .navigationTitle("\(coach.bank.all.count) משפטים")
    }
}

/// An exported file waiting to be shared.
struct ExportedFiles: Identifiable {
    let urls: [URL]
    var id: String { urls.map(\.path).joined(separator: "\n") }
}

/// The system's share sheet (AirDrop, Files, …) for files.
struct ShareSheet: UIViewControllerRepresentable {
    let urls: [URL]
    let done: () -> Void

    func makeUIViewController(context: Context) -> UIActivityViewController {
        let vc = UIActivityViewController(activityItems: urls, applicationActivities: nil)
        vc.completionWithItemsHandler = { _, _, _, _ in done() }
        return vc
    }

    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}
