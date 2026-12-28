import LipKit
import SwiftUI

// The test mode as a way to teach: what was really said in the clip that was
// just read, and the person's own sentences that the models recognise.

/// Under a reading that the person marked: the clip can be saved with what was
/// said in it. It then counts as a recording for the next training, and the
/// sentence is one that the models recognise from now on.
struct TeachView: View {
    let clip: Coach.Tested
    let reading: Coach.Reading
    /// The person marked the reading right: what it says is what was said.
    let right: Bool
    @Binding var taught: Coach.Taught?
    @EnvironmentObject var coach: Coach
    @EnvironmentObject var camera: Camera
    @State private var failed = false
    @State private var typing = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let taught {
                Label("נשמר: \(taught.entry.text)", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
                Text(reading.personal ? "המודל מכיר מעכשיו את המשפט הזה. תגיד אותו שוב ותראה אם הוא מזהה."
                     : "זו עוד הקלטה לאימון של מודל אישי לאנגלית.")
                    .font(.footnote).foregroundStyle(.secondary)
                Button("בטל את השמירה", role: .destructive) {
                    coach.forget(taught)
                    self.taught = nil
                }
                .font(.callout)
            } else if asItIs {
                Button("שמור את ההקלטה הזו לאימון") { save(reading.answer) }
                    .font(.callout)
                if clip.sound != nil { Text(Self.withSound).font(.footnote).foregroundStyle(.secondary) }
            } else {
                Text("מה אמרת באמת?").font(.headline)
                ForEach(guesses, id: \.self) { guess in
                    Button(guess) { save(guess) }
                        .buttonStyle(.bordered)
                }
                Button { typing = true } label: {
                    Label(corrects ? "תקן את מה שלא נכון" : guesses.isEmpty ? "כתוב מה אמרת" : "משהו אחר: כתוב מה אמרת",
                          systemImage: "keyboard")
                        .frame(maxWidth: .infinity, minHeight: 36)
                }
                .buttonStyle(.borderedProminent)
                Text("ההקלטה תישמר לאימון, מוצפנת ורק בטלפון" + (reading.personal ? ", והמודל יזהה את המשפט הזה מעכשיו" : "")
                     + ". בלי זה היא לא נשמרת.")
                    .font(.footnote).foregroundStyle(.secondary)
                if clip.sound != nil { Text(Self.withSound).font(.footnote).foregroundStyle(.secondary) }
            }
            if failed { Text("ההקלטה לא נשמרה. נסה שוב.").font(.footnote).foregroundStyle(.red) }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 12))
        // Typed in a screen of its own (Keyboard).
        .sheet(isPresented: $typing) {
            TypingSheet(title: "מה אמרת באמת?", button: reading.personal ? "למד" : "שמור",
                        rightToLeft: coach.language.isRTL,
                        problem: { Coach.textProblem($0, language: coach.language) },
                        // Still what was just marked wrong.
                        refuses: { TextNorm.normalize($0) == TextNorm.normalize(reading.answer) },
                        save: save,
                        // The ready reader, and a whisper's sound, get most
                        // words right: only the wrong ones to fix.
                        text: corrects ? reading.answer : "")
                .restsCamera(camera)
        }
    }

    private static let withSound = "גם הקול של הלחישה יישמר איתה, מוצפן ורק בטלפון."

    /// Right, and it can be saved as it is written (a transcriber may write a
    /// number in digits, which the models do not learn).
    private var asItIs: Bool { right && Coach.textProblem(reading.answer, language: coach.language) == nil }

    /// What was read is near enough to correct, not to write again.
    private var corrects: Bool { !reading.personal || reading.whisper?.said != nil }

    private func save(_ said: String) {
        guard taught == nil else { return }
        do {
            taught = try coach.teach(said, clip)
            failed = false
        } catch {
            failed = true
        }
    }

    /// The known sentences that fit best, but for the one that was just
    /// marked wrong.
    private var guesses: [String] {
        let wrong = TextNorm.normalize(reading.answer)
        return reading.closest.map(\.text).filter { TextNorm.normalize($0) != wrong }
    }
}

/// The person's own sentences: added in one go, one a line, and deleted.
struct PhrasesView: View {
    @EnvironmentObject var coach: Coach
    @State private var text = ""
    @State private var note: String?
    @State private var adding = false
    @FocusState private var typing: Bool

    var body: some View {
        Form {
            Section {
                TextEditor(text: $text)
                    .environment(\.layoutDirection, coach.language.isRTL ? .rightToLeft : .leftToRight)
                    .frame(minHeight: 110)
                    .autocorrectionDisabled()                 // as in TypingBox
                    .focused($typing)
                Button("הוסף") { add() }
                    .disabled(adding || text.allSatisfy(\.isWhitespace))
                if let note { Text(note).font(.footnote).foregroundStyle(.secondary) }
            } header: {
                Text("משפטים חדשים")
            } footer: {
                Text("משפט בכל שורה, או כתבה שלמה: שורה ארוכה תחולק למשפטים. במצב הקלטה תתבקש להגיד אותם לפי הסדר, לפני כל השאר. "
                     + "משפט מהרשימה המודל מזהה הרבה יותר טוב ממשפט חופשי, גם אם לא הקלטת אותו אף פעם. "
                     + "הרשימה נשמרת מוצפנת, רק בטלפון.")
            }
            Section("\(coach.phrases.count) משפטים") {
                ForEach(coach.phrases, id: \.self) { Text($0) }
                    .onDelete { places in
                        for p in places.map({ coach.phrases[$0] }) { coach.deletePhrase(p) }
                    }
            }
        }
        .navigationTitle("המשפטים שלי")
        .navigationBarTitleDisplayMode(.inline)
    }

    /// Added once the keyboard has gone, as the box is emptied then (Keyboard).
    private func add() {
        guard !adding else { return }
        adding = true
        typing = false
        Keyboard.close {
            let (added, refused) = coach.addPhrases(text)
            // What cannot be added stays, to be corrected.
            text = refused.joined(separator: "\n")
            note = (added > 0 ? "נוספו \(added)." : refused.isEmpty ? "המודל כבר מכיר את זה." : "")
                + (refused.first.flatMap { Coach.textProblem($0, language: coach.language) }.map { " לא נוסף מה שנשאר למעלה. \($0)" } ?? "")
            adding = false
        }
    }
}
