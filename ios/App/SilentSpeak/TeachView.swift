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
    @State private var text = ""
    @State private var failed = false
    /// Saving, once the keyboard has gone (Keyboard).
    @State private var saving = false
    @FocusState private var typing: Bool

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
                Text(!corrects ? "מה אמרת באמת?" : "מה אמרת באמת? תקן את מה שלא נכון:").font(.headline)
                ForEach(guesses, id: \.self) { guess in
                    Button(guess) { save(guess) }
                        .buttonStyle(.bordered)
                        .disabled(saving)
                }
                TextField("או כתוב כאן מה אמרת", text: $text, axis: .vertical)
                    .environment(\.layoutDirection, coach.language.isRTL ? .rightToLeft : .leftToRight)
                    .font(.title3)
                    .lineLimit(1...4)
                    .textFieldStyle(.roundedBorder)
                    // What was said, as typed: not a word that autocorrection
                    // guessed. It also keeps the keyboard from working on the
                    // text while it is saved (Keyboard).
                    .autocorrectionDisabled()
                    .focused($typing)
                if !text.isEmpty, let problem = Coach.textProblem(text, language: coach.language) {
                    Text(problem).font(.footnote).foregroundStyle(.orange)
                }
                Button {
                    save(text)
                } label: {
                    Text(reading.personal ? "למד את המודל" : "שמור לאימון").frame(maxWidth: .infinity, minHeight: 36)
                }
                .buttonStyle(.borderedProminent)
                .disabled(saving || Coach.textProblem(text, language: coach.language) != nil || unchanged)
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
        // The ready reader, and a whisper's sound, get most words right: only
        // the wrong ones to fix.
        .onAppear { if !asItIs, corrects, text.isEmpty { text = reading.answer } }
    }

    private static let withSound = "גם הקול של הלחישה יישמר איתה, מוצפן ורק בטלפון."

    /// Right, and it can be saved as it is written (a transcriber may write a
    /// number in digits, which the models do not learn).
    private var asItIs: Bool { right && Coach.textProblem(reading.answer, language: coach.language) == nil }

    /// What was read is near enough to correct, not to write again.
    private var corrects: Bool { !reading.personal || reading.whisper?.said != nil }

    /// Saved once the keyboard has gone: this box goes then, and iOS's
    /// keyboard got stuck when both happened at once (Keyboard).
    private func save(_ said: String) {
        guard !saving else { return }
        saving = true
        typing = false
        Keyboard.close {
            do {
                taught = try coach.teach(said, clip)
                failed = false
            } catch {
                failed = true
            }
            saving = false
        }
    }

    /// The known sentences that fit best, but for the one that was just
    /// marked wrong.
    private var guesses: [String] {
        let wrong = TextNorm.normalize(reading.answer)
        return reading.closest.map(\.text).filter { TextNorm.normalize($0) != wrong }
    }

    /// Still what was just marked wrong: not to be saved as what was said.
    private var unchanged: Bool { TextNorm.normalize(text) == TextNorm.normalize(reading.answer) }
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
                    .autocorrectionDisabled()                 // as in TeachView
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
