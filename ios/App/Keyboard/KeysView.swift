import LipLink
import SwiftUI

/// The keys. Every row is laid out from left to right, in Hebrew too.
struct KeysView: View {
    @ObservedObject var model: KeysModel

    var body: some View {
        VStack(spacing: 8) {
            offers
            lips
            let rows = Keys.rows(model.page)
            row(rows[0])
            HStack(spacing: 0) {
                // English's second row is shorter, and sits in the middle.
                if rows[1].count < 10 { Spacer(minLength: 16) }
                row(rows[1])
                if rows[1].count < 10 { Spacer(minLength: 16) }
            }
            HStack(spacing: 5) {
                if model.page == .english {
                    key(systemImage: model.capital ? "shift.fill" : "shift", "אות גדולה", width: 40) { model.shift() }
                } else if model.page == .numbers || model.page == .symbols {
                    key(model.page == .numbers ? "#+=" : "123", "עוד סימנים", width: 46) { model.turnSymbols() }
                }
                row(rows[2])
                DeleteKey { model.delete() }
            }
            HStack(spacing: 5) {
                key(model.page == .numbers || model.page == .symbols ? "אבג" : "123", "מספרים", width: 46) { model.turnNumbers() }
                if model.globe { key(systemImage: "globe", "המקלדת הבאה", width: 40) { model.nextKeyboard() } }
                key(model.page == .english ? "עב" : "EN", "החלפת שפה", width: 40) { model.turnLetters() }
                key("רווח", "רווח", width: nil) { model.press(" ") }
                key(systemImage: "return", "שורה חדשה", width: 60) { model.press("\n") }
            }
        }
        .padding(.horizontal, 4)
        .padding(.vertical, 6)
        .environment(\.layoutDirection, .leftToRight)
    }

    // MARK: the lips

    /// The button, with what it does now, or why it cannot.
    private var lips: some View {
        Button { model.tapLips() } label: {
            HStack(spacing: 8) {
                Image(systemName: icon)
                Text(title).lineLimit(1).minimumScaleFactor(0.6)
            }
            .font(.headline)
            .foregroundStyle(.white)
            .frame(maxWidth: .infinity, minHeight: 40)
            .background(color, in: RoundedRectangle(cornerRadius: 9))
        }
        .disabled(!model.fullAccess || !model.linked)
    }

    private var icon: String {
        switch model.side.show {
        case .recording: "stop.fill"
        case .reading, .loading, .checking, .waiting: "ellipsis"
        default: "mouth"
        }
    }

    private var title: String {
        if !model.fullAccess { return "צריך לאשר ״גישה מלאה״ בהגדרות המקלדת" }
        if !model.linked { return "הגרסה הזאת לא מחוברת לאפליקציה" }
        switch model.side.show {
        case .checking: return "דבר בלי קול"
        case .away: return "פתח את Silent Speak והפעל מצב מקלדת"
        case .loading: return "טוען את המודל…"
        case .waiting: return "מחפש את הפה… (הקש לביטול)"
        case .recording: return "מדברים עכשיו. הקש לסיום"
        case .reading: return "קורא… (הקש לביטול)"
        case .ready:
            switch model.side.problem {
            case .noMouth: return "לא ראיתי את הפה. נסה שוב"
            case .tooShort: return "קצר מדי. נסה שוב"
            case .notRead: return "לא הצלחתי לקרוא. נסה שוב"
            case .noCamera: return "המצלמה תפוסה. נסה שוב"
            case nil: return "דבר בלי קול"
            }
        }
    }

    private var color: Color {
        if !model.fullAccess || !model.linked { return .gray }
        switch model.side.show {
        case .recording: return .red
        case .away: return .orange
        case .loading, .waiting, .reading: return .gray
        case .checking, .ready: return .blue
        }
    }

    /// What was read, to choose another if the one typed is wrong. It keeps
    /// its place when empty, so that no key moves under a finger.
    private var offers: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(model.offers, id: \.self) { text in
                    Button { model.take(text) } label: {
                        Text(text).font(.callout).lineLimit(1).foregroundStyle(.primary)
                            .padding(.horizontal, 10).frame(height: 30)
                            .background(Color.gray.opacity(0.25), in: Capsule())
                    }
                }
            }
        }
        .frame(height: 30)
        .environment(\.layoutDirection, .rightToLeft)
    }

    // MARK: keys

    private func row(_ letters: [String]) -> some View {
        HStack(spacing: 5) {
            ForEach(letters, id: \.self) { letter in
                key(model.capital ? letter.uppercased() : letter, letter, width: nil) { model.press(letter) }
            }
        }
    }

    private func key(_ text: String, _ name: String, width: CGFloat?, _ press: @escaping () -> Void) -> some View {
        Button(action: press) { Text(text).font(.system(size: text.count > 1 ? 15 : 22)).modifier(KeyShape(width: width)) }
            .accessibilityLabel(name)
    }

    private func key(systemImage: String, _ name: String, width: CGFloat?, _ press: @escaping () -> Void) -> some View {
        Button(action: press) { Image(systemName: systemImage).modifier(KeyShape(width: width)) }
            .accessibilityLabel(name)
    }
}

private struct KeyShape: ViewModifier {
    let width: CGFloat?

    func body(content: Content) -> some View {
        content
            .lineLimit(1)
            .foregroundStyle(.primary)
            .frame(maxWidth: width ?? .infinity, minHeight: 38)
            .background(Color(uiColor: .systemBackground), in: RoundedRectangle(cornerRadius: 6))
            .contentShape(Rectangle())
    }
}

/// Deletes at the touch, and goes on while it is held.
private struct DeleteKey: View {
    let delete: () -> Void
    @State private var held: Task<Void, Never>?

    var body: some View {
        Image(systemName: "delete.left")
            .modifier(KeyShape(width: 46))
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged { _ in
                    guard held == nil else { return }
                    delete()
                    held = Task { @MainActor in
                        try? await Task.sleep(nanoseconds: 450_000_000)
                        while !Task.isCancelled {
                            delete()
                            try? await Task.sleep(nanoseconds: 80_000_000)
                        }
                    }
                }
                .onEnded { _ in
                    held?.cancel()
                    held = nil
                })
            .onDisappear { held?.cancel() }
            .accessibilityLabel("מחיקה")
            .accessibilityAddTraits(.isButton)
            .accessibilityAction { delete() }
    }
}
