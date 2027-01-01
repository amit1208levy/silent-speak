import LipLink
import UIKit

/// The strip over the keys: what the word being typed may become, as in the
/// iPhone's own keyboard, and at its end the button that reads the lips. While
/// that is at work, or something keeps it from working, the strip says so.
final class BarView: UIView {
    weak var model: KeysModel?
    private let lips = UIButton(type: .custom), message = UIButton(type: .custom)
    private let words = (0..<3).map { _ in UIButton(type: .custom) }
    private let lines = (0..<2).map { _ in UIView() }
    /// What each place does now.
    private var acts: [(() -> Void)?] = [nil, nil, nil]

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = Look.touched
        lips.layer.cornerCurve = .continuous
        lips.addAction(UIAction { [weak self] _ in self?.model?.tapLips() }, for: .touchDown)
        message.addAction(UIAction { [weak self] _ in self?.model?.tapLips() }, for: .touchUpInside)
        message.titleLabel?.font = .systemFont(ofSize: 16)
        message.titleLabel?.adjustsFontSizeToFitWidth = true
        message.titleLabel?.minimumScaleFactor = 0.6
        addSubview(message)
        for (i, w) in words.enumerated() {
            w.titleLabel?.font = .systemFont(ofSize: 17)
            w.titleLabel?.lineBreakMode = .byTruncatingTail
            w.titleLabel?.adjustsFontSizeToFitWidth = true
            w.titleLabel?.minimumScaleFactor = 0.7
            w.addAction(UIAction { [weak self] _ in self?.acts[i]?() }, for: .touchUpInside)
            addSubview(w)
        }
        for l in lines { addSubview(l) }
        addSubview(lips)
    }

    required init?(coder: NSCoder) { nil }

    private static let button = CGSize(width: 46, height: 34)

    override func layoutSubviews() {
        super.layoutSubviews()
        // Between the top edge and the keys, which begin a little under this strip.
        let h = bounds.height + 6
        lips.frame = CGRect(x: bounds.width - Self.button.width - 6, y: (h - Self.button.height) / 2, width: Self.button.width, height: Self.button.height)
        lips.layer.cornerRadius = Self.button.height / 2
        let wide = lips.frame.minX - 8
        message.frame = CGRect(x: 8, y: 2, width: wide - 8, height: h - 4)
        for (i, w) in words.enumerated() {
            w.frame = CGRect(x: 4 + CGFloat(i) * wide / 3, y: 6, width: wide / 3 - 4, height: h - 12)
            w.layer.cornerRadius = (h - 12) / 2
        }
        for (i, l) in lines.enumerated() {
            l.frame = CGRect(x: 2 + CGFloat(i + 1) * wide / 3 - 0.5, y: h / 2 - 12, width: 1, height: 24)
        }
    }

    func show(dark: Bool) {
        guard let model else { return }
        let look = Look(dark: dark)
        lips.setImage(UIImage(systemName: icon, withConfiguration: UIImage.SymbolConfiguration(pointSize: 18, weight: .semibold)), for: .normal)
        lips.tintColor = .white
        lips.backgroundColor = color
        lips.accessibilityLabel = says ?? "דבר בלי קול"
        let says = busy || model.asked && model.read.isEmpty || model.offers == .init(typed: nil, correction: nil, others: []) && model.read.isEmpty ? says : nil
        message.isHidden = says == nil
        message.setTitle(says, for: .normal)
        message.setTitleColor(look.ink.withAlphaComponent(0.75), for: .normal)
        message.accessibilityLabel = says
        message.isUserInteractionEnabled = busy || canOpen

        // As Apple's: the word as typed on one side, what a space makes of it
        // in the middle, on a key of its own, and another on the other side.
        var shown: [(String, UIColor?, () -> Void)?] = [nil, nil, nil]
        if says != nil {
        } else if !model.read.isEmpty {
            for (i, t) in model.read.prefix(3).enumerated() { shown[i] = (t, nil, { model.takeRead(t) }) }
        } else {
            let o = model.offers
            var others = o.others
            if let t = o.typed { shown[0] = (model.letters == .hebrew ? "\"\(t)\"" : "“\(t)”", nil, { model.take(t) }) }
            if let c = o.correction { shown[1] = (c, UIColor(white: 1, alpha: dark ? 0.12 : 0.35), { model.take(c) }) }
            for i in [1, 0, 2] where shown[i] == nil && !others.isEmpty {
                let t = others.removeFirst()
                shown[i] = (t, nil, { model.take(t) })
            }
        }
        // Hebrew reads from the right.
        if model.letters == .hebrew { shown.reverse() }
        for (i, w) in words.enumerated() {
            w.isHidden = shown[i] == nil
            w.setTitle(shown[i]?.0, for: .normal)
            w.setTitleColor(look.ink.withAlphaComponent(shown[i]?.1 == nil ? 0.7 : 1), for: .normal)
            w.backgroundColor = shown[i]?.1 ?? .clear
            acts[i] = shown[i]?.2
        }
        for (i, l) in lines.enumerated() {
            l.backgroundColor = look.ink.withAlphaComponent(0.1)
            l.isHidden = says != nil || shown[i]?.1 != nil || shown[i + 1]?.1 != nil
        }
    }

    // MARK: the lips

    private var icon: String {
        guard let model, model.fullAccess, model.linked else { return "mouth" }
        switch model.side.show {
        case .recording: return "stop.fill"
        case .reading, .loading, .checking, .waiting: return "ellipsis"
        default: return "mouth"
        }
    }

    private var color: UIColor {
        guard let model, model.fullAccess, model.linked else { return .systemGray }
        switch model.side.show {
        case .recording: return .systemRed
        case .away: return .systemOrange
        case .loading, .waiting, .reading: return .systemGray
        case .checking, .ready: return .systemBlue
        }
    }

    /// Something of the person's is being recorded or read: it is said over
    /// whatever else there is to show.
    private var busy: Bool {
        guard let model, model.fullAccess, model.linked else { return false }
        switch model.side.show {
        case .waiting, .recording, .reading: return true
        default: return false
        }
    }

    /// The app's window is not there, and the button opens it.
    private var canOpen: Bool {
        guard let model, model.fullAccess, model.linked else { return false }
        return model.side.show == .away
    }

    private var says: String? {
        guard let model else { return nil }
        if !model.fullAccess { return "צריך לאשר ״גישה מלאה״ בהגדרות המקלדת" }
        if !model.linked { return "הגרסה הזאת לא מחוברת לאפליקציה" }
        switch model.side.show {
        case .checking: return nil
        case .away: return model.shut ? "לא נפתח. פתח בעצמך את Silent Speak ← מקלדת" : "לקריאת שפתיים: הקש כאן לפתיחת החלון"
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
            case .noReader: return "אין באפליקציה מודל שקורא בשפה הזאת"
            case nil: return nil
            }
        }
    }
}
