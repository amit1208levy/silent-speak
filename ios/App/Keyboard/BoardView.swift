import LipLink
import UIKit

/// The colours of the iPhone's keys.
struct Look {
    let dark: Bool
    /// Not seen, but not quite clear: iOS keeps from an installed keyboard the
    /// touches where nothing is drawn, as between two keys.
    static let touched = UIColor(white: 0.5, alpha: 0.01)
    var key: UIColor { dark ? UIColor(white: 1, alpha: 0.16) : .white }
    /// A key that is held down, and is no letter.
    var pressed: UIColor { dark ? UIColor(white: 1, alpha: 0.32) : UIColor(red: 0.78, green: 0.79, blue: 0.82, alpha: 1) }
    var ink: UIColor { dark ? .white : .black }
    /// What rises over a pressed letter; it covers what is under it.
    var risen: UIColor { dark ? UIColor(white: 0.42, alpha: 1) : .white }
}

/// The keys, laid out as Board says. A letter is typed as the finger lifts,
/// where it is by then, or as the next finger lands, as in the iPhone's own.
final class BoardView: UIView {
    weak var model: KeysModel?
    var low = false { didSet { if low != oldValue { setNeedsLayout() } } }
    private var look = Look(dark: false)
    private var caps: [Cap] = []
    private var laid: (Keys.Page, Keys.Page, CGSize, Bool, Bool)?
    /// Each finger, with the key under it.
    private var fingers: [(touch: UITouch, cap: Cap, from: Board.Key)] = []
    private let rise = Rise()
    private var held: Task<Void, Never>?
    /// The space bar moves the cursor while it is held.
    private var cursor: CGFloat?

    override init(frame: CGRect) {
        super.init(frame: frame)
        isMultipleTouchEnabled = true
        clipsToBounds = false
        backgroundColor = Look.touched
        rise.isHidden = true
        addSubview(rise)
    }

    required init?(coder: NSCoder) { nil }

    override func layoutSubviews() {
        super.layoutSubviews()
        lay()
    }

    func show(dark: Bool) {
        if dark != look.dark { look = Look(dark: dark) }
        lay()
        dress()
    }

    private func lay() {
        guard let model, bounds.width > 0 else { return }
        if let laid, laid == (model.page, model.letters, bounds.size, low, model.globe) { return }
        laid = (model.page, model.letters, bounds.size, low, model.globe)
        for c in caps { c.removeFromSuperview() }
        caps = Board.places(model.page, beside: model.letters, width: bounds.width, low: low, globe: model.globe).map { Cap($0.key, $0.frame) }
        for c in caps { insertSubview(c, belowSubview: rise) }
        // A finger that opened a page is on that page's key now.
        fingers = fingers.compactMap { f in cap(at: f.touch.location(in: self)).map { (f.touch, $0, f.from) } }
        dress()
    }

    /// What each key says and its colours.
    private func dress() {
        guard let model else { return }
        let moving = cursor != nil, he = model.letters == .hebrew
        for c in caps {
            let pressed = fingers.contains { $0.cap === c }
            var text = "", image: String?, name = ""
            switch c.key {
            case let .letter(l):
                text = model.page == .english && model.shift != .off ? l.uppercased() : l
                name = l
            case .shift:
                image = model.shift == .locked ? "capslock.fill" : model.shift == .once ? "shift.fill" : "shift"
                name = "אותיות גדולות"
            case .delete: (image, name) = ((he ? "delete.right" : "delete.left") + (pressed ? ".fill" : ""), "מחיקה")
            case .numbers: (text, name) = (model.page != model.letters ? (model.letters == .hebrew ? "אבג" : "ABC") : "123", "מספרים ואותיות")
            case .symbols: (text, name) = (model.page == .numbers ? "#+=" : "123", "עוד סימנים")
            case .language: (text, name) = (model.letters == .hebrew ? "EN" : "עב", "החלפת שפה")
            case .globe: (image, name) = ("globe", "המקלדת הבאה")
            case .space: (text, name) = (he ? "א" : "EN", "רווח")
            case .enter:
                if let t = model.enterTitle { text = t } else { image = he ? "return.right" : "return" }
                name = model.enterTitle ?? "שורה חדשה"
            }
            c.dress(text: moving ? "" : text, image: moving ? nil : image, name: name, look: look, pressed: pressed, blue: c.key == .enter && model.enterTitle != nil, dim: c.key == .enter && model.enterWaits)
        }
        if let top = fingers.last, case let .letter(l) = top.cap.key, !moving, !low {
            rise.show(over: top.cap.frame, text: model.page == .english && model.shift != .off ? l.uppercased() : l, look: look, in: bounds.width)
        } else {
            rise.isHidden = true
        }
    }

    // MARK: fingers

    /// The nearest key: a touch between two is of one of them.
    private func cap(at p: CGPoint) -> Cap? {
        caps.min { Board.distance($0.frame, p) < Board.distance($1.frame, p) }
    }

    override func point(inside point: CGPoint, with event: UIEvent?) -> Bool { bounds.contains(point) }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        for t in touches {
            guard let model, let c = cap(at: t.location(in: self)) else { continue }
            // The finger before is still down: its key is typed first.
            while let f = fingers.first {
                fingers.removeFirst()
                end(f.cap, from: f.from)
            }
            model.click()
            let key = c.key
            fingers.append((t, cap(at: t.location(in: self)) ?? c, key))
            switch key {
            case .shift: model.tapShift()
            case .numbers: model.turnNumbers()
            case .symbols: model.turnSymbols()
            case .delete: startDeleting()
            case .space:
                held = Task { [weak self] in
                    try? await Task.sleep(nanoseconds: 450_000_000)
                    guard !Task.isCancelled, let self else { return }
                    cursor = t.location(in: self).x
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    dress()
                }
            default: break
            }
            dress()
        }
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        for t in touches {
            guard let i = fingers.firstIndex(where: { $0.touch === t }) else { continue }
            let p = t.location(in: self)
            if let from = cursor {
                let steps = Int((p.x - from) / 9)
                if steps != 0 {
                    // The way of the finger on the screen: in Hebrew text the next letter is on the left.
                    model?.move(model?.letters == .hebrew ? -steps : steps)
                    cursor = from + CGFloat(steps) * 9
                }
                continue
            }
            // Only letters and marks are slid between, and into them from the keys that open a page.
            guard slides(fingers[i].from), let c = cap(at: p), c !== fingers[i].cap, slides(c.key) || c.key == fingers[i].from else { continue }
            fingers[i].cap = c
            dress()
        }
    }

    private func slides(_ key: Board.Key) -> Bool {
        switch key {
        case .letter, .numbers, .symbols, .shift: true
        default: false
        }
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        for t in touches {
            guard let i = fingers.firstIndex(where: { $0.touch === t }) else { continue }
            let f = fingers.remove(at: i)
            end(f.cap, from: f.from)
        }
        dress()
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        fingers.removeAll { f in touches.contains { $0 === f.touch } }
        letGo()
    }

    /// The finger left its key.
    private func end(_ cap: Cap, from: Board.Key) {
        held?.cancel()
        held = nil
        if cursor != nil {
            cursor = nil
            return
        }
        switch cap.key {
        case let .letter(l):
            model?.press(l)
            // Slid from the key of the marks: one of them, and back.
            if from == .numbers, let model, model.page != model.letters { model.turnNumbers() }
        case .space: model?.space()
        case .enter: model?.enter()
        case .language: model?.turnLetters()
        case .globe: model?.nextKeyboard()
        case .shift, .numbers, .symbols, .delete: break          // done as it landed
        }
    }

    /// Nothing is held any more.
    func letGo() {
        held?.cancel()
        held = nil
        cursor = nil
        fingers = []
        dress()
    }

    /// Once as it lands, then again and again, and after a while by words.
    private func startDeleting() {
        model?.delete(words: false)
        held = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 500_000_000)
            var n = 0
            while !Task.isCancelled, let model = self?.model {
                model.click()
                model.delete(words: n > 20)
                n += 1
                try? await Task.sleep(nanoseconds: n > 20 ? 330_000_000 : 100_000_000)
            }
        }
    }
}

/// One key.
private final class Cap: UIView {
    let key: Board.Key
    private let label = UILabel(), picture = UIImageView()

    init(_ key: Board.Key, _ frame: CGRect) {
        self.key = key
        super.init(frame: frame)
        isUserInteractionEnabled = false
        layer.cornerRadius = Board.corner
        layer.cornerCurve = .continuous
        label.textAlignment = .center
        label.adjustsFontSizeToFitWidth = true
        label.minimumScaleFactor = 0.5
        label.frame = bounds.insetBy(dx: 2, dy: 0)
        picture.frame = bounds
        picture.contentMode = .center
        addSubview(label)
        addSubview(picture)
        isAccessibilityElement = true
        accessibilityTraits = .keyboardKey
    }

    required init?(coder: NSCoder) { nil }

    func dress(text: String, image: String?, name: String, look: Look, pressed: Bool, blue: Bool, dim: Bool) {
        let isLetter: Bool = if case .letter = key { true } else { false }
        let action = blue && !dim
        // A letter rises over the finger instead.
        backgroundColor = pressed && !isLetter ? look.pressed : action ? .systemBlue : look.key
        let ink = action && !pressed ? .white : dim ? look.ink.withAlphaComponent(0.35) : look.ink
        if label.text != text { label.text = text }
        label.textColor = ink
        // The space bar says in its corner which letters these are.
        label.textAlignment = key == .space ? .right : .center
        label.frame = key == .space ? CGRect(x: 6, y: bounds.height - 21, width: bounds.width - 12, height: 18) : bounds.insetBy(dx: 2, dy: 0)
        if key == .space { label.textColor = look.ink.withAlphaComponent(0.25) }
        label.font = key == .space ? .systemFont(ofSize: 13) : isLetter ? .systemFont(ofSize: Board.letterSize(text, low: bounds.height < 38), weight: .regular) : .systemFont(ofSize: text == "#+=" || text == "אבג" ? 14 : 18)
        picture.image = image.flatMap { UIImage(systemName: $0, withConfiguration: UIImage.SymbolConfiguration(pointSize: 19, weight: .regular)) }
        picture.tintColor = ink
        accessibilityLabel = name
    }
}

/// The letter that rises over the finger.
private final class Rise: UIView {
    private let shape = CAShapeLayer(), label = UILabel()

    override init(frame: CGRect) {
        super.init(frame: frame)
        isUserInteractionEnabled = false
        layer.addSublayer(shape)
        shape.shadowOpacity = 0.3
        shape.shadowRadius = 2
        shape.shadowOffset = CGSize(width: 0, height: 1)
        label.textAlignment = .center
        addSubview(label)
    }

    required init?(coder: NSCoder) { nil }

    func show(over key: CGRect, text: String, look: Look, in width: CGFloat) {
        isHidden = false
        frame = key
        // As wide as the key and half more, within the keyboard.
        let head = min(max(key.width + 26, 52), key.width * 2), neck: CGFloat = 12, r: CGFloat = 11
        // iOS draws nothing of a keyboard over its top edge: the first row's letters rise less.
        let tall = min(54, key.minY + Board.bar - neck - 1)
        let x = min(max(key.midX - head / 2, 2), width - head - 2) - key.minX
        let top = -neck - tall
        let p = UIBezierPath()
        p.move(to: CGPoint(x: x + r, y: top))
        p.addLine(to: CGPoint(x: x + head - r, y: top))
        p.addQuadCurve(to: CGPoint(x: x + head, y: top + r), controlPoint: CGPoint(x: x + head, y: top))
        p.addLine(to: CGPoint(x: x + head, y: -neck - 4))
        p.addCurve(to: CGPoint(x: key.width, y: 4), controlPoint1: CGPoint(x: x + head, y: -neck + 6), controlPoint2: CGPoint(x: key.width, y: -neck + 6))
        p.addLine(to: CGPoint(x: key.width, y: key.height - Board.corner))
        p.addQuadCurve(to: CGPoint(x: key.width - Board.corner, y: key.height), controlPoint: CGPoint(x: key.width, y: key.height))
        p.addLine(to: CGPoint(x: Board.corner, y: key.height))
        p.addQuadCurve(to: CGPoint(x: 0, y: key.height - Board.corner), controlPoint: CGPoint(x: 0, y: key.height))
        p.addLine(to: CGPoint(x: 0, y: 4))
        p.addCurve(to: CGPoint(x: x, y: -neck - 4), controlPoint1: CGPoint(x: 0, y: -neck + 6), controlPoint2: CGPoint(x: x, y: -neck + 6))
        p.addLine(to: CGPoint(x: x, y: top + r))
        p.addQuadCurve(to: CGPoint(x: x + r, y: top), controlPoint: CGPoint(x: x, y: top))
        p.close()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        shape.path = p.cgPath
        shape.fillColor = look.risen.cgColor
        CATransaction.commit()
        label.frame = CGRect(x: x, y: top, width: head, height: tall)
        label.font = .systemFont(ofSize: tall < 50 ? 30 : 36)
        label.text = text
        label.textColor = look.ink
    }
}
