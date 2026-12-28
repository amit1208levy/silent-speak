#if canImport(CoreGraphics)
import CoreGraphics
#endif
import Foundation

/// Where each key is, as on the iPhone's own keyboard (measured on iOS 27, on
/// screens 402 and 440 points wide): every letter as wide as
/// every other on all the pages, and the keys that do things at the sides.
public enum Board {
    public enum Key: Hashable, Sendable {
        case letter(String), shift, delete, numbers, symbols, language, globe, space, enter
    }

    public struct Place: Sendable {
        public let key: Key
        public let frame: CGRect
    }

    /// The strip over the keys.
    public static let bar: CGFloat = 44
    public static let corner: CGFloat = 8.5
    private static let top: CGFloat = 8, bottom: CGFloat = 13

    struct Sizes {
        let side: CGFloat, gap: CGFloat, key: CGFloat, row: CGFloat, between: CGFloat
    }

    static func sizes(width: CGFloat, low: Bool) -> Sizes {
        let side: CGFloat = 6.67, gap: CGFloat = 6, key = (width - 2 * side - 9 * gap) / 10
        return low ? Sizes(side: side, gap: gap, key: key, row: 32, between: 7)
            : Sizes(side: side, gap: gap, key: key, row: width > 412 ? 45 : 43, between: 11)
    }

    /// `width`: the narrow side of the screen.
    public static func height(width: CGFloat, low: Bool) -> CGFloat {
        let s = sizes(width: width, low: low)
        return top + 4 * s.row + 3 * s.between + bottom
    }

    public static func places(_ page: Keys.Page, beside of: Keys.Page = .hebrew, width: CGFloat, low: Bool, globe: Bool) -> [Place] {
        let s = sizes(width: width, low: low), rows = Keys.rows(page, beside: of)
        var out: [Place] = []
        func add(_ key: Key, _ x: CGFloat, _ w: CGFloat, _ row: Int) {
            out.append(Place(key: key, frame: CGRect(x: x, y: top + CGFloat(row) * (s.row + s.between), width: w, height: s.row)))
        }
        func letters(_ row: Int, from x: CGFloat, key w: CGFloat) {
            for (i, l) in rows[row].enumerated() { add(.letter(l), x + CGFloat(i) * (w + s.gap), w, row) }
        }
        func long(_ n: Int, _ w: CGFloat) -> CGFloat { CGFloat(n) * w + CGFloat(n - 1) * s.gap }
        let right = width - s.side, wide = s.key * 1.36
        // The end of the line is under two letters and a half, and so are the
        // two keys on the other side together.
        let enter = 2.5 * (s.key + s.gap) - s.gap, half = (enter - s.gap) / 2

        if page == .hebrew {
            // The first row begins half a key in, as the third, and delete ends it.
            letters(0, from: s.side + (s.key + s.gap) / 2, key: s.key)
            add(.delete, right - half, half, 0)
            letters(1, from: s.side, key: s.key)
            letters(2, from: (width - long(rows[2].count, s.key)) / 2, key: s.key)
        } else {
            letters(0, from: s.side, key: s.key)
            letters(1, from: (width - long(rows[1].count, s.key)) / 2, key: s.key)
            let first: Key = page == .english ? .shift : .symbols
            add(first, s.side, wide, 2)
            add(.delete, right - wide, wide, 2)
            if page == .english {
                letters(2, from: (width - long(rows[2].count, s.key)) / 2, key: s.key)
            } else {
                // Five marks share the place of the seven letters.
                let room = long(7, s.key), w = (room - 4 * s.gap) / 5
                letters(2, from: (width - room) / 2, key: w)
            }
        }
        let small: [Key] = [.numbers, .language] + (globe ? [.globe] : [])
        let each = (enter - CGFloat(small.count - 1) * s.gap) / CGFloat(small.count)
        var x = s.side
        for k in small {
            add(k, x, each, 3)
            x += each + s.gap
        }
        add(.space, x, right - enter - s.gap - x, 3)
        add(.enter, right - enter, enter, 3)
        return out
    }

    /// How far a point is from a key.
    public static func distance(_ r: CGRect, _ p: CGPoint) -> CGFloat {
        let dx = max(r.minX - p.x, 0, p.x - r.maxX), dy = max(r.minY - p.y, 0, p.y - r.maxY)
        return dx * dx + dy * dy
    }

    public static func letterSize(_ text: String, low: Bool) -> CGFloat {
        low ? 20 : text.first?.isLowercase == true ? 24 : 22
    }
}
