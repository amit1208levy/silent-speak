/// The letters of the keyboard, each row from left to right.
public enum Keys {
    public enum Page: Sendable { case hebrew, english, numbers, symbols }

    /// `beside`: the letters that the marks are beside, whose quotes and money they have.
    public static func rows(_ page: Page, beside letters: Page = .hebrew) -> [[String]] {
        let he = letters == .hebrew
        let rows: [String] = switch page {
        case .hebrew: ["קראטוןםפ", "שדגכעיחלךף", "זסבהנמצתץ"]
        case .english: ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
        case .numbers: ["1234567890", he ? "-/:;()₪&@״" : "-/:;()$&@\"", he ? ".,?!׳" : ".,?!'"]
        case .symbols: ["[]{}#%^*+=", he ? "_\\|~<>$€£•" : "_\\|~<>€£¥•", ".,?!'"]
        }
        return rows.map { $0.map(String.init) }
    }
}

/// How a text that was read goes into what is being written.
public enum Typing {
    /// With a space before it when it would touch a word, and one after it.
    public static func insertion(_ text: String, after before: String?) -> String {
        let touches = before?.last.map { !$0.isWhitespace && !"([{\"'־".contains($0) } ?? false
        return (touches ? " " : "") + text + " "
    }

    /// How many times to delete to take `typed` out again; nil when it is no
    /// longer what stands before the cursor.
    public static func undo(_ typed: String, before: String?) -> Int? {
        guard !typed.isEmpty, before?.hasSuffix(typed) == true else { return nil }
        return typed.count
    }
}
