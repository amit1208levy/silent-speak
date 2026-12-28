import Foundation
import LipLink
import Security

/// Where the keyboard and the app leave each other their one item (Link): in
/// the Keychain, in a group that only this app and its keyboard are signed
/// for, so no other app can read or write there. Readable only while the
/// phone is unlocked, never copied to another device or a backup.
struct LinkStore {
    enum Item: String, CaseIterable { case ask, session }

    /// The Keychain group, written in both Info.plists by project.yml.
    private let group: String

    /// The app's own link, by which the keyboard opens it: it carries nothing,
    /// and what is asked is in the store.
    static var link: URL? {
        (Bundle.main.object(forInfoDictionaryKey: "LipLinkScheme") as? String).flatMap { URL(string: "\($0)://window") }
    }

    /// Nil when this build was not signed for the group.
    init?() {
        guard let group = Bundle.main.object(forInfoDictionaryKey: "LipLinkGroup") as? String, !group.isEmpty else { return nil }
        self.group = group
        var q = query(.session)
        q[kSecReturnAttributes as String] = true
        let status = SecItemCopyMatching(q as CFDictionary, nil)
        guard status == errSecSuccess || status == errSecItemNotFound else { return nil }
    }

    private func query(_ item: Item) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: "silentspeak.link",
         kSecAttrAccount as String: item.rawValue,
         kSecAttrAccessGroup as String: group]
    }

    /// Writes the item and rings for the other side.
    @discardableResult
    func write(_ data: Data?, as item: Item) -> Bool {
        guard let data else { return false }
        let value: [String: Any] = [kSecValueData as String: data]
        var status = SecItemUpdate(query(item) as CFDictionary, value as CFDictionary)
        if status == errSecItemNotFound {
            var q = query(item)
            q[kSecValueData as String] = data
            q[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
            status = SecItemAdd(q as CFDictionary, nil)
        }
        guard status == errSecSuccess else { return false }
        Bell.ring(name(item))
        return true
    }

    func read(_ item: Item) -> Data? {
        var q = query(item), found: CFTypeRef?
        q[kSecReturnData as String] = true
        guard SecItemCopyMatching(q as CFDictionary, &found) == errSecSuccess else { return nil }
        return found as? Data
    }

    func delete(_ item: Item) { SecItemDelete(query(item) as CFDictionary) }

    /// Calls `then` on the main thread whenever the item is written.
    func listen(to item: Item, _ then: @escaping () -> Void) -> Bell { Bell(name(item), then) }

    private func name(_ item: Item) -> String { "\(group).\(item.rawValue)" }
}

/// iOS's notifications between apps. They carry nothing, and any app may ring
/// them: whoever hears one looks in the store, where no other app writes.
final class Bell {
    private let name: CFNotificationName
    private let heard: () -> Void

    init(_ name: String, _ heard: @escaping () -> Void) {
        self.name = CFNotificationName(name as CFString)
        self.heard = heard
        CFNotificationCenterAddObserver(
            CFNotificationCenterGetDarwinNotifyCenter(), Unmanaged.passUnretained(self).toOpaque(),
            { _, me, _, _, _ in
                guard let me else { return }
                let bell = Unmanaged<Bell>.fromOpaque(me).takeUnretainedValue()
                DispatchQueue.main.async { bell.heard() }
            },
            name as CFString, nil, .deliverImmediately)
    }

    deinit {
        CFNotificationCenterRemoveObserver(CFNotificationCenterGetDarwinNotifyCenter(),
                                           Unmanaged.passUnretained(self).toOpaque(), name, nil)
    }

    static func ring(_ name: String) {
        CFNotificationCenterPostNotification(CFNotificationCenterGetDarwinNotifyCenter(),
                                             CFNotificationName(name as CFString), nil, nil, true)
    }
}
