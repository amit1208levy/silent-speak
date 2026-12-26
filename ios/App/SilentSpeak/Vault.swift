import CryptoKit
import Foundation
import Security

/// The user's recordings and model, on this phone only. Every file is
/// encrypted (AES-GCM) with a key kept in the Keychain, readable only while
/// the phone is unlocked and never copied to another device or a backup;
/// the files also get the system's file protection and are left out of
/// backups. A file can be written while the phone is locked (a training that
/// finishes in the background saves its model then) but only read once it is
/// unlocked again.
final class Vault {
    enum Failure: Error { case keychain, badName }

    private let root: URL
    private let key: SymmetricKey

    init(folder: String = "vault") throws {
        let base = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                               appropriateFor: nil, create: true)
        var root = base.appendingPathComponent(folder, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true,
                                                attributes: [.protectionKey: FileProtectionType.complete])
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try root.setResourceValues(values)
        self.root = root
        key = try Self.loadKey() ?? Self.makeKey()
    }

    // MARK: files

    /// Names are ours (UUIDs and fixed names), never typed by the user;
    /// anything else is refused so that no path can leave the folder.
    private func url(_ name: String) throws -> URL {
        guard !name.isEmpty, name.count <= 80,
              name.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "." || $0 == "_") }),
              !name.hasPrefix(".")
        else { throw Failure.badName }
        return root.appendingPathComponent(name, isDirectory: false)
    }

    func write(_ data: Data, as name: String) throws {
        let sealed = try AES.GCM.seal(data, using: key).combined!
        try sealed.write(to: try url(name), options: [.atomic, .completeFileProtectionUnlessOpen])
    }

    func read(_ name: String) throws -> Data? {
        let u = try url(name)
        guard FileManager.default.fileExists(atPath: u.path) else { return nil }
        return try AES.GCM.open(AES.GCM.SealedBox(combined: try Data(contentsOf: u)), using: key)
    }

    /// Whether there is a file by that name (nothing is read).
    func has(_ name: String) -> Bool {
        (try? url(name)).map { FileManager.default.fileExists(atPath: $0.path) } ?? false
    }

    func delete(_ name: String) throws {
        let u = try url(name)
        if FileManager.default.fileExists(atPath: u.path) { try FileManager.default.removeItem(at: u) }
    }

    func names(suffix: String) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []).filter { $0.hasSuffix(suffix) }
    }

    /// How many files end with the suffix, and their size on disk.
    func usage(suffix: String) -> (count: Int, bytes: Int64) {
        names(suffix: suffix).reduce((0, Int64(0))) { acc, n in
            let size = (try? url(n)).flatMap { try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize } ?? 0
            return (acc.0 + 1, acc.1 + Int64(size))
        }
    }

    /// Everything, key included: what "delete my data" does.
    func eraseAll() throws {
        try FileManager.default.removeItem(at: root)
        _ = SecItemDelete(Self.query as CFDictionary)
    }

    // MARK: key

    private static let query: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: "silentspeak.vault",
        kSecAttrAccount as String: "key",
    ]

    private static func loadKey() throws -> SymmetricKey? {
        var q = query
        q[kSecReturnData as String] = true
        var item: CFTypeRef?
        switch SecItemCopyMatching(q as CFDictionary, &item) {
        case errSecSuccess:
            guard let data = item as? Data, data.count == 32 else { throw Failure.keychain }
            return SymmetricKey(data: data)
        case errSecItemNotFound: return nil
        default: throw Failure.keychain
        }
    }

    private static func makeKey() throws -> SymmetricKey {
        let key = SymmetricKey(size: .bits256)
        var q = query
        q[kSecValueData as String] = key.withUnsafeBytes { Data($0) }
        q[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        guard SecItemAdd(q as CFDictionary, nil) == errSecSuccess else { throw Failure.keychain }
        return key
    }
}
