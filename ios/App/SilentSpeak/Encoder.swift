import Foundation
import LipKit

/// The lip encoder that the build puts in the app: with English's reader, in
/// the "Lips" folder, made by CI (ios/tools/lip_files.py). A build without it
/// still runs, with recording turned off.
typealias Encoder = MouthEncoder

extension MouthEncoder {
    private static var bundled: URL? {
        Bundle.main.url(forResource: "lip_encoder", withExtension: "safetensors", subdirectory: "Lips")
    }

    static var isBundled: Bool { bundled != nil }

    convenience init() throws {
        guard let url = Self.bundled else { throw Failure.missing }
        try self.init(url)
    }
}
