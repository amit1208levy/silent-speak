import Foundation
import LipKit

/// The visual encoder that the build puts in the app
/// (ios/tools/convert_encoder.py); a build without it still runs, with
/// recording turned off.
typealias Encoder = LipEncoder

extension LipEncoder {
    private static var bundled: URL? { Bundle.main.url(forResource: "LipEncoder", withExtension: "mlmodelc") }

    static var isBundled: Bool { bundled != nil }

    convenience init() throws {
        guard let url = Self.bundled else { throw Failure.missing }
        try self.init(url)
    }
}
