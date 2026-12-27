import Foundation
import LipKit

/// English mode's ready reader, as the build puts it in the app (see Encoder).
extension StockModel {
    private static var bundled: URL? {
        Bundle.main.url(forResource: "en_reader", withExtension: "safetensors", subdirectory: "Lips")
    }

    static let isBundled = bundled != nil

    convenience init() throws {
        guard let url = Self.bundled else { throw Failure.missing }
        try self.init(url)
    }
}
