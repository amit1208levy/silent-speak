import Foundation
import LipKit

/// English mode's ready reader, as the build puts it in the app
/// (ios/tools/convert_reader.py).
extension StockModel {
    private static var parts: (decoder: URL, ctc: URL, units: String)? {
        guard let decoder = Bundle.main.url(forResource: "LipDecoder", withExtension: "mlmodelc"),
              let ctc = Bundle.main.url(forResource: "LipCTC", withExtension: "mlmodelc"),
              let units = Bundle.main.url(forResource: "en_units", withExtension: "txt")
                  .flatMap({ try? String(contentsOf: $0, encoding: .utf8) })
        else { return nil }
        return (decoder, ctc, units)
    }

    static let isBundled = parts != nil

    convenience init() throws {
        guard let parts = Self.parts else { throw Failure.missing }
        try self.init(decoder: parts.decoder, ctc: parts.ctc, units: parts.units)
    }
}
