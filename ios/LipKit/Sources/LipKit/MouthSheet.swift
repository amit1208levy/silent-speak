import Foundation
#if canImport(ImageIO)
import CoreGraphics
import ImageIO
#endif

/// A recording's mouth crops (96x96 grey, one a frame) as one grey JPEG, for
/// taking hours of recordings to a computer: side by side, sixteen in a row,
/// the last row filled up with the last crop. That is a fifth of what they
/// take packed without loss. ios/tools/read_export.py cuts them apart again.
///
/// Every crop begins where one of JPEG's 8x8 blocks does, so it leaves no
/// trace in its neighbours.
public enum MouthSheet {
    public static let columns = 16
    /// How far the grey levels (0 to 255) may move, as the root of the mean
    /// square. Two days of recordings that a deep model had not learned from
    /// were read as well from pictures like that as from the crops themselves
    /// (43.9% and 44.8% of the sounds wrong, instead of 43.7% and 44.4%).
    public static let most = 3.2
    /// JPEG has no taller pictures. This one is seven minutes in one recording.
    static let tallest = 65_500

    struct Picture: Equatable {
        let width: Int
        let height: Int
        var pixels: [UInt8]
    }

    /// The crops (frames x 96 x 96 bytes) side by side.
    static func lay(_ crops: Data, frames: Int) -> Picture? {
        let side = MouthCrop.size, rows = (frames + columns - 1) / columns
        guard frames > 0, crops.count == frames * side * side, rows * side <= tallest else { return nil }
        let width = columns * side
        var pixels = [UInt8](repeating: 0, count: width * rows * side)
        crops.withUnsafeBytes { from in
            pixels.withUnsafeMutableBytes { to in
                for place in 0..<rows * columns {
                    let crop = min(place, frames - 1) * side * side
                    let corner = (place / columns) * side * width + (place % columns) * side
                    for y in 0..<side {
                        to.baseAddress!.advanced(by: corner + y * width)
                            .copyMemory(from: from.baseAddress!.advanced(by: crop + y * side), byteCount: side)
                    }
                }
            }
        }
        return Picture(width: width, height: rows * side, pixels: pixels)
    }

    /// The crops as a JPEG, or nil when that cannot be done on this system.
    /// Each picture is opened again and compared before it is trusted; one
    /// that moved the grey levels too far is made anew at a higher quality.
    public static func jpeg(_ crops: Data, frames: Int) -> Data? {
        guard let picture = lay(crops, frames: frames) else { return nil }
        for quality in [0.6, 0.7, 0.8, 0.9, 1] {
            guard let made = encode(picture, quality: quality), let back = decode(made),
                  back.width == picture.width, back.height == picture.height else { return nil }
            if distance(picture.pixels, back.pixels) <= most { return made }
        }
        return nil
    }

    static func distance(_ a: [UInt8], _ b: [UInt8]) -> Double {
        guard a.count == b.count, !a.isEmpty else { return .infinity }
        var sum = 0
        for i in a.indices {
            let d = Int(a[i]) - Int(b[i])
            sum += d * d
        }
        return (Double(sum) / Double(a.count)).squareRoot()
    }

    #if canImport(ImageIO)
    static func encode(_ picture: Picture, quality: Double) -> Data? {
        let out = NSMutableData()
        guard let bytes = CGDataProvider(data: Data(picture.pixels) as CFData),
              let image = CGImage(width: picture.width, height: picture.height, bitsPerComponent: 8, bitsPerPixel: 8,
                                  bytesPerRow: picture.width, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: bytes,
                                  decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let file = CGImageDestinationCreateWithData(out, "public.jpeg" as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(file, image, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        return CGImageDestinationFinalize(file) ? out as Data : nil
    }

    /// The picture's own grey levels, as any reader of the file sees them:
    /// not drawn, which would fit them to a colour space.
    static func decode(_ jpeg: Data) -> Picture? {
        guard let file = CGImageSourceCreateWithData(jpeg as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(file, 0, [kCGImageSourceShouldCache: false] as CFDictionary),
              image.bitsPerComponent == 8, image.bitsPerPixel == 8,
              let bytes = image.dataProvider?.data as Data? else { return nil }
        let (width, height, row) = (image.width, image.height, image.bytesPerRow)
        guard row >= width, bytes.count >= row * (height - 1) + width else { return nil }
        var pixels = [UInt8]()
        pixels.reserveCapacity(width * height)
        for y in 0..<height {
            let start = bytes.startIndex + y * row
            pixels.append(contentsOf: bytes[start..<start + width])
        }
        return Picture(width: width, height: height, pixels: pixels)
    }
    #else
    static func encode(_ picture: Picture, quality: Double) -> Data? { nil }
    static func decode(_ jpeg: Data) -> Picture? { nil }
    #endif
}
