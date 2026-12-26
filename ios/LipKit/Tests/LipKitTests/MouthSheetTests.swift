import Foundation
import Testing
@testable import LipKit

@Suite struct MouthSheetTests {
    static let side = MouthCrop.size

    /// Crops of nobody: shading, a mouth that opens and closes and a camera's
    /// noise, about as hard to pack as real ones.
    static func crops(_ frames: Int) -> Data {
        var out = Data(capacity: frames * side * side), random: UInt32 = 1
        for t in 0..<frames {
            let open = 12 + 8 * sin(Double(t) / 3)
            for y in 0..<side {
                for x in 0..<side {
                    let (dx, dy) = ((Double(x) - 48) / 30, (Double(y) - 52) / open)
                    let level = dx * dx + dy * dy < 1 ? 50 + 10 * sin(Double(x) / 5)
                        : 125 + 25 * sin(Double(x) / 17) + 20 * cos(Double(y) / 13)
                    random = random &* 1_664_525 &+ 1_013_904_223
                    out.append(UInt8(max(0, min(255, (level + Double((random >> 16) % 11) - 5).rounded()))))
                }
            }
        }
        return out
    }

    @Test func cropsLieSideBySide() throws {
        // Crop k has the level k, and 200 + k in its second row's third place.
        let n = Self.side * Self.side
        var crops = Data()
        for k in 0..<18 {
            var c = Data(repeating: UInt8(k), count: n)
            c[Self.side + 2] = UInt8(200 + k)
            crops.append(c)
        }
        let p = try #require(MouthSheet.lay(crops, frames: 18))
        #expect(p.width == 16 * 96 && p.height == 2 * 96 && p.pixels.count == p.width * p.height)
        func level(_ place: Int, _ y: Int, _ x: Int) -> UInt8 {
            p.pixels[(place / 16 * 96 + y) * p.width + place % 16 * 96 + x]
        }
        for place in 0..<32 {
            let k = min(place, 17)                          // the last row is filled up with the last crop
            #expect(level(place, 0, 0) == k && level(place, 95, 95) == k && level(place, 1, 2) == 200 + k)
        }
        #expect(MouthSheet.lay(crops, frames: 17) == nil && MouthSheet.lay(Data(), frames: 0) == nil)
    }

    @Test func distanceIsTheRootOfTheMeanSquare() {
        #expect(MouthSheet.distance([1, 2, 3, 4], [1, 2, 3, 8]) == 2)
        #expect(MouthSheet.distance([1], []) == .infinity)
    }

    #if canImport(ImageIO)
    @Test func aJPEGKeepsTheCrops() throws {
        let frames = 40, crops = Self.crops(frames)
        let picture = try #require(MouthSheet.lay(crops, frames: frames))
        for quality in stride(from: 0.4, through: 1, by: 0.1) {
            let made = try #require(MouthSheet.encode(picture, quality: quality))
            let back = try #require(MouthSheet.decode(made))
            print("↳ quality \(quality): \(made.count / frames) bytes a frame,",
                  "moved \(MouthSheet.distance(picture.pixels, back.pixels))")
        }
        let jpeg = try #require(MouthSheet.jpeg(crops, frames: frames))
        let back = try #require(MouthSheet.decode(jpeg))
        #expect(back.width == picture.width && back.height == picture.height)
        #expect(MouthSheet.distance(picture.pixels, back.pixels) <= MouthSheet.most)
        print("↳ kept: \(jpeg.count / frames) bytes a frame")
        #expect(jpeg.count < 2500 * frames)
        // One grey component of 8 bits, so that no reader makes colours of it.
        let bytes = [UInt8](jpeg)
        var i = 2
        while i + 9 < bytes.count, !(0xC0...0xC2).contains(bytes[i + 1]) {
            #expect(bytes[i] == 0xFF)
            i += 2 + Int(bytes[i + 2]) << 8 + Int(bytes[i + 3])
        }
        #expect(bytes[i + 4] == 8 && bytes[i + 9] == 1)
    }
    #endif
}
