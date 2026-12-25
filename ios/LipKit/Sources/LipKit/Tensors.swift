import Foundation
import MLX

/// The numbers in a safetensors file. A person's model comes from outside the
/// app, so every size and place in it is checked before it is used.
struct Tensors {
    /// The file's notes (its metadata).
    let notes: [String: String]
    private let data: Data
    private let entries: [String: (type: DType, shape: [Int], bytes: Range<Int>)]

    private static let types: [String: (DType, Int)] = [
        "F32": (.float32, 4), "F16": (.float16, 2), "I8": (.int8, 1), "U8": (.uint8, 1),
    ]

    init(_ file: Data) throws {
        // The header's length in 8 bytes, the header (JSON), then the numbers.
        let data = file.startIndex == 0 ? file : Data(file)
        guard data.count > 8 else { throw ModelError.badFile }
        let length = (0..<8).reduce(UInt64(0)) { $0 | UInt64(data[$1]) << (8 * UInt64($1)) }
        guard length <= 16 << 20, Int(length) <= data.count - 8 else { throw ModelError.badFile }
        let start = 8 + Int(length)
        guard let header = try? JSONSerialization.jsonObject(with: data.subdata(in: 8..<start)) as? [String: Any]
        else { throw ModelError.badFile }
        var entries: [String: (type: DType, shape: [Int], bytes: Range<Int>)] = [:]
        for (name, value) in header where name != "__metadata__" {
            guard let v = value as? [String: Any], let (type, size) = Self.types[v["dtype"] as? String ?? ""],
                  let shape = v["shape"] as? [Int], shape.count <= 4, shape.allSatisfy({ (1...1 << 24).contains($0) }),
                  let at = v["data_offsets"] as? [Int], at.count == 2, at[0] >= 0, at[1] >= at[0], at[1] <= data.count - start,
                  at[1] - at[0] == size * shape.reduce(1, { min($0 * $1, 1 << 38) })
            else { throw ModelError.badFile }
            entries[name] = (type, shape, start + at[0] ..< start + at[1])
        }
        self.data = data
        self.entries = entries
        notes = header["__metadata__"] as? [String: String] ?? [:]
    }

    /// The shape of an array, nil when the file does not have it.
    func shape(_ name: String) -> [Int]? { entries[name]?.shape }

    /// An array, which must have this shape.
    func array(_ name: String, _ shape: [Int]) throws -> MLXArray {
        guard let e = entries[name], e.shape == shape else { throw ModelError.badFile }
        return MLXArray(data.subdata(in: e.bytes), shape, dtype: e.type)
    }

    /// The bytes of an array of bytes.
    func bytes(_ name: String) throws -> Data {
        guard let e = entries[name], e.type == .uint8 else { throw ModelError.badFile }
        return data.subdata(in: e.bytes)
    }
}
