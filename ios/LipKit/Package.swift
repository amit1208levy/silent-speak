// swift-tools-version: 6.0
// LipKit: the personal lip-reading model (train, read, rank) that runs on the
// iPhone. Pure Swift on top of MLX, so it also builds and is tested on macOS
// and Linux (CPU).
import PackageDescription

let package = Package(
    name: "LipKit",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "LipKit", targets: ["LipKit"]),
        // What the keyboard and the app tell each other; without MLX, for
        // which a keyboard has no memory.
        .library(name: "LipLink", targets: ["LipLink"]),
        .executable(name: "lipbench", targets: ["lipbench"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.1"),
    ],
    targets: [
        .target(
            name: "LipKit",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ]
        ),
        .target(name: "LipLink"),
        .testTarget(name: "LipLinkTests", dependencies: ["LipLink"]),
        .executableTarget(name: "lipbench", dependencies: ["LipKit"]),
        .testTarget(name: "LipKitTests", dependencies: ["LipKit"], resources: [.copy("Fixtures")]),
    ]
)
