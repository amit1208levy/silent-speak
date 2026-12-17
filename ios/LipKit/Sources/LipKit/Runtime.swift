import MLX

/// One-time MLX setup, done before the first model is made.
enum Runtime {
    static let ready: Void = {
        #if os(Linux)
        // On Linux (used for tests only) MLX's CPU backend builds fused
        // kernels with the system C++ compiler, which fails on half-precision
        // types there. Apple platforms use Metal and keep fusion on.
        compile(enable: false)
        #endif
    }()
}
