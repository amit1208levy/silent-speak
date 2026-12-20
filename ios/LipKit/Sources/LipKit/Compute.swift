import Foundation
import MLX

/// Where MLX work runs. An iPhone may not use the GPU while its app is in the
/// background: iOS refuses the work and the whole computation fails. So the
/// app tells LipKit when it leaves the screen (`inBackground`), and each
/// small piece of work (one training step, one recording read, one batch of
/// candidates) checks just before it starts and runs on the CPU then.
/// Deciding once for a long job is not enough: the app can leave in the
/// middle of it.
public enum Compute {
    private final class State: @unchecked Sendable {
        let lock = NSLock()
        var background = false
    }
    private static let state = State()

    /// Set by the app: true while it is not on the screen.
    public static var inBackground: Bool {
        get { state.lock.withLock { state.background } }
        set { state.lock.withLock { state.background = newValue } }
    }

    /// Runs body on the CPU while in the background, otherwise on the
    /// enclosing default device (an enclosing CPU choice is kept).
    public static func run<R>(_ body: () throws -> R) rethrows -> R {
        inBackground ? try Device.withDefaultDevice(.cpu, body) : try body()
    }

    /// After iOS refuses GPU work, MLX keeps the error in each stream that
    /// touched the failed work, and throws it again at that stream's next use:
    /// the CPU stream too, when a CPU step waited for a GPU result. And MLX
    /// clears the CPU stream's error only on the app's main thread, never on
    /// the training's own thread, so a retry on the CPU failed again at once
    /// with the same message. This throws the kept errors away: the CPU
    /// stream's always; the GPU stream's only when `gpu` is true, which must
    /// be in the foreground (clearing it runs a tiny piece of GPU work). Call
    /// it when nothing else is using MLX.
    public static func clearStaleErrors(gpu: Bool) {
        withErrorHandler({ _ in }) {
            Stream.cpu.synchronize()
            Device.withDefaultDevice(.cpu) {
                let one = MLXArray(Float(1)) + 1
                eval(one)
            }
            Stream.cpu.synchronize()
            if gpu {
                Device.withDefaultDevice(.gpu) {
                    let one = MLXArray(Float(1)) + 1
                    eval(one)
                }
                Stream.gpu.synchronize()
            }
        }
    }

    /// Whether an MLX error message is iOS refusing GPU work from the
    /// background (the work can be done again on the CPU).
    public static func isBackgroundRefusal(_ message: String) -> Bool {
        message.contains("BackgroundExecutionNotPermitted") || message.contains("GPU work from background")
    }
}
