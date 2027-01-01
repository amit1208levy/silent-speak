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
        var cpuOnly = false
    }
    private static let state = State()

    /// Set by the app: true while it is not on the screen.
    public static var inBackground: Bool {
        get { state.lock.withLock { state.background } }
        set { state.lock.withLock { state.background = newValue } }
    }

    /// Set by the app while the person may leave it at any moment with a model
    /// being loaded or reading (the keyboard mode): nothing uses the GPU then,
    /// also in front, and what is loaded meanwhile never does.
    public static var onlyCPU: Bool {
        get { state.lock.withLock { state.cpuOnly } }
        set { state.lock.withLock { state.cpuOnly = newValue } }
    }

    /// Runs body on the CPU while in the background, otherwise on the
    /// enclosing default device (an enclosing CPU choice is kept).
    public static func run<R>(_ body: () throws -> R) rethrows -> R {
        inBackground || onlyCPU ? try Device.withDefaultDevice(.cpu, body) : try body()
    }

    /// The same, for a network that may not use the GPU at all (see check).
    static func run<R>(gpu: Bool, _ body: () throws -> R) rethrows -> R {
        gpu ? try run(body) : try Device.withDefaultDevice(.cpu, body)
    }

    /// Which device a network from a file may use: true for the GPU, false
    /// for the CPU. `passes` tries it on what the file has for that, and says
    /// whether it gave what the computer that made the file got. Throws when
    /// it does on neither, or when iOS refuses the work (the app left the
    /// screen).
    static func check(_ passes: () throws -> Bool) throws -> Bool {
        do {
            if !onlyCPU, try run(passes) { return true }
        } catch where !isBackgroundRefusal(error.localizedDescription) {}
        guard try run(gpu: false, passes) else { throw ModelError.badFile }
        return false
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

    /// Runs body on a new thread with a large stack, and waits for it.
    /// MLX builds a gradient by recursing through the whole computation, one
    /// level per operation in a chain, and a GRU over a 20-second clip
    /// chains thousands of them (each frame waits for the one before, in two
    /// layers, and the CTC loss again). A background thread's stack (512 KB)
    /// ran out: the app crashed while training on long clips. Only touched
    /// pages of the stack use memory.
    public static func onBigStack<R>(megabytes: Int = 256, _ body: @escaping () -> R) -> R {
        let box = StackBox(body)
        let done = DispatchSemaphore(value: 0)
        let thread = Thread {
            box.run()
            done.signal()
        }
        thread.stackSize = megabytes << 20
        thread.qualityOfService = .userInitiated
        thread.start()
        done.wait()
        return box.result!
    }

    /// Whether an MLX error message is iOS refusing GPU work from the
    /// background (the work can be done again on the CPU).
    public static func isBackgroundRefusal(_ message: String) -> Bool {
        message.contains("BackgroundExecutionNotPermitted") || message.contains("GPU work from background")
    }
}

/// Carries the work to the big-stack thread and its result back.
private final class StackBox<R>: @unchecked Sendable {
    private var body: (() -> R)?
    var result: R?
    init(_ body: @escaping () -> R) { self.body = body }
    func run() {
        result = body?()
        body = nil
    }
}
