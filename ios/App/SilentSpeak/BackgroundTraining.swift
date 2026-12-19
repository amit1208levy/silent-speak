import BackgroundTasks
import Foundation

/// Lets a training the person started keep going after they leave the app
/// (iOS 26's continued processing task). iOS shows its progress on the Lock
/// Screen, where it can also be cancelled; that stops the training, which
/// keeps the best model so far. An iPhone may not use the GPU in the
/// background, so the training moves to the CPU there (see Coach.moved),
/// which is slower.
@available(iOS 26.0, *)
@MainActor
final class BackgroundTraining {
    private let title: String
    private let stop: @MainActor () -> Void
    private var task: BGContinuedProcessingTask?
    private var finished = false
    private var success = false

    /// True once iOS has started the task: from then on leaving the app does
    /// not stop the training.
    var running: Bool { task != nil && !finished }

    init(title: String, stop: @escaping @MainActor () -> Void) {
        self.title = title
        self.stop = stop
    }

    /// Asks iOS for the task. Must be called when the person taps "train",
    /// with the app in front. If iOS says no, training works as before: it
    /// stops when the app goes to the background. Returns whether iOS took it.
    @discardableResult
    func start() -> Bool {
        guard let bundle = Bundle.main.bundleIdentifier else { return false }
        // One identifier per training: a handler can be registered only once
        // for an identifier. Info.plist allows "<bundle>.train.*".
        let id = "\(bundle).train.\(UUID().uuidString)"
        let registered = BGTaskScheduler.shared.register(forTaskWithIdentifier: id, using: .main) { [weak self] task in
            MainActor.assumeIsolated {
                guard let task = task as? BGContinuedProcessingTask else {
                    task.setTaskCompleted(success: false)
                    return
                }
                guard let self, !self.finished else {
                    task.setTaskCompleted(success: self?.success ?? false)
                    return
                }
                self.task = task
                task.progress.totalUnitCount = 100
                task.expirationHandler = { [weak self] in
                    Task { @MainActor in
                        Diagnostics.stage("האימון ברקע בוטל")
                        self?.stop()
                    }
                }
            }
        }
        guard registered else {
            Diagnostics.stage("אימון ברקע: הרישום נכשל")
            return false
        }
        let request = BGContinuedProcessingTaskRequest(identifier: id, title: title, subtitle: "מתחיל…")
        // Run now or not at all: the training is already running in front.
        request.strategy = .fail
        do {
            try BGTaskScheduler.shared.submit(request)
            return true
        } catch {
            Diagnostics.stage("אימון ברקע לא זמין (\((error as NSError).code))")
            return false
        }
    }

    /// After each round of training.
    func report(_ epoch: Int, of epochs: Int) {
        guard let task, !finished else { return }
        task.progress.completedUnitCount = Int64(min(99, 100 * epoch / max(epochs, 1)))
        task.updateTitle(title, subtitle: "סבב \(epoch) מתוך \(epochs)")
    }

    /// When the training ends, whichever way.
    func finish(success: Bool) {
        guard !finished else { return }
        finished = true
        self.success = success
        guard let task else { return }
        task.progress.completedUnitCount = 100
        task.updateTitle(title, subtitle: success ? "הסתיים" : "נעצר")
        task.setTaskCompleted(success: success)
        self.task = nil
    }
}
