import AVFoundation
import AVKit
import Combine
import LipKit
import LipLink
import SwiftUI
import UIKit

/// The keyboard mode: a small window of the app, as in a video call, stays
/// over whatever other app is in front, and with it the camera goes on. The
/// Silent Speak keyboard asks for a clip (LinkStore), the lips are read here,
/// and the keyboard types the text.
///
/// iOS gives neither a keyboard nor the Dynamic Island the camera; an app
/// keeps it in the background only for such a window (iOS 18). The window
/// takes no touches, and is opened while the app is in front. Reading then
/// runs on the processor: no app may use the GPU in the background.
///
/// So that the app need not be opened each time, the window stays until the
/// person closes it: when nobody uses it, or the phone is locked, only the
/// camera and the microphone go off, and the keyboard's button turns them on
/// again. Who reads goes by the letters of the keyboard.
@MainActor
final class KeyboardMode: NSObject, ObservableObject {
    enum Stage: Equatable { case off, starting, on, failed(String) }

    @Published private(set) var stage = Stage.off
    @Published private(set) var phase = Session.Phase.off

    /// The window's picture on the app's own screen, from which it floats.
    let inline = LipWindow()
    private let floating = LipWindow()

    /// The camera goes off when nobody used it for this long.
    static let idleMinutes = 15.0
    /// How long the camera may take to come on again behind another app (s),
    /// and after how long that is tried without the microphone.
    private static let longestWaking = 5.0, wakingWithMic = 2.0
    /// How long a clip waits for the mouth to be seen well.
    private static let mouthPatience = 6.0

    private var side = AppSide()
    private var store: LinkStore?
    private var bell: Bell?
    private var pip: AVPictureInPictureController?
    private var goingBack = false
    /// Who reads now, one of these two.
    private var coach: Coach?
    /// A coach for each language: the app's own, and another that lives as
    /// long as the mode is on, so that the screens stay as they are.
    private var coaches: [Language: Coach] = [:]
    private var home: Coach?
    private var camera: Camera?
    /// The transcriber, when a whisper's sound is read beside the lips.
    private var ears: Transcriber?
    private var watched: Set<AnyCancellable> = []
    private var clock: Timer?
    private var used = Date()
    private var askedAt = Date()
    private var beganAt: Date?
    /// No picture comes from the camera: iOS says that it took it, or no frame
    /// has come for a while.
    private var cameraLost: Bool { interrupted || silent }
    private var interrupted = false
    private var silent = false
    /// What iOS said of it, for the window: the reason's or the error's number.
    private var cameraNote = ""
    private var revivedAt = Date.distantPast
    private static let longestSilence = 1.5
    /// The camera is off until the keyboard's button is pressed.
    @Published private(set) var asleep = false
    private var wakingSince: Date?

    var isOn: Bool { stage == .on || stage == .starting }

    // MARK: on and off

    /// With `whisper` the microphone is on too, and a clip is read from its
    /// sound and the lips together, as in the test mode. `tongue`: the
    /// keyboard's letters, if it opened the app.
    func start(_ home: Coach, _ camera: Camera, _ transcriber: Transcriber, whisper: Bool, tongue: Tongue? = nil) {
        guard !isOn else { return }
        guard AVPictureInPictureController.isPictureInPictureSupported() else { return fail("הטלפון הזה לא תומך בחלון צף.") }
        guard let store = LinkStore() else { return fail("הגרסה הזאת לא נחתמה עם הקשר למקלדת.") }
        guard !home.training else { return fail("המודל מתאמן עכשיו. אפשר להפעיל כשהאימון ייגמר.") }
        stage = .starting
        Compute.onlyCPU = true
        coaches = Dictionary(uniqueKeysWithValues: Language.allCases.map { ($0, $0 == home.language ? home : Coach(language: $0)) })
        self.home = home
        let unread = Set(coaches.filter { !$0.value.canType }.keys.compactMap { Tongue(rawValue: $0.rawValue) })
        let first = tongue.flatMap { unread.contains($0) ? nil : Language(rawValue: $0.rawValue) } ?? home.language
        coach = coaches[first]
        if let coach, coach !== home { handOver(from: home, to: coach) }
        self.camera = camera
        self.store = store
        store.delete(.ask)
        side = AppSide(tongue: Tongue(rawValue: first.rawValue), unread: unread)
        used = Date()
        interrupted = false
        silent = false
        asleep = false
        wakingSince = nil
        cameraNote = ""
        // On for both languages, if either is heard: iOS may refuse to turn a
        // microphone on later, behind another app.
        ears = whisper && coaches.values.contains(where: Self.canHear) ? transcriber : nil
        if ears != nil {
            camera.keepsAudio = true
            camera.enableAudio()
        }
        camera.showInWindow(true) { [weak self] in self?.reachedLongest() }
        watch(camera)
        bell = store.listen(to: .ask) { [weak self] in
            MainActor.assumeIsolated { self?.hear() }
        }
        clock = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
        tell()
        Task {
            guard await camera.keepInBackground(true) else {
                return end(because: "כדי שהמצלמה תעבוד מעל אפליקציות אחרות צריך iOS 18 או חדש יותר.")
            }
            if ears == nil { await transcriber.unload()?.value }
            guard stage == .starting else { return }
            // The window first: the person can go back to where they write
            // while the model is loaded.
            await float()
            await load()
        }
    }

    /// Has whoever reads now in memory, and says so to the keyboard.
    private func load() async {
        guard stage == .on, let mine = coach else { return }
        if let ears, !Self.canHear(mine), (1..<1500).contains(Coach.freeMB) { await ears.unload()?.value }
        var ready = await mine.prepareToRead()
        // iOS refuses what is on the GPU as the app leaves the screen: again
        // then, on the processor.
        for _ in 0..<2 where !ready && stage == .on && coach === mine {
            try? await Task.sleep(nanoseconds: 700_000_000)
            ready = await mine.prepareToRead()
        }
        guard stage == .on, coach === mine else { return }
        guard ready else { return end(because: "לא הצלחתי לטעון את המודל שקורא.") }
        side.ready()
        turn()                                                // the letters may have changed meanwhile
        tell()
        // The transcriber after that: iOS may take minutes to prepare it,
        // and until it is there, or if it does not fit, the lips are read alone.
        guard let ears, coach === mine else { return }
        await mine.prepareToHear(ears)
        if stage != .on { ears.unload() }                     // turned off meanwhile
    }

    /// Changes who reads to the language of the keyboard's letters, when it is
    /// another and nothing is being read.
    private func turn() {
        guard stage == .on, let old = coach, old.pending == 0,
              let next = side.turns().flatMap({ Language(rawValue: $0.rawValue) }).flatMap({ coaches[$0] }) else { return }
        handOver(from: old, to: next)
        coach = next
        tell()
        Task { await load() }
    }

    /// One reader in memory at a time; the lip encoder serves every language.
    private func handOver(from old: Coach, to next: Coach) {
        next.adoptEncoder(from: old)
        old.deep?.unload()
        old.unloadEncoder()
    }

    /// Opens the window; from then on the keyboard is answered.
    private func float() async {
        let content = AVPictureInPictureVideoCallViewController()
        // A low strip. iOS decides how large the window is: 240 by 300 came
        // out two thirds of the screen wide, and larger than asked for.
        content.preferredContentSize = CGSize(width: 240, height: 56)
        floating.frame = content.view.bounds
        floating.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        content.view.addSubview(floating)
        let pip = AVPictureInPictureController(
            contentSource: .init(activeVideoCallSourceView: inline, contentViewController: content))
        pip.delegate = self
        // Also when it was closed here and the person then leaves the app.
        pip.canStartPictureInPictureAutomaticallyFromInline = true
        self.pip = pip
        for _ in 0..<50 where !pip.isPictureInPicturePossible {
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        guard stage == .starting else { return }
        guard pip.isPictureInPicturePossible else { return end(because: "iOS לא נתן לפתוח חלון צף.") }
        stage = .on
        tell()
        pip.startPictureInPicture()
    }

    func stop() { end(because: nil) }

    /// Opens the window again where the mode is on and it was closed.
    func show() {
        guard stage == .on else { return }                    // on its way up
        used = Date()
        wake()
        if let pip, !pip.isPictureInPictureActive { pip.startPictureInPicture() } else { WindowRequest.shared.done() }
    }

    private func fail(_ why: String) {
        stage = .failed(why)
        WindowRequest.shared.done()
    }

    /// `gone`: in the middle of a clip that the camera did not come on for.
    private func end(because why: String?, gone: Bool = false) {
        guard isOn else { return }
        WindowRequest.shared.done()
        stage = why.map(Stage.failed) ?? .off
        if camera?.recording == true { camera?.stopRecording { _ in } }
        gone ? side.gone() : side.off()
        tell()
        store?.delete(.ask)
        bell = nil
        store = nil
        clock?.invalidate()
        clock = nil
        watched = []
        let pip = pip
        self.pip = nil
        pip?.delegate = nil
        pip?.canStartPictureInPictureAutomaticallyFromInline = false
        pip?.stopPictureInPicture()
        pip?.contentSource = nil
        if let camera {
            camera.keepsAudio = false
            if ears != nil { camera.disableAudio() }
            camera.showInWindow(false)
            let front = UIApplication.shared.applicationState != .background
            if front, asleep { camera.start() }               // for the app's own screens
            Task {
                _ = await camera.keepInBackground(false)
                if !front { camera.stop() }
            }
        }
        camera = nil
        // Its place is for whatever the next screen needs.
        // (What was loaded here runs on the processor alone.)
        for c in coaches.values {
            c.deep?.unload()
            c.unloadEncoder()
        }
        Compute.onlyCPU = false
        ears?.unload()
        ears = nil
        coach = nil
        coaches = [:]
        home = nil
        asleep = false
        wakingSince = nil
    }

    // MARK: the camera rests

    /// Turns the camera and the microphone off, and leaves the window.
    private func rest() {
        guard stage == .on, !asleep, let camera else { return }
        dropRecording()
        side.fail(.noCamera)
        asleep = true
        wakingSince = nil
        camera.stop()
        for w in [inline, floating] { w.mouth.image = nil }
        tell()
    }

    /// Turns them on again. iOS may refuse that behind another app; it is then
    /// seen by that no picture comes (tick).
    private func wake() {
        guard asleep, wakingSince == nil, let camera else { return }
        wakingSince = Date()
        camera.start()
        draw()
    }

    private func sleeps(_ now: Date) {
        guard let camera else { return }
        // (The app in front turns it on by itself.)
        if camera.state == .running, camera.silence < Self.longestSilence {
            asleep = false
            wakingSince = nil
            interrupted = false
            silent = false
            used = now
            askedAt = now                                     // the mouth is looked for from now
            return draw()
        }
        guard let wakingSince else { return }
        let waited = now.timeIntervalSince(wakingSince)
        if waited > Self.longestWaking {
            end(because: "iOS לא נתן להדליק שוב את המצלמה. הפעל את החלון מחדש.", gone: side.phase == .waiting)
        } else if waited > Self.wakingWithMic {
            if camera.mic == .on {
                camera.keepsAudio = false
                camera.disableAudio()
            }
            camera.revive()
        }
    }

    private func watch(_ camera: Camera) {
        camera.$mouthView.sink { [weak self] image in
            guard let self else { return }
            for w in [self.inline, self.floating] { w.mouth.image = image }
            self.noteWhy()
            self.draw()
        }.store(in: &watched)
        camera.$faceOK.removeDuplicates().receive(on: DispatchQueue.main).sink { [weak self] _ in
            self?.beginIfSeen()
            self?.draw()
        }.store(in: &watched)
        let center = NotificationCenter.default
        center.publisher(for: AVCaptureSession.wasInterruptedNotification, object: camera.session)
            .receive(on: DispatchQueue.main).sink { [weak self] n in
                self?.cameraNote = "camera \((n.userInfo?[AVCaptureSessionInterruptionReasonKey] as? NSNumber)?.intValue ?? 0)"
                self?.interrupted = true
                self?.lostCamera()
            }.store(in: &watched)
        center.publisher(for: AVCaptureSession.interruptionEndedNotification, object: camera.session)
            .receive(on: DispatchQueue.main).sink { [weak self] _ in
                self?.interrupted = false
                self?.lostCamera()
            }.store(in: &watched)
        // It stops then without an interruption, and is started again (tick).
        center.publisher(for: AVCaptureSession.runtimeErrorNotification, object: camera.session)
            .receive(on: DispatchQueue.main).sink { [weak self] n in
                self?.cameraNote = "camera error \((n.userInfo?[AVCaptureSessionErrorKey] as? NSError)?.code ?? 0)"
            }.store(in: &watched)
        // A locked phone has nobody typing on it.
        center.publisher(for: UIApplication.protectedDataWillBecomeUnavailableNotification)
            .sink { [weak self] _ in self?.rest() }.store(in: &watched)
        // The app's own coach is told by the app (SilentSpeakApp).
        for (name, active, background) in [(UIApplication.didBecomeActiveNotification, true, false),
                                           (UIApplication.willResignActiveNotification, false, false),
                                           (UIApplication.didEnterBackgroundNotification, false, true)] {
            center.publisher(for: name).sink { [weak self] _ in
                guard let self else { return }
                for c in self.coaches.values where c !== self.home { c.moved(active: active, background: background) }
            }.store(in: &watched)
        }
    }

    /// Something reads a whisper's sound with the lips: the transcriber, and a
    /// model from the computer that checks it.
    static func canHear(_ coach: Coach) -> Bool { Transcriber.isBundled && coach.deep?.chosen != nil }

    // MARK: what the keyboard asks

    private func hear() {
        guard isOn, let ask = store?.read(.ask).flatMap(Link.ask) else { return }
        let now = Date()
        guard let act = side.take(ask, now: now) else { return }
        used = now
        switch act {
        case .begin:
            dropRecording()
            askedAt = now
            if asleep { wake() } else if cameraLost { side.fail(.noCamera) } else { beginIfSeen() }
        case .end:
            finish()
        case .drop:
            dropRecording()
        case .tell:
            break
        }
        turn()
        tell()
    }

    private func dropRecording() {
        beganAt = nil
        if camera?.recording == true { camera?.stopRecording { _ in } }
    }

    /// Recording starts once the mouth is seen well, as on the camera screen.
    private func beginIfSeen() {
        guard side.phase == .waiting, let camera, camera.faceOK, !camera.recording else { return }
        camera.startRecording()
        beganAt = Date()
        side.began()
        tell()
    }

    private func reachedLongest() {
        guard side.ended() else { return }
        finish()
        tell()
    }

    /// Reads the clip, with whoever reads in the test mode.
    private func finish() {
        guard let camera, let coach, let clip = side.clip else { return }
        beganAt = nil
        camera.stopRecording { [weak self] frames in
            guard let self, self.isOn, self.side.phase == .reading, self.side.clip == clip else { return }
            // The transcriber only when it is there: nobody waits minutes for it here.
            coach.enqueue(frames, text: nil, ears: self.ears?.state == .ready ? self.ears : nil) { [weak self] outcome in
                guard let self, self.isOn, self.side.clip == clip else { return }
                switch outcome {
                case let .read(reading, _):
                    self.side.read(reading?.texts ?? [], clip, now: Date())
                case let .failed(_, error):
                    self.side.fail(Self.problem(error))
                case .saved:
                    break
                }
                self.tell()
            }
        }
    }

    private static func problem(_ error: Error) -> Session.Problem {
        switch error as? Coach.Failure {
        case .noFace, .leftOut: .noMouth
        case .tooShort: .tooShort
        default: .notRead
        }
    }

    private func lostCamera() {
        guard !asleep else { return }                         // it may yet come on (sleeps)
        if cameraLost, side.phase == .waiting || side.phase == .recording {
            dropRecording()
            side.fail(.noCamera)
            tell()
        }
        noteWhy()
        draw()
    }

    /// Whether frames come: iOS can stop them without a word.
    private func listenToCamera(_ now: Date) {
        guard stage == .on, let camera else { return }
        if asleep { return sleeps(now) }
        let quiet = camera.silence > Self.longestSilence
        if quiet, !interrupted, now.timeIntervalSince(revivedAt) > 3 {
            revivedAt = now
            camera.revive()
        }
        guard quiet != silent else { return }
        silent = quiet
        lostCamera()
    }

    private func tick() {
        guard isOn else { return }
        let now = Date()
        listenToCamera(now)
        guard isOn else { return }
        turn()
        if side.phase == .waiting, !asleep {
            beginIfSeen()                                     // the camera may have been letting go of a clip
            if side.phase == .waiting, now.timeIntervalSince(askedAt) > Self.mouthPatience {
                side.fail(.noMouth)
                tell()
            }
        }
        if side.expire(now: now) { tell() }
        if stage == .on, now.timeIntervalSince(used) > Self.idleMinutes * 60 {
            rest()
        }
    }

    /// Writes where things are for the keyboard, and shows it in the window.
    private func tell() {
        phase = side.phase
        store?.write(Link.data(side.session(now: Date())), as: .session)
        draw()
    }

    /// What the face finder says, small, while no face is found: a picture of
    /// the screen then shows what iOS refused.
    private func noteWhy() {
        let why = side.phase == .loading || asleep ? "" : cameraLost ? (cameraNote.isEmpty ? "camera: no frames" : cameraNote)
            : camera?.faceFound == false ? camera?.noFaceNote ?? "" : ""
        for w in [inline, floating] where w.why.text != why {
            w.why.text = why
            w.setNeedsLayout()
        }
    }

    private func draw() {
        // (The order counts: the first that fits.)
        let (text, color): (String, UIColor) = switch side.phase {
        case .off: ("כבוי", .gray)
        case .loading: ("טוען \(tongueName)…", .gray)
        case _ where asleep: wakingSince == nil ? ("המצלמה נחה", .gray) : ("מדליק מצלמה…", .gray)
        case _ where cameraLost: ("המצלמה נעצרה", .orange)
        case .recording: ("מדברים עכשיו", .systemRed)
        case .reading: ("קורא…", .systemBlue)
        case _ where camera?.faceFound == false && camera?.black == true: ("המצלמה מחזירה תמונה שחורה", .orange)
        case .waiting, .ready: camera?.faceOK == true ? ("מוכן · \(tongueName)", .systemGreen) : ("לא רואה את הפה", .orange)
        }
        for w in [inline, floating] { w.show(text, color) }
    }

    /// The language that is read now, for the window.
    private var tongueName: String { side.tongue == .english ? "אנגלית" : "עברית" }
}

extension KeyboardMode: AVPictureInPictureControllerDelegate {
    nonisolated func pictureInPictureControllerDidStartPictureInPicture(_ c: AVPictureInPictureController) {
        MainActor.assumeIsolated { WindowRequest.shared.done() }
    }

    nonisolated func pictureInPictureController(_ c: AVPictureInPictureController,
                                                restoreUserInterfaceForPictureInPictureStopWithCompletionHandler done: @escaping (Bool) -> Void) {
        MainActor.assumeIsolated { goingBack = true }
        done(true)
    }

    nonisolated func pictureInPictureControllerDidStopPictureInPicture(_ c: AVPictureInPictureController) {
        MainActor.assumeIsolated {
            // Back in the app, it goes on, and floats again when the app is
            // left; closed over another app, it is over, and so is the camera.
            if !goingBack, UIApplication.shared.applicationState == .background { stop() }
            goingBack = false
        }
    }

    nonisolated func pictureInPictureController(_ c: AVPictureInPictureController, failedToStartPictureInPictureWithError error: Error) {
        MainActor.assumeIsolated { end(because: "iOS לא נתן לפתוח חלון צף.") }
    }
}

/// What the window shows, as a low strip over other apps and larger on the
/// app's own screen: the mouth as the model sees it (the whole picture
/// while no face is found), and where things are.
final class LipWindow: UIView {
    let mouth = UIImageView()
    let why = UILabel()
    private let label = UILabel()

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .black
        layer.borderWidth = 4
        mouth.contentMode = .scaleAspectFit
        label.textAlignment = .center
        label.textColor = .white
        label.font = .boldSystemFont(ofSize: 17)
        label.adjustsFontSizeToFitWidth = true
        label.minimumScaleFactor = 0.5
        why.textAlignment = .center
        why.textColor = .white
        why.font = .systemFont(ofSize: 9)
        why.numberOfLines = 2
        why.adjustsFontSizeToFitWidth = true
        why.minimumScaleFactor = 0.5
        addSubview(mouth)
        addSubview(why)
        addSubview(label)
    }

    required init?(coder: NSCoder) { nil }

    override func layoutSubviews() {
        super.layoutSubviews()
        let h = bounds.height
        layer.borderWidth = h < 100 ? 2 : 4
        if bounds.width > 2 * h {
            // The picture at one end, and what it says beside it.
            mouth.frame = CGRect(x: 2, y: 2, width: h - 4, height: h - 4)
            let x = h + 4, width = max(0, bounds.width - h - 12), noted = why.text?.isEmpty == false
            label.frame = CGRect(x: x, y: 4, width: width, height: noted ? h * 0.55 : h - 8)
            why.frame = CGRect(x: x, y: 4 + h * 0.55, width: width, height: noted ? h * 0.45 - 8 : 0)
            return
        }
        let strip = min(34, bounds.height * 0.2)
        mouth.frame = CGRect(x: 4, y: 4, width: max(0, bounds.width - 8), height: max(0, bounds.height - strip - 8))
        why.frame = CGRect(x: 14, y: bounds.height - strip - 30, width: max(0, bounds.width - 28), height: 24)
        label.frame = CGRect(x: 6, y: bounds.height - strip - 4, width: max(0, bounds.width - 12), height: strip)
    }

    func show(_ text: String, _ color: UIColor) {
        guard label.text != text else { return }
        label.text = text
        label.backgroundColor = color.withAlphaComponent(0.35)
        layer.borderColor = color.cgColor
    }
}

/// Puts the window's picture on the app's screen.
struct LipWindowView: UIViewRepresentable {
    let window: LipWindow
    func makeUIView(context: Context) -> LipWindow { window }
    func updateUIView(_ uiView: LipWindow, context: Context) {}
}

/// The keyboard's tab: turns the mode on, and says how to add the keyboard.
struct KeyboardModeView: View {
    @EnvironmentObject var coach: Coach
    @EnvironmentObject var camera: Camera
    @EnvironmentObject var transcriber: Transcriber
    @StateObject private var mode = KeyboardMode()
    @ObservedObject private var asked = WindowRequest.shared
    /// Off by itself for whoever never wants the microphone.
    @AppStorage("keyboard.whisper") private var whisper = true

    var body: some View {
        ScrollView {
            VStack(spacing: 16) {
                LipWindowView(window: mode.inline)
                    .frame(width: 200, height: 250)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                    .opacity(mode.isOn ? 1 : 0.35)
                status
                Button { mode.isOn ? mode.stop() : start() } label: {
                    Text(mode.isOn ? "כבה" : "הפעל מצב מקלדת").font(.title3.bold()).frame(maxWidth: .infinity, minHeight: 52)
                }
                .buttonStyle(.borderedProminent)
                .tint(mode.isOn ? Color.red : Color.accentColor)
                .disabled(!mode.isOn && !canStart)
                if canHear { hearing }
                help
            }
            .padding()
        }
        .navigationTitle("מקלדת")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear { camera.start() }
        .onDisappear { mode.stop() }
        // The shortcut: as soon as the button could be pressed.
        .onChange(of: asked.waiting && (mode.isOn || canStart), initial: true) { _, now in
            guard now else { return }
            mode.isOn ? mode.show() : start()
        }
    }

    private func start() { mode.start(coach, camera, transcriber, whisper: whisper, tongue: asked.tongue) }

    /// The whisper's sound is read in one of the languages.
    private var canHear: Bool { Transcriber.isBundled && (coach.deep?.chosen != nil || DeepModels.wasChosen) }

    /// Whether the sound of a whisper is read too, and whether it can be yet.
    private var hearing: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle("לחישה: לקרוא גם מהקול", isOn: $whisper).disabled(mode.isOn)
            if whisper, mode.stage == .on {
                Text(camera.mic == .denied ? "אין גישה למיקרופון, אז קוראים מהשפתיים בלבד. אפשר לתת אותה בהגדרות ← Silent Speak."
                     : transcriber.state == .ready ? "מודל הלחישה מוכן."
                     : transcriber.state == .loading ? "מודל הלחישה נטען. אחרי עדכון זה יכול לקחת כמה דקות, ובינתיים קוראים מהשפתיים בלבד."
                     : "מודל הלחישה לא נטען, אז קוראים מהשפתיים בלבד.")
            } else {
                Text("תלחש, או תזיז רק את השפתיים. המיקרופון דולק יחד עם המצלמה, אבל נשמע רק מה שבין הקשה להקשה, והקול לא נשמר ולא יוצא מהטלפון.")
            }
        }
        .font(.footnote).foregroundStyle(.secondary)
    }

    private var canStart: Bool { camera.state == .running && coach.canType && coach.pending == 0 }

    @ViewBuilder private var status: some View {
        switch mode.stage {
        case .off:
            if camera.state == .denied {
                Text("אין גישה למצלמה. אפשר לתת אותה בהגדרות ← Silent Speak.").foregroundStyle(.orange)
            } else if !coach.canType {
                Text("עוד אין מודל שקורא בשפה הזאת.").foregroundStyle(.orange)
            } else {
                Text("חלון קטן יישאר מעל כל אפליקציה, והמקלדת תקליד מה שתגיד בלי קול או בלחישה.")
                    .foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
        case .starting:
            HStack(spacing: 8) { ProgressView(); Text("פותח את החלון…").foregroundStyle(.secondary) }
        case .on where mode.phase == .loading:
            Text("החלון פתוח, ואפשר כבר לחזור למה שכתבת. המודל נטען בינתיים, והחלון יגיד כשהוא מוכן.")
                .multilineTextAlignment(.center)
        case .on:
            Text("פועל. עבור לאפליקציה שבה אתה כותב, ובחר במקלדת Silent Speak. כפתור הפה הוא בפס שמעל המקשים: הקשה להתחיל, והקשה לסיים.")
                .multilineTextAlignment(.center)
        case let .failed(why):
            Text(why).foregroundStyle(.orange).multilineTextAlignment(.center)
        }
    }

    private var help: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("פעם אחת, כדי להוסיף את המקלדת:").font(.headline)
            Text("1. הגדרות ← כללי ← מקלדת ← מקלדות ← הוספת מקלדת חדשה ← Silent Speak.")
            Text("2. באותו מסך: Silent Speak ← אפשר גישה מלאה. בלי זה iOS לא נותן למקלדת לדבר עם האפליקציה.")
            Text("המקשים מצלצלים כשהצליל דולק בהגדרות ← צלילים ורטט ← משוב מקלדת, והטלפון לא על שקט. התיקון האוטומטי וההצעות עובדים בתוך הטלפון.")
            Text("לפתוח את החלון בלי לחפש את האפליקציה:").font(.headline)
            Text("כשהחלון סגור, כפתור הפה במקלדת כתום. הקשה עליו פותחת את האפליקציה לרגע, והחלון עולה לבד.")
            Text("או בקיצור דרך: הגדרות ← כפתור הפעולה ← קיצור דרך ← Silent Speak ← חלון המקלדת. אפשר גם להוסיף אותו למרכז הבקרה או למסך הבית מתוך האפליקציה קיצורי דרך.")
            Text("האפליקציה תיפתח לרגע, כי iOS מדליק מצלמה רק לאפליקציה פתוחה. כשהחלון עולה אפשר מיד לחזור, גם אם המודל עוד נטען: החלק ימינה על הפס שבתחתית המסך.")
            Text("מספיק לפתוח פעם אחת: החלון נשאר עד שסוגרים אותו. הקורא מתחלף לפי השפה של המקשים, עברית או אנגלית, ומי שקורא בכל שפה הוא מי שבחרת במבחן.")
            Text("המקלדת לא שולחת כלום לאינטרנט ולא שומרת מה שאתה כותב. המצלמה נכבית אחרי \(Int(KeyboardMode.idleMinutes)) דקות בלי שימוש וכשנועלים את הטלפון, והקשה על הפה מדליקה אותה שוב. אם iOS לא מרשה את זה, האפליקציה תיפתח שוב לרגע. כשסוגרים את החלון הכל נכבה.")
                .foregroundStyle(.secondary)
        }
        .font(.footnote)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
