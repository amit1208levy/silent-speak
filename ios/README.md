# Silent Speak for iPhone

The iPhone app runs everything on the phone: the camera, the visual encoder
(Core ML) and the personal model, which is also trained on the phone (MLX).
Nothing is sent anywhere.

Status: **build 1 is a feasibility test.** It trains a personal model on
bundled recordings of a real speaker (GRID corpus, speaker 1) and shows how
long training takes on the phone and how accurate the result is. Camera,
recording and reading come next.

## Layout

| Path | What |
| --- | --- |
| `LipKit/` | Swift package: the personal model, CTC, training, reading, ranking. Tested against the PyTorch code. |
| `LipKit/tools/make_fixtures.py` | Writes the PyTorch reference outputs the tests compare with. |
| `LipKit/Sources/lipbench` | Learning curve on saved features, to compare with `grid_curve` numbers in Python. |
| `App/` | The SwiftUI app. `project.yml` generates the Xcode project (XcodeGen). |
| `scripts/testflight.sh` | Signs the app and uploads it to TestFlight (run by CI). |

## Building without a Mac

`.github/workflows/ios.yml` does everything on GitHub's machines:

- every pull request: LipKit tests on Linux, then the app is built for iPhone
  (unsigned) on macOS;
- every push to `main`, or *Run workflow* in the Actions tab: the app is
  signed and uploaded to TestFlight.

One-time setup (in the browser):

1. **Bundle ID.** developer.apple.com, Certificates, Identifiers & Profiles,
   Identifiers, +, App IDs, App. Pick an ID such as `com.yourname.silentspeak`.
2. **App record.** appstoreconnect.apple.com, Apps, +, New App: platform iOS,
   any name, the bundle ID from step 1, any SKU.
3. **API key.** App Store Connect, Users and Access, Integrations, App Store
   Connect API, Team Keys, +. Access: **Admin** (needed so the build can create
   its own signing certificate and profile). Download the `.p8` file (it can be
   downloaded only once) and note the Key ID and the Issuer ID.
4. **GitHub settings** of this repository, Secrets and variables, Actions:
   - Secrets: `ASC_KEY_ID`, `ASC_ISSUER_ID`, `ASC_KEY_P8` (the whole text of
     the `.p8` file).
   - Variables: `TEAM_ID` (developer.apple.com, Membership details) and
     `BUNDLE_ID` (step 1).
5. **TestFlight.** After the first upload, App Store Connect, the app,
   TestFlight, Internal Testing: add yourself. Install the TestFlight app on the
   iPhone and accept the invitation.

The key never appears in logs or in the repository: the upload script writes
it to a private temporary file and deletes it when done. Revoke it in App Store
Connect at any time; a new one only needs the three secrets updated.

GitHub bills macOS minutes at ten times Linux minutes on private repositories,
so the tests run on Linux and the macOS job only builds the app.

## Local development

On a Mac with Xcode 26 or later: `brew install xcodegen`, `cd ios/App`,
`TEAM_ID=... BUNDLE_ID=... xcodegen`, open `SilentSpeak.xcodeproj`.

LipKit's tests also run on Linux (CPU), with a small patch to MLX: see the
`lipkit` job in the workflow.
