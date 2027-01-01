# Silent Speak for iPhone

The iPhone app runs everything on the phone: the camera, the visual encoder
and the personal model, which is also trained on the phone (all in MLX, by
`LipKit`). Nothing is sent anywhere.

Status: **build 3.** Record Hebrew sentences with the front camera (tap to
start and tap again to stop, or keep going: a tap at the end of each sentence
saves it and starts the next one at once; the clips are processed in the
background), train the personal model
on the phone, and test it: in the Test tab the person says whatever they
choose, sees what the model read, and marks it right or wrong
(`judgments.json`). The clip itself is not kept, unless the person then says
what it was, for the model to learn from.

Who reads there is the person's choice (`Coach.Reader`): the newest model
trained on the phone, any older version of it that is still kept, a model from
a computer, or English's ready reader. The menu shows how often each was right
by the person's marks. Another one chosen right after a clip reads that same
clip again, from its lips, so that two models can be compared on it. The choice
is kept; a training that ends goes from an older version to the new one.

Teaching from the Test tab (`App/SilentSpeak/TeachView.swift`): after "wrong",
the person picks what they said from the known sentences that fit best, or
types it. The clip becomes a recording like any other, for the next training
on the phone or on a computer, and the sentence joins the person's own
sentences (`phrases.json`, encrypted in the vault), which every model picks
from, from then on. They can also be typed in, many at once ("המשפטים שלי" on
the Test tab and in the Train tab), without recording them. A pasted article
is cut into its sentences there, and the Recording tab asks for them in their
order: a text of one's own to record without a voice. A known sentence is
picked out far more surely than any other sentence is read.

A recording is saved at once, by its mouth crops, and the lip encoder reads
them afterwards, for a training on the phone (`encodeWaiting` in `Coach.swift`):
now if it is in memory, else when it next is, or before a training. So no
recording hangs on a model that is still loading, does not load, or is out of
memory because a model from a computer or the transcriber has its place. A clip
of the Test tab goes before those that wait, and the screen says what is being
done with it, and for how long.

Sounds, not letters: the personal model learns how the words sound
(`LipKit/.../Pronouncer.swift`: a e i o u and 24 consonants), since lips show
sounds and Hebrew is written without most of its vowels. Each word's sounds
come from `sentences/he_sounds.txt` (`tools/make_sounds.py`: every word of the
dictionary and the sentence bank, given its vowels by Phonikud, MIT, on Dicta's
dictabert-large-char-menaked, CC BY 4.0, then turned into sounds by rules); a
word not in it is read as a prefix and a word of it, or else guessed from its
letters. The Record screen shows the sounds the model saw in Latin letters
("shalom"). A model trained before this read letters; the next training makes
a model of sounds, from scratch.

English: a second language, with its own recordings (a separate vault
folder), sentences (`sentences/en.txt`), free-reading words
(`sentences/en_words.txt`, `tools/make_lexicon.py en`), dictionary of sounds
(`sentences/en_sounds.txt`, `tools/make_en_sounds.py`: the CMU Pronouncing
Dictionary's phonemes, BSD, pinned; a word not in it is guessed from its
spelling) and model. The language is chosen on the camera screen or in the
Train tab (`Coaches` in `Coach.swift` makes the coach of that language); the
transcriber is told the language (it is a Hebrew model: English comes out less
well, enough to find the place in a script, and the person corrects the texts).
English also has a ready reader: the visual model was trained on English, and
its own decoder and CTC head (`tools/lip_files.py`; `StockModel` in LipKit
computes with them and `StockReader` decodes) read English in test mode before
the person has a model of their own, and after that whenever it is the one
chosen. It loads when test mode opens, its readings are marked right or wrong like any other's, and it
leaves the memory with the lip encoder. Hebrew never loads it. On public-domain
talks by two people (NASA, 23 clips, 388 words) it gets 20% of the words wrong,
from the lips alone, and writes what PyTorch does in every clip; they speak
aloud, and a mouth without a voice moves otherwise, so expect more.

The lip encoder (`MouthEncoder`) and English's reader are computed by LipKit,
in 16 bits on the GPU, as the models from a computer are, with the same code
(`VisualEncoder`). They were Core ML models before, and on a phone English's
reader did not finish loading, first on every chip and then on the CPU alone
(builds 129 to 141); MLX has nothing for iOS to prepare. Each file has something
to try it on: where the GPU does not give what PyTorch did, the CPU is used, and
where that does not either, the file is refused. `EnglishTests` compares both
with PyTorch, tiny ones everywhere and the app's own on a Mac.

Mouth crops for a computer: each new recording also keeps its mouth crops
(`App/SilentSpeak/Mouths.swift`: 96x96 grey per frame, zlib, encrypted in the
vault like the rest; with a switch in the Train tab they are kept only until
the lip encoder has read them), so that more of
the reading model than the phone can train (its top layers) can later be
trained on a computer. "Export to a computer" there writes a zip, not
encrypted, of `clips.json` and a picture per recording: its crops side by side
in one grey JPEG (`LipKit/.../MouthSheet.swift`), a fifth of their size in the
vault, about 2.5 MB for a minute of speech. Each is opened again and compared
with the crops before it is trusted. What would make a file of more than 90 MB
goes into another. The files are offered through the share sheet (AirDrop,
Files) and deleted from the phone once that closes; `tools/read_export.py`
reads them (and those of older versions), and `python -m silentspeak.deep train
EXPORT.zip [MORE.zip ..]` makes a deep Hebrew model from them (see the main
README).

Whispers: the aim is two models that read together in the Test tab, one from
the lips and one from a whisper's sound, each trained on its own (the lips
model never sees the sound, the whisper model never sees the video), and a
third, also trained on its own, that lifts the person's whisper out of the
room's noise and other voices. The first step collects what they need: the
Recording tab's whisper option turns the microphone on, and each recording
comes with the sound under its frames (`Camera.takeClip`: 16 kHz, from the
first frame's tick). `Hush` in LipKit decides whether to keep it: the whisper
band (above 1.5 kHz) must rise 8 dB above the room, at most a quarter of the
frames with sound may be voiced (a pitch between 70 and 400 Hz: speech aloud,
the person's or anyone's nearby; a hum is not, it never stops), and at least
60% of them must come while the lips move (a sound while the mouth is still is
someone else's). Otherwise only the video is saved, as before, and the screen
says why, with the numbers, so that the limits can be set from what people
report without the sound leaving their phone. A whispered recording always
keeps its mouth crops; its sound is kept in the vault like the rest
(`App/SilentSpeak/Sounds.swift`: 16-bit samples, with what was measured and the
microphone iOS used), deleted with the recording or on its own in the Train
tab, and exported as a WAV beside the crops (`sound`, `soundOffset`, `hush` and
`mic` in `clips.json`; `tools/read_export.py` reads them). The room's own
sound, to mix into clean whispers while training, is in each recording's first
moments, before the whisper begins.

Reading a whisper: until there is a whisper model of the person's own, the
Hebrew transcriber hears it, as it is (on 31 of one person's whispers it got
22% of the words wrong, and the lips alone 59%). With a model from a computer,
the Test tab has an option for it. When Hush finds a sound in step with the
lips, the transcriber writes what it heard, and `Ear` in LipKit asks the lips
about it: whether they can have said it (log P of its sounds, a sound, at most
3 below what the network writes by itself), and whether it was rather a known
sentence near it (within 35% of its sounds if the lips alone are sure of it,
else within 25% if it fits them clearly better). What the lips cannot have said
does not count, and the lips read alone, as they do without a sound; the
screen says why. The limits were set on 47 recordings that the lips' model
never saw, with a made-up voice turned into whispers saying the same sentences.
There, in three noise levels, at most 2% of the words of known sentences were
wrong (the lips alone 11%, the sound alone 22 to 37%), and 22 to 37% of any
other sentence's (the lips alone 79%); of other sentences' sounds, 1 in 1000 was
let in. It has not been measured on whispers recorded on the phone. The two
models are in memory together when iOS lets the app have them, else one after
the other (`Coach.roomToHear`). The sound is kept only if the person saves the
clip to learn from. Verdicts on such readings are counted apart from the lips'.
Next: a whisper model of the person's own, trained on a computer from the
exports.

Models from a computer: the Test tab can read with such a deep model, which
reads far better than the ones trained on the phone.
`python -m silentspeak.deep phone OUT.lips --name NAME` writes the trained
model as one file of about 45 MB. Open that file with the app (from Files,
AirDrop or a message), or add it in the Train tab ("מודלים מהמחשב"); the Test
tab then lets the person choose who reads. The file is **not encrypted**, and it
holds the sentences the model learned from: send it only to your own phone, and
delete it once the app has it. The app keeps the model encrypted in the vault,
and deletes the copy that iOS made for it. It does not trust the file: it checks
every size in it, and keeps the model only if this phone, given a drawing of a
moving mouth that is in the file, reads in it what the computer did
(`LipKit/.../DeepReader.swift`; if the GPU does not, the processor is tried).
The Train tab can also measure a model on the test recordings kept on the
phone, which no training uses.

What every such model needs and is not personal comes with the app, in the
folder `Deep` (300 MB, made by CI with `silentspeak/phone.py`): ViSpeR's visual
encoder in 8 bits, and the Hebrew word model. A person's file holds what
training changed in that encoder. The network runs on the GPU in 16 bits and
takes 350 MB of memory, 0.7 GB while it reads; it is loaded only while the Test
tab uses it, never beside Whisper. On the 13 test recordings of the main README
the app's code, run on a computer's processor in 16 bits, picked the right known
sentence every time, and read 74% of the words wrong (Python: 75%).

Free reading: besides picking the closest sentence from a list, the reader
writes any sentence made of real Hebrew words (`LipKit/.../FreeReading.swift`).
A CTC prefix beam search over the model's sounds keeps only those that are
words in the dictionary (`sentences/he_words.txt`: about 49,000 words of
Hebrew subtitles with their frequencies, from hermitdave/FrequencyWords,
OpenSubtitles 2018, CC BY-SA 4.0, pinned by `tools/make_lexicon.py`), and
weighs each word by how likely it is after the one before: the bank's and the
person's own sentences (those recorded aloud included) first, then how often
it is said (and so tells apart words that sound alike). How much the words
count against the sounds is chosen after each
training on the held-back recordings, with a word model that has not seen
their sentences. The chart and the Training tab show its word error rate on
the test recordings ("שגיאות בתמלול חופשי").

The Aloud mode ("בקול") records free talk, said aloud, for as long as the
person likes (up to ten minutes): the microphone is on in this mode only, the
talk is cut at its pauses into pieces of up to 20 s (`LipKit/SpeechCuts.swift`,
from the loudness of the sound; the reading model takes at most 500 frames),
each piece is transcribed while the talk goes on, with ivrit.ai's Hebrew
Whisper (large-v3-turbo, Apache-2.0) through WhisperKit, on the Neural Engine (on the CPU Core ML unpacks its weights to over 3 GB; on the GPU it ended the app inside Metal's graph framework; iOS prepares it for the Neural Engine once per build, at launch, on a phone where this mode was ever used), one large model at a time, and at
the end the person corrects the texts on a sheet (or deletes a piece) and the
pieces are saved for training with them. The phone cannot hold Whisper and the
lip encoder at once (iOS closed the app at 3.4 GB): during a talk each piece is
only cut to its mouth crops and packed, and once every piece is transcribed
Whisper is let go, and the encoder reads the pieces that are saved; the next
talk loads Whisper again.
Only the piece still being said is held as camera frames.

The Script mode ("תסריט") is the same, with a long text the person pastes and
reads aloud from a prompter: each piece's transcription is used only to find
where in the text it was read (`LipKit/ScriptAlign.swift`, a word alignment
that tolerates spelling differences and a missed or extra word, near where the
reader is), and the piece is saved with the text's own words. A piece not
found in the text keeps its transcription, marked to check. The text stays on
the phone. The sound is never written anywhere and never leaves the phone; the
model is in the app (nothing is downloaded). Numbers are written in words,
and only Hebrew letters are accepted, so that every word has its sounds.

Training continues from the current model by default (a gentler, shorter
schedule), and the new model replaces the old one only if it does better on
the held-back recordings; "start from scratch" trains a new one. On iOS 26 a
training keeps going after the person leaves the app (a continued processing
task, `App/SilentSpeak/BackgroundTraining.swift`, with its progress on the
Lock Screen); an iPhone may not use the GPU in the background, so the rest of
it runs on the CPU, more slowly. The build 1 feasibility test on bundled GRID
recordings has been removed.

The Training tab charts, for each version, how often the person marked it
right. It also charts each version's score on the test sentences. Each
version's model is kept (the last 20, about 9 MB each) and all of them are
scored again on the same, current test recordings whenever those change, so
the versions are compared fairly.

The keyboard (a first try, iOS 18 or later): iOS gives neither a keyboard nor
the Dynamic Island the camera, but an app keeps it while a small floating window
of a video call is open. So the Keyboard tab opens such a window
(`App/SilentSpeak/KeyboardMode.swift`), which shows the mouth and what is being
done, and stays over the app that is written in. The button of the Silent Speak
keyboard (`App/Keyboard/`) starts and stops a clip; the app reads it by the lips,
with whoever reads in test mode, on the processor (an app in the background may
not use the GPU), and the keyboard types it and offers the next likeliest. The
two leave each other one small item in a Keychain group that only they are signed
for (`App/Shared/LinkStore.swift`); what each does with it is in
`LipKit/Sources/LipLink`, tested without a phone. A text is deleted once typed,
or after a minute. Who reads goes by the
keyboard's letters: each ask says their language, and the app loads that language's
reader in place of the other. The window is up before the reader is loaded, so the
person can go straight back, and it stays until they close it: when the phone is
locked, and after 15 minutes without use, only the camera and the microphone go off,
and the mouth button turns them on again. If iOS refuses that behind another app,
the keyboard opens the app for it. iOS gives no way to open such a window, or to
turn a camera on without one, from another app, nor (since 26.4) to send the person
back by itself. iOS also refuses an app in
the background some of the ways to find a face: `FaceFinder.swift` tries several,
and while there is no face the window shows the camera's picture with the way in
use and what the others said. A camera that iOS stopped, or that
sends only black, is said there too, and one that stopped is started again. A shortcut
(`WindowShortcut.swift`) opens the app and that window. So does the keyboard's mouth
button while there is no window: it opens the app by a link that counts only with what
the keyboard has just left in their Keychain group, so other apps cannot use it. With the whisper option
the microphone is on too, and a clip is read from its sound and the lips together,
as in the test mode; until the transcriber is ready, by the lips alone. The
keyboard needs "full access", without which iOS keeps it from its app, and has no
code for the network.

The keys are laid out as the iPhone's own (`Board.swift`, measured on iOS 27), and
click when iOS's keyboard clicks are on. iOS gives a keyboard neither Apple's
corrections nor its next words, so both are the app's: `Speller.swift` knows the
word lists in `sentences/` and corrects a word that is one likely slip away from
a far commoner one, and `Typist.swift` does it as a word ends, with the word as
typed offered back. Names come from iOS's own list for keyboards. All of it is
in memory while the keyboard is up, and nothing typed is kept.

How a recording flows: the camera (30 frames a second, upright, not
mirrored) gives grey frames and Vision's face regions, reduced to four points
(`FaceRegions`); the clip is brought to 25 frames a second (`Resample`),
cropped around the mouth (`MouthCrop`, the same as the Python code to within
one grey level) and encoded (`MouthEncoder`). Only the encoder's features are kept,
never the video, in files encrypted with a key in the Keychain that never
leaves the phone (`App/SilentSpeak/Vault.swift`).

## Layout

| Path | What |
| --- | --- |
| `LipKit/` | Swift package: the personal model, CTC, training, reading, ranking. Tested against the PyTorch code. |
| `LipKit/tools/make_fixtures.py`, `make_english_fixture.py` | Write the PyTorch reference outputs the tests compare with. |
| `LipKit/Sources/lipbench` | Learning curve on saved features, to compare with `grid_curve` numbers in Python. |
| `App/` | The SwiftUI app. `project.yml` generates the Xcode project (XcodeGen). |
| `scripts/testflight.sh` | Signs the app and its keyboard, checks that both may use their Keychain group, and uploads them to TestFlight (run by CI). |
| `tools/quantize_whisper.py`, `tools/requirements-whisper.txt` | The Hebrew transcriber: converted by CI on macOS (whisperkittools, pinned), its weights stored in 8 bits, about 0.8 GB in the app. |
| `tools/make_lexicon.py` | Writes `sentences/he_words.txt`, the dictionary of free reading (pinned source, checked by SHA-256). |
| `../silentspeak/phone.py`, `tools/requirements-deep.txt` | What models from a computer need, made by CI for the app: ViSpeR's encoder ([CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/), so an app with it is for non-commercial use) and a word model of OpenSubtitles 2018, both checked by SHA-256. |
| `tools/lip_files.py`, `tools/requirements-lips.txt` | The visual encoder, and the same model's English decoder and CTC head for English's ready reader, as files for the app (run by CI; about 1 GB of weights, checked by SHA-256, non-commercial licence; 360 and 140 MB in the app). |
| `LipKit/Sources/LipKit/Hush.swift`, `App/SilentSpeak/Sounds.swift` | A whispered recording's sound: whether it is the person's whisper (Hush), and how it is kept and exported. |

## Building without a Mac

`.github/workflows/ios.yml` does everything on GitHub's machines:

- every pull request: LipKit tests on Linux, the files of the encoder and of
  English's reader, and those for models from a computer, made on Linux (kept
  in the cache until what makes them changes), then the app is built for iPhone (unsigned)
  on macOS with all of it inside, and its models are tried on that Mac (the
  encoder and English's reader have to read a sentence there: `EnglishTests`);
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

On a Mac with Xcode 27 or later (the iOS 27 SDK, which App Store Connect requires from April 2027): `brew install xcodegen`, `cd ios/App`,
`TEAM_ID=... BUNDLE_ID=... xcodegen`, open `SilentSpeak.xcodeproj`.
For recording, first put the encoder in the app, with English's reader:
`pip install -r ios/tools/requirements-lips.txt`, then
`python ios/tools/lip_files.py ios/App/Lips`. For models
from a computer: `pip install -r ios/tools/requirements-deep.txt`, then
`python -m silentspeak.phone ios/App/Deep` (7 GB of memory, a few minutes).
Xcode does not build the app without the folders `App/Whisper`, `App/Lips` and
`App/Deep`: make the ones you do not need empty.

LipKit's tests also run on Linux (CPU), with a small patch to MLX: see the
`lipkit` job in the workflow.
