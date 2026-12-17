# Silent Speak: lip reading from the camera (proof of concept)

Mouth words without sound and get text. Runs on your own computer: the page
reads the camera, a local Python server reads the lips. No frame leaves the
machine.

Three parts:

- **Read** (`index.html`): English sentences, and your own phrases in any language.
- **Train** (`train.html`): **a personal model of your own lips, in Hebrew or
  English.** Mouth the sentences it shows whenever you have a few minutes;
  it retrains itself every 20 recordings and measures its accuracy on sentences
  it was never trained on. See [Training your own model](#training-your-own-model).

The reading page has two modes:

| Mode | Language | What it does | How well (tested, see below) |
|---|---|---|---|
| **English (any sentence)** | English | Open vocabulary: any sentence | Model: 19.1% word error on its benchmark. On the GRID test clips it gets the shape of the sentence and often most words ("bin white by a four now" → "BEEN WIPED BY A FOUR NOW") |
| **My phrases** | **Any, including Hebrew** | Recognizes phrases you taught it by recording each 3–5 times | 16 short look-alike phrases: about 70% correct first guess, 93% in the top 3 (chance: 6%) |

## Run it (Mac or Linux)

Needs Python 3.10 or newer and about 2 GB of disk.

```bash
./run.sh            # first run: creates .venv, installs packages, downloads the model (~1 GB)
```

Then open **http://127.0.0.1:8790** in Chrome, Edge or Safari and allow the camera.

- **Hold Space** (or hold the button), mouth a sentence, release. Or tick
  **Auto** and it starts and stops by itself when your lips move and pause.
- **My phrases**: type a phrase (e.g. `אני צריך מים`), click **Record a
  sample**, mouth it, click **Stop**. Do this 3–5 times per phrase. Then hold
  Space in that tab to recognize what you mouthed.

Tips: light on your face, face the camera, mouth clearly at normal speed. The
small grey square under the video is what the model sees.

Options: `./run.sh --beam 10` is faster, `--beam 40` a little more accurate;
`--port 8791` uses another port. Read a video file instead of the camera:
`.venv/bin/python -m silentspeak.cli clip.mp4`.

## Training your own model

Open **http://127.0.0.1:8790/train.html**, create a profile (your name, Hebrew
or English), then:

1. **Record.** Hold Space, mouth the sentence shown, release. The next one
   appears. Or tick **Auto** and just keep going: it saves when your lips stop
   and shows the next sentence. *Undo last* removes a bad take; *Type my own
   sentence* records anything you like (sentences you will really use are the
   best training).
2. **It trains itself.** The first model after 20 recordings, then a new one
   every 20 more, in the background (a few minutes at most on a laptop; you
   can keep recording meanwhile).
3. **Test.** The Test tab shows sentences that are *never* used for training,
   so the score shows how well it reads something new. Every test is saved and
   each new model is scored on all of them again.
4. **Progress** shows the accuracy of each model against the number of
   recordings, the list of recordings (delete any), and a button that deletes
   the profile with all its data.

Each reading gives two answers: the **free reading** (letter by letter, works
for any sentence) and the **closest known sentence** (the best match among the
sentence bank and your own training sentences: far more accurate when what you
say is on that list).

### How much to record (measured)

The personal model was tested on GRID speaker 1 (one person, about 1000
recorded sentences): trained on N of them, tested on 195 others that were never
trained on, with the same code and the same 5-minute training budget the app uses
on a 4-core CPU:

| Recordings | ≈ minutes of video | Letters wrong | Words wrong |
|---|---|---|---|
| 20 | 1 | 26% | 52% |
| 50 | 2.5 | 13% | 28% |
| 100 | 5 | 11% | 25% |
| 200 | 10 | 9% | 21% * |
| 400 | 20 | 6% | 15% |
| 800 | 40 | 4% | 10% |

\* measured with the training schedule before its last tuning, which
improved 50 and 100 recordings by about 2 points; 200 is likely a bit better now.

GRID has a vocabulary of 51 words, so these are better than you will get with
everyday Hebrew, which has far more words, and in which several letters look
the same on the lips (ח/ע/ה/א; ב/מ/פ). The trend is what to expect: **a few
hundred recordings (20–30 minutes in total) make a real difference**, and the
"closest known sentence" answer is useful much earlier.

### How the personal model works

The big visual encoder (Auto-AVSR, trained on English video) stays fixed and
turns each frame of your mouth into 768 numbers. A small network on top
(two-layer bidirectional GRU, about 2M parameters) learns to output letters of
your language with CTC. It retrains from scratch each time (seconds per
epoch), with augmentation (speed ±15%, hidden time stretches, noise), and keeps
the epoch that does best on a fixed tenth of your recordings held aside.

### Towards more people

Each person has a separate profile, and recordings keep the mouth crops (not
just features), so later steps can reuse them:
- **A shared model**: train one network on several profiles' recordings, then
  adapt it to each person with a few recordings. A new person starts from a
  good model instead of from zero.
- **Fine-tuning the encoder itself** on everyone's Hebrew recordings (needs a
  GPU), which is the way to a model that reads Hebrew for anyone.

## How it works

```
camera ─► browser: MediaPipe Face Landmarker (in a Web Worker)
           every frame: 256px face crop (JPEG) + 4 points (eyes, nose, mouth)
           resampled to 25 fps
       ─► local server (FastAPI, 127.0.0.1 only)
           align face to a mean face, cut a 96×96 grey mouth crop per frame
       ─► Auto-AVSR visual model (ResNet front-end + Conformer encoder, 250M params)
           ├─ English: Transformer decoder + CTC beam search ─► text (3 alternatives)
           └─ Phrases: encoder features ─► DTW against your recordings ─► best phrase
```

- `silentspeak/engine.py`: mouth crops, the model, transcription, features
- `silentspeak/phrasebook.py`: the personal phrase book (stored in `data/phrases`, owner-only permissions)
- `silentspeak/personal.py`: the personal model: network, training, reading, scoring
- `silentspeak/coach.py`: next sentence to record, background training, test scoring
- `silentspeak/store.py`: profiles and encrypted recordings
- `sentences/he.txt`, `sentences/en.txt`: the sentence banks (edit freely; about 15% are picked by a fixed hash for testing only)
- `tests/`: `.venv/bin/python -m pip install pytest && .venv/bin/python -m pytest tests` (30 s, no camera or model needed)
- `silentspeak/server.py`: the local API and web server
- `web/`: the page (`app.js`), the tracking worker (`tracker.js`), MediaPipe bundled in `web/vendor`
- `third_party/auto_avsr`: the model code from the authors, patched for Python 3.12+

## Hebrew: what works and what is next

I found no public Hebrew lip-reading dataset or model (searched December 2026;
lip-reading datasets exist for English, Mandarin, Spanish, French, Italian,
Portuguese, Arabic, Persian, Russian, Turkish, German and others). An English model cannot output Hebrew words.

What does carry over is the model's encoder: it turns lip movement into
features about mouth shapes, not English words. So a Hebrew phrase you
recorded a few times can be recognized when you mouth it again. That is the
**My phrases** mode: good for a fixed set of phrases (commands, common
sentences for someone who cannot speak aloud). For free Hebrew text, use
**Train**: a personal model that learns Hebrew letters from your own lips.

### The road to open-vocabulary Hebrew

1. **Personal Hebrew model: built (the Train page).** Lip reading one person
   is much easier than everyone. It improves with every recording; a few
   hundred sentences should make it useful.
2. **General Hebrew model.** Build a dataset the way Auto-AVSR did: Hebrew
   talking-head video (interviews, lectures, Knesset channel), labels from a
   Hebrew speech recognizer (e.g. ivrit.ai's Hebrew Whisper models), mouth
   crops by this same pipeline, then fine-tune this model with a Hebrew
   vocabulary. Expect hundreds of hours of video. Published results for
   languages trained on similar amounts (Spanish, French, Italian, Portuguese)
   are roughly 40–60% word error.
3. **Language-model correction.** The English mode returns several
   alternatives; a language model (local or an API) choosing the most likely
   sentence fixes many look-alike errors (p/b/m, f/v). The same applies to
   Hebrew once there is a Hebrew model.

## Test results (run in a Linux container, CPU)

- **English, browser end to end** (headless Chromium with a GRID video as a fake
  camera, hold-to-speak and auto mode):
  - "bin blue at f five again" → `BE BLUE AND F FIVE AGAIN` (alternative: `B BLUE AT F FIVE AGAIN`)
  - "bin white by a four now" → `BEEN WIPED BY A FOUR NOW`
  - "bin green by u two now" → `BE GOOD READ BY YOU TOO NOW`

  GRID sentences are deliberately meaningless letter and number strings, unlike
  the TED talks the model learned from, so real sentences should do better.
  About 1–2 s per sentence on a 4-core CPU.
- **My phrases** (GRID speaker 1, 400 clips, phrases cut out with the corpus's
  word timings; enroll 3–5 recordings, test on other recordings of the same
  phrase):
  - 16 two-word phrases ("bin blue", "lay green" …): 62–71% correct first guess, 93% in top 3 (chance 6%)
  - 4 single words: 66–75% correct first guess (chance 25%)

  This is a pessimistic setup: phrases of about 0.6 s that differ by one
  colour word, and video cropped differently from what the model expects. Longer,
  more distinct phrases and 5 recordings each should do better. Your own
  webcam is the real test.

## Privacy and security

- The server listens on 127.0.0.1 only, refuses requests whose Host header is
  not localhost (blocks DNS rebinding), sends no CORS headers (other websites
  cannot call it), limits request size and frame size, validates all input,
  and returns generic errors.
- The page loads nothing from the internet: MediaPipe and its model are in
  `web/vendor`, and the page sets a strict Content-Security-Policy.
- **Training recordings are encrypted** (AES-256-GCM): each file holds the
  96×96 grey mouth crops and their features, never the full camera frame. The
  key is created on first use and kept in the **macOS Keychain** (Windows
  Credential Locker / Linux Secret Service elsewhere). Without a keychain it
  falls back to `~/.config/silentspeak/data.key` (owner-only), outside the data
  folder. If the key is lost, the recordings cannot be read.
- All data folders and files are readable by your user only. The Progress tab
  deletes single recordings or a whole profile.
- The phrase book in `data/phrases` holds features of your lip movements
  (no video), also owner-only. Delete the folder to erase it.
- Profiles are not password-protected: anyone who can use your computer
  account can open the page. That fits one computer and one user; before
  serving it to other people over a network it needs sign-in and per-user
  keys.
- Only network use: the one-time model download from Hugging Face.

## Licenses

- Auto-AVSR code (`third_party/auto_avsr`): Apache 2.0, Imperial College London (Pingchuan Ma).
- Model weights: the authors share them for **non-commercial use**; they were
  trained on LRS3 (TED videos, research use). Fine for a proof of concept;
  a product would need its own weights or a licence.
- MediaPipe (`web/vendor`): Apache 2.0, Google.
