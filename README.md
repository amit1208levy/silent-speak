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

## The deep Hebrew model (trained on a computer)

The personal models of the page and of the iPhone app train a small network on
top of the big encoder, which itself never learns your lips. `silentspeak/deep.py`
tunes the encoder too: the twelve layers above its image layers, 170 million
numbers. It picks out the sentences it knows, and reads any other sentence
freely, as real Hebrew words.

**With a model file that was trained for you** (after the first `./run.sh`)

```bash
.venv/bin/pip install -r requirements.txt                  # if you set this up before this model came
.venv/bin/python -m silentspeak.deep install MODEL.pt      # kept encrypted, like your recordings
./run.sh
```

The reading page then has another tab, **Hebrew (my own model)**. The first
time this downloads about 1.5 GB and builds the word model (a few minutes, 7 GB
of memory). To have it recognise sentences of your own, add them to
`sentences/he.txt`, one on a line.

**On the iPhone**, the app's Test tab reads with the same model. This writes it
as a file for the app; send it to your own phone, open it with Silent Speak, and
then delete it, since it holds your sentences and is not encrypted (the app keeps
it encrypted). More in [ios/README.md](ios/README.md).

```bash
.venv/bin/python -m silentspeak.deep phone MODEL.lips --name "My model"
```

**Training one yourself** took 28 minutes on four server cores; a laptop may
need an hour or two. On a Mac's GPU (`--device mps`) it goes about three times
faster than on the same Mac's CPU, and reads as well: 15 minutes of recordings
took 8. `--device cuda` was not tried. In the app's Train tab choose "Export to
a computer", then:

```bash
.venv/bin/pip install "phonikud-onnx>=1.0.6" onnxruntime "tokenizers<1"    # optional: better labels
.venv/bin/python -m silentspeak.deep train EXPORT.zip      # all of them, if the app made several files
.venv/bin/python -m silentspeak.deep test EXPORT.zip       # on the sentences the app kept for testing
.venv/bin/python -m silentspeak.deep read VIDEO.mov        # any video of you
```

### How it works

1. **An encoder that knows more than English.** It starts from
   [ViSpeR](https://huggingface.co/tiiuae/visper), a lip reader trained on 5,500
   hours of Arabic, Spanish, French, Chinese and English. From it, a few minutes
   of Hebrew go further than from the page's English encoder: 45% of the sounds
   of new sentences wrong instead of 51%.
2. **Sounds, not letters** (`sounds.py`). Lips show sounds, so the model writes
   sounds (28 of them and the space), twice per video frame, trained with CTC.
   Where Phonikud is installed, a sentence's words get the vowels they have in
   that sentence.
3. **Your lips** (`deep.py`). Every recording is shown in 14 variations (speed,
   tilt, size, light, focus, mirrored) with stretches hidden, and half of the
   time as sentences nobody said: pieces of recordings, joined in the middle of
   a vowel or a pause that both have.
4. **From sounds to words** (`wordbeam.py`). A beam search allows only real
   words: 151,000 of them, with a trigram model of 138 million words of
   everyday Hebrew subtitles (`make_word_model.py`). With `--judge` (also for
   `./run.sh`) a Hebrew language model,
   [DictaLM 3.0](https://huggingface.co/dicta-il/DictaLM-3.0-1.7B-Base), steers
   the search: a little better, for 3.5 GB more memory and up to ten seconds a
   sentence. It needs `pip install transformers`.
5. **Known sentences.** Your recorded sentences and `sentences/he.txt` are also
   scored whole. The page shows one in green when it is sure: its sounds fit
   nearly as well as the ones the network writes by itself, and clearly better
   than the second best sentence.

### How well (measured)

One person, 107 recordings, 8 minutes, mostly said aloud rather than mouthed.
No model was trained on the sentences it is measured on here. The held-out ones
were left out in turn, in rounds of training on about 75 recordings each; they
also set how much the words count and when a sentence is green. The test ones,
which the app keeps for testing, played no part in any choice, and were read by
the finished model, trained on the other 94. "Small network" is the kind that
the page and the phone train, on the same recordings and with the same words.

| | Small network, held-out | **Deep model**, held-out | Small network, test | **Deep model**, test |
|---|---|---|---|---|
| Recordings | 37 | 56 | 13 | 13 |
| **Known sentences**: the right one picked out of 903 | 29 | **56** | 11 | **13** |
| … and shown in green, as sure | | 53 | | 12 |
| … a wrong one in green, when the right one is not on the list | | 0 | | 0 |
| **Any sentence**: words wrong | 91% | **75%** | 93% | **75%** |
| … letters wrong | 57% | **41%** | 59% | **41%** |
| … words wrong with `--judge` | | 75% | | 70% |

So known sentences work today. Read freely, about one word in four is exactly
right: often enough to see what a sentence is about, not enough to rely on.
For comparison, ViSpeR gets 30 to 49% of the words wrong in French, Spanish,
Arabic and English, after hundreds of hours of each.

**More recordings help most.** Trained on half of the recordings (3 minutes
instead of 5½), in one of the rounds, it got 52% of the sounds wrong instead of
45%, and picked 16 of 19 known sentences instead of all. Record the way you will
use it: mouthed without sound, if that is the plan.

### Is a new model better?

With more recordings, look at them first: pictures of every day should show your
own mouth, sharp and lit, moving, and not cut at the ends. Then train twice, and
compare the two models on a day that neither has seen (`measure.py`):

```bash
.venv/bin/python ios/tools/read_export.py EXPORT.zip                                     # how many there are
.venv/bin/python -m silentspeak.measure EXPORT.zip --read 2027-01-20                      # learned from all before that day
.venv/bin/python -m silentspeak.measure EXPORT.zip --read 2027-01-20 --before 2027-01-10  # only from what the old model had
```

Both read the same recordings, so the numbers can be compared, which those of
`deep test` on two exports cannot. It prints totals, no sentences. Another random
start alone moves the sounds by up to 3 points. `--to MODEL.pt` keeps the model,
and `deep phone OUT.lips --name NAME --from MODEL.pt` makes the app's file of it.

The person above, with a whole day left out (29 recordings):

| Learned from | Sounds wrong |
|---|---|
| 1¼ minutes | 65% |
| 2½ minutes | 50% |
| 4¾ minutes | 44% |

Learned from the most of these, the model picked all 29 known sentences right,
and got 80% of the words wrong in the ones it did not know. Nine short sentences
said without a voice, in another hour, were harder: 51% of the sounds wrong.

The same person's next export, again with its last day left out (98 recordings,
none of their sentences learned):

| Learned from | Sounds wrong | Words wrong, read freely | Letters wrong | Known sentence picked |
|---|---|---|---|---|
| 7¾ minutes (120 recordings), trained twice | 45% and 47% | 74% and 75% | 42% | 95 of 98 |
| 15 minutes (250 recordings) | 40% | 65% | 34% | 95 of 98 |

The first row's two are the same training on a Mac's CPU and on its GPU, as far
apart as two random starts. With the same weights both devices give the same
output (at most 0.0005 apart), the same loss and the same gradients.

What did not help, on these few recordings, and so is not in the code: learning
first from English speakers; averaging networks, their weights or the mirrored
view; correcting or softening what the network writes; two looks at a clip that
must agree (CR-CTC); resting lips added at both ends; only the first six layers
of the encoder. A second output that reads the sixth layer did a little better
(42% of the sounds wrong), within chance. Tuning the image layers was not tried.

### Whispers

A whisper has no voice, but the mouth still shapes its breath, so a recogniser
of speech hears more in it than a camera sees. On that last day 31 recordings
were whispered, and the app kept their sound. Read freely, by two models that
had not learned them:

| | Words wrong | Letters wrong |
|---|---|---|
| ivrit.ai's Hebrew Whisper (large-v3-turbo), from the sound | 22% | 9% |
| The deep model after 250 recordings, from the lips | 59% | 30% |

That Whisper was not trained on any whispers of this person. It got 18% of the
words wrong in the louder half of them, and 27% in the quieter half. Known
sentences the lips alone picked right, 31 of 31.

### Its sources

- Encoder: ViSpeR (Narayan et al., 2024), [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/),
  so for **non-commercial use**. Downloaded from Hugging Face and checked by its SHA-256.
- [OpenSubtitles 2018](https://opus.nlpl.eu/OpenSubtitles-v2018.php) (Lison and
  Tiedemann, 2016), from http://www.opensubtitles.org/.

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
- `silentspeak/deep.py`: the deep Hebrew model: training, reading, files; `sounds.py`: Hebrew words as sounds;
  `wordbeam.py`: from sounds to real words; `make_word_model.py`: builds the word model; `phone.py`: its files for the iPhone app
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
**Train**: a personal model that learns Hebrew letters from your own lips, or
[the deep Hebrew model](#the-deep-hebrew-model-trained-on-a-computer), which
goes further with the same recordings.

### The road to open-vocabulary Hebrew

1. **Personal Hebrew model: built (the Train page, and the deep model).** Lip
   reading one person is much easier than everyone. It improves with every
   recording; a few hundred sentences should make it useful.
2. **General Hebrew model.** Build a dataset the way Auto-AVSR did: Hebrew
   talking-head video (interviews, lectures, Knesset channel), labels from a
   Hebrew speech recognizer (e.g. ivrit.ai's Hebrew Whisper models), mouth
   crops by this same pipeline, then fine-tune this model with a Hebrew
   vocabulary. Expect hundreds of hours of video. Published results for
   languages trained on similar amounts (Spanish, French, Italian, Portuguese)
   are roughly 40–60% word error.
3. **Language-model correction.** The English mode returns several
   alternatives; a language model (local or an API) choosing the most likely
   sentence fixes many look-alike errors (p/b/m, f/v). The deep Hebrew model
   has a word model for this, and `--judge` adds a large language model.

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
- Only network use: one-time downloads. The models come from Hugging Face and,
  for the deep Hebrew model, the subtitles for its word model from OPUS.

## Licenses

- Auto-AVSR code (`third_party/auto_avsr`): Apache 2.0, Imperial College London (Pingchuan Ma).
- Model weights: the authors share them for **non-commercial use**; they were
  trained on LRS3 (TED videos, research use). Fine for a proof of concept;
  a product would need its own weights or a licence.
- ViSpeR (the deep Hebrew model's encoder, downloaded when it is first used, and
  in the iPhone app, in 8 bits):
  [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/), Narayan et al. 2024: **non-commercial use**.
- DictaLM 3.0 (only with `--judge`): Apache 2.0, Dicta.
- MediaPipe (`web/vendor`): Apache 2.0, Google.
