# AnySpeechSynthesizer

AnySpeechSynthesizer is a Swift package that turns text into speech
with your choice of engine.

```swift
import AnySpeechSynthesizer
import Foundation

let synthesizer = SpeechSynthesizer()
try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"))
```

The default `SystemSpeechSynthesisModel` uses Apple's built-in
`AVSpeechSynthesizer` without a download.
The `MLX` trait adds `CaramelSpeechSynthesisModel` for
[Caramel-2](https://huggingface.co/naklecha/caramel-2).
Switch engines by passing another `SpeechSynthesisModel` to `SpeechSynthesizer`.
Synthesis calls stay the same.

[AnySpeechRecognizer](https://github.com/mattt/AnySpeechRecognizer)
turns speech into text.

## Requirements

- Swift 6.3 or later, with Xcode 26.4 or later
- macOS 26 or later, or iOS 26 or later

Caramel-2 runs only on Macs with Apple silicon.
Install the Metal toolchain with `xcodebuild -downloadComponent MetalToolchain`.
Command-line builds need SwiftPM support for MLX's Metal shaders.

## Installation

Until the first release, specify a branch in your `Package.swift`.

```swift
.package(url: "https://github.com/mattt/AnySpeechSynthesizer", branch: "main")
```

With the default traits, the library has no dependencies.
Enable `MLX` to add Caramel-2,
[MLX Swift](https://github.com/ml-explore/mlx-swift),
and [swift-huggingface](https://github.com/huggingface/swift-huggingface).

```swift
.package(url: "https://github.com/mattt/AnySpeechSynthesizer", branch: "main", traits: ["MLX"])
```

## Usage

### Write a file

The filename extension selects the format.
Most software reads `.wav` (16-bit integers).
Choose `.caf` to preserve Float32 samples exactly
or `.m4a` for smaller, lossy AAC files.

```swift
let synthesizer = SpeechSynthesizer()
try await synthesizer.synthesize(chapter, to: URL(filePath: "chapter.m4a"))
```

Before synthesis, the synthesizer checks the text and destination
and creates an empty temporary file beside the destination.
A missing or unwritable directory causes an immediate error.
The final cancellation check comes after closing the temporary file,
just before replacing the destination.
On failure or cancellation, only the temporary file is removed.

### Synthesize in memory

For short passages, `synthesize(_:)` returns a single value.

```swift
let audio = try await synthesizer.synthesize("Hello, world.")
print(audio.duration, audio.samples.sampleRate)
```

`SynthesizedAudio` stores immutable Float32 `samples`, one array per channel.
`makeBuffer()` copies them into a new `AVAudioPCMBuffer`
for `AVAudioEngine` or `AVAudioFile` and throws if they don't fit.

### Stream audio

Call `streamSynthesis(of:)` to play or send audio during synthesis.

```swift
for try await audio in synthesizer.streamSynthesis(of: chapter) {
    enqueue(try audio.makeBuffer())
}
```

Iteration starts synthesis and requests audio on demand.
`framePosition` locates each `SynthesizedAudio` in the utterance.
Sample rate and channel count stay constant.
Exit the loop or cancel the task to stop.

### Time words

Each marker gives a word's text range and starting frame.

```swift
let text = "One two three."
let audio = try await synthesizer.synthesize(text)
for marker in audio.wordMarkers ?? [] {
    guard let range = marker.range(in: text) else { continue }
    let seconds = Double(marker.framePosition) / audio.samples.sampleRate
    print(text[range], seconds)
}
```

`wordMarkers` stays `nil` until the model reports timing.
An empty array means no word starts in this piece.
To catch late markers, streams that have timing, or can still get it,
hold each piece until the next arrives.

`framePosition` counts output frames from the utterance's start
at any `sampleRate`.
`range(in:)` converts the UTF-16 `textRange` to a `String` range.
SSML ranges refer to the source.
Whether a range includes punctuation depends on the model.

### Speak text as it arrives

`speak` and `streamSynthesis(of:)` accept plain text as it arrives,
for example from a language model.
Pass any `Sendable` `AsyncSequence` of strings.

```swift
let (text, continuation) = AsyncStream.makeStream(of: String.self)
let speech = Task { try await synthesizer.speak(text) }

continuation.yield("The answer is for")
continuation.yield("ty-two. Do you want")
continuation.yield(" to know why?")
continuation.finish()
try await speech.value
```

Send only new text.
Element boundaries can fall midword without affecting sentence breaks.
A sentence is ready when later text can no longer continue it,
usually at the next sentence's first letter, or when input ends.
At line breaks, the synthesizer waits for text after the newline.
Text of more than 300 characters with no ready sentence
is cut after its last whitespace in that length,
or at 300 characters when it has none,
and the part before the cut is ready at once.
A single character of more than 2,400 UTF-16 code units,
such as a letter with thousands of combining marks, can't be cut:
synthesis throws `invalidText`.
So text without letters, such as a long run of numbers, doesn't wait for the end of input.
Sentences without letters or digits, such as a lone emoji, are skipped.
If none remain, synthesis throws `invalidText`.

Each sentence starts a run, except that Caramel-2 can group up to three.
Intonation doesn't carry between runs.
Abbreviations with periods can end runs early.

All runs form one utterance with the same voice, options, and format.
`framePosition` continues across sentences, and marker ranges cover the full text.
Sequence errors end the stream after earlier sentences' audio.

### Play speech

`speak` streams to the default output and returns when playback ends.
Cancel the task to stop.

```swift
try await synthesizer.speak("The build finished.")
```

Unexpected interruptions, such as device changes,
throw `playbackInterrupted` without restarting playback.

On iOS, first set a category that supports playback.
`speak` can activate your audio session when starting the engine
but leaves its category unchanged.

For pauses, mixing, or other outputs, use your own player.
With `AVAudioPlayerNode`, call `scheduleBuffer(_:completionHandler:)`
from a synchronous function.
The async form waits for buffer consumption, so awaiting it can leave gaps.

### Choose a voice

`voices()` lists each voice's identifier, name, and languages,
plus gender, quality, and traits when available.

```swift
let voices = try await synthesizer.voices()
let british = voices.first { voice in
    voice.supports(Locale.Language(identifier: "en-GB")) && !voice.traits.contains(.novelty)
}
try await synthesizer.speak("Mind the gap.", voice: british)
```

With `supports(_:)`, an `en-GB` voice matches `en`.
`Locale.Language` equality requires every component to match.

Only the identifier matters for voice selection.

```swift
let samantha = SpeechSynthesizer.Voice(id: "com.apple.voice.compact.en-US.Samantha")
try await synthesizer.speak("Hello.", voice: samantha)
```

Unknown identifiers throw `voiceNotFound`.
A `voice` overrides `language` without error.
Otherwise, `SynthesisOptions.language` selects the default voice
or throws `unsupportedLanguage` if none matches.
With neither, the system follows the user's language.

### Options

Shared `SynthesisOptions` default to `nil` (the model's choice).

| Option | Meaning |
| --- | --- |
| `rate` | The speed, as a multiple of the voice's normal speed. |
| `pitch` | The pitch, as a multiple of the voice's normal pitch. |
| `volume` | A linear gain from 0 through 1. |
| `language` | The language of the text, for the default voice. |
| `sampleRate` | The sample rate of the audio, in hertz. |

```swift
let options = SynthesisOptions(rate: 1.25, volume: 0.8, sampleRate: 48_000)
try await synthesizer.synthesize(chapter, to: URL(filePath: "chapter.wav"), options: options)
```

The synthesizer applies `volume` and `sampleRate`.
Default sample rates vary by model and voice.
Check `capabilities` for `rate` and `pitch` support.
Models ignore options they can't apply, including other models' custom options.
Out-of-range values throw `unsupportedConfiguration`.

Set custom options by model type.

```swift
var options = SynthesisOptions()
options[custom: SystemSpeechSynthesisModel.self] = .init(pitchMultiplier: 1.5)
```

### Markup

Pass plain text directly or use `SpeechText` for markup.

```swift
try await synthesizer.speak(.ssml("<speak>One <break time=\"500ms\"/> two.</speak>"))
```

`capabilities.markup` lists formats such as `plain`, `ssml`,
and [Caramel-2's pause tags](#text-and-pauses).
Unsupported markup throws `unsupportedMarkup` before synthesis.
In plain text, models ignore tag meanings and decide how to pronounce them.

### Choose a model

Install required assets before synthesis to avoid `missingAssets`.
Synthesis never downloads files.

```swift
let synthesizer = SpeechSynthesizer(model: SystemSpeechSynthesisModel())
if let request = try await synthesizer.assetInstallationRequest() {
    try await request.downloadAndInstall()
}
guard synthesizer.isAvailable else { return }
```

`assetInstallationRequest()` returns `nil` for the system model.
For Caramel-2, the request downloads and verifies five files (2.4 GB).
Its progress counts the bytes of all five files, including files already in the cache,
so the total is the most that the request downloads.

```swift
let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
if let request = try await synthesizer.assetInstallationRequest() {
    print("Installing \(request.progress.totalUnitCount) bytes")
    try await request.downloadAndInstall()
}
try await synthesizer.speak("Hey, um... I'm Caramel. This is actually my voice.")
```

### Errors

For empty text and other package errors, the synthesizer throws
`SpeechSynthesisError`, with `kind`, `message`, and `underlyingError`.
Cancellation throws `CancellationError`.
Custom model, file system, and `AVAudioFile` errors pass through unchanged.

```swift
do {
    try await synthesizer.speak(text, voice: voice)
} catch let error as SpeechSynthesisError where error.kind == .voiceNotFound {
    print("Choose another voice: \(error.message)")
}
```

### Command-line tool

`speak` reads text aloud or writes a file with `--output`.
Without a text argument, it first reads all of standard input.

```console
$ swift run speak "Hello, world."
$ swift run speak "Hello, world." --output hello.wav
$ swift run speak --voice com.apple.voice.compact.en-GB.Daniel --rate 1.2 < chapter.txt
$ swift run speak --markup ssml '<speak>One <break time="500ms"/> two.</speak>'
$ swift run speak voices --language en
$ swift run speak status
$ swift run speak prepare
```

SIGINT and SIGTERM cancel even while `speak` waits for input.
If the first argument names a subcommand, `speak` runs it.
To say a subcommand's name, use `swift run speak synthesize "status"`.

`status` checks availability without downloading.
`prepare` installs assets.
With `MLX`, it verifies Caramel-2's files in the Hugging Face cache
and downloads missing files.

```console
$ swift run --traits MLX speak prepare --model caramel
$ swift run --traits MLX speak "Hello, world." --model caramel
$ swift run --traits MLX speak "I can't believe it." --model caramel --tone happy --seed 7 --steps 10
$ swift run --traits MLX speak "Hello, world." --model caramel --takes 2 --output hello.wav
$ swift run --traits MLX speak "Hello, world." --model caramel --no-mastering --output hello.wav
$ swift run --traits MLX speak "I did. <p:500> I still can't believe it." --model caramel --markup caramel
$ swift run --traits MLX speak voices --model caramel
$ swift run --traits MLX speak status --model caramel
```

`--markup` defaults to `plain`.
For the system model, `--ssml` means `--markup ssml`.
With `MLX`, Caramel-2 accepts `caramel` (`SpeechText.caramel`).
Each model rejects the other's markup with `unsupportedMarkup`
without stripping the tags.

Only Caramel-2 uses `--seed`, `--steps`, and the following options.

- `--tone` accepts only `normal`, `thinking`, `happy`, `excited`, `serious`,
  or `shout`.
- `--takes` sets the number of takes per run for files (1 through 4).
- `--no-mastering` disables file mastering
  or playback's automatic gain and limiter.

Run `swift run speak synthesize --help` for all options.

## Models

### System

Measurements cover macOS 27 only (27.0.1 on an Apple M4 Max).

| | |
| --- | --- |
| Audio | Mono, at the voice's own sample rate: 22.05 kHz for most voices, 16 kHz for the Eloquence voices, such as Eddy |
| Speed | A text of 19 minutes took 12 seconds |
| Markup | Plain text and SSML |
| Rate | From 0.56 to 4 times the normal speed for voices such as Samantha; approximate for other voices |
| Pitch | From 0.5 to 2 times the normal pitch |
| Word timing | A marker for each word |

**Voices.** Installed voices vary by device.
Only users can install higher-quality voices in Accessibility settings.
Personal Voice appears only with permission.
Request access with
`AVSpeechSynthesizer.requestPersonalVoiceAuthorization(completionHandler:)`.
Tests don't use Personal Voice.

Voice identifiers match those of `AVSpeechSynthesisVoice`.

```swift
let voice = SpeechSynthesizer.Voice(AVSpeechSynthesisVoice(language: "en-GB")!)
let systemVoice = AVSpeechSynthesisVoice(identifier: voice.id)
```

**Rate.** `AVSpeechUtterance` rates range from 0 through 1.
At 1, Samantha spoke at 4.0 times normal speed and Eddy at 11.4 times.
`SynthesisOptions.rate` uses a conversion table measured for Samantha.
The custom `rate` sets the utterance rate directly.

**Volume.** At an utterance volume of 0.5,
gain was 0.25 for Samantha, 0.5 for Fred, and 0.16 for Eddy.

**SSML.** Use `<prosody>`.
The system ignores `rate` and `pitch` in SSML, including custom options.
`capabilities` reports `adjustsRate` and `adjustsPitch` as `true`
for plain text and can't vary by markup.

Unknown `<voice>` identifiers, including names like Eddy,
cause substitutions the package can't detect.
With mixed sample rates, the package resamples to the first voice's rate
unless you set `sampleRate`.

**Word timing.** Check for `nil` in `wordMarkers`.
On macOS 26, automated tests sometimes got markers only on later attempts
with the same voice and text.
Some voices include a following period in the range.
SSML markers share one timeline across voices.

**Streaming.** The system delivers audio and markers on the main thread.
Blocking it prevents synthesis from finishing.
The system generates speech much faster than real time regardless of demand.
The model buffers unread audio (88 kB per second at 22.05 kHz).

`AVSpeechSynthesizer` can't stop a write.
Cancellation releases the synthesizer, stops delivery,
and throws `CancellationError` without a partial result.

### Caramel-2

`CaramelSpeechSynthesisModel` is an MLX Swift port of Cloudy's
[Caramel-2](https://huggingface.co/naklecha/caramel-2)
(revision `c9d3330b16626cbbf49339387c67386326aed792`).
Cloudy distilled this English model (1.1 billion parameters)
from OpenBMB's VoxCPM2.
It can't clone voices.

| | |
| --- | --- |
| Audio | Mono at 48 kHz. A stream or playback has pieces of 320 ms, and the last piece of a run can be 160 ms. A file or a single value has one piece for each run. |
| Voices | `caramel-2-female` (the default) and `caramel-2-male` |
| Markup | Plain text, and text with pause tags |
| Rate and pitch | One speed and one pitch; the model ignores `rate` and `pitch` |
| Word timing | None |

#### Install the model

The five files (2,390,171,130 bytes) come from
[`naklecha/caramel-2`](https://huggingface.co/naklecha/caramel-2).
`assetInstallationRequest()` returns `nil` when ready
and throws on unsupported hardware.
`downloadAndInstall()` fetches the pinned revision,
verifies each file's size and SHA-256 digest, and records verification.
Cached bytes count toward progress before verification,
even for files from other tools, which aren't downloaded again.

The shared Hugging Face cache uses `HF_HUB_CACHE`,
then `hub` under `HF_HOME`, then `~/.cache/huggingface/hub`.
Without either variable, sandboxed apps use
`Application Support/AnySpeechSynthesizer/HuggingFace/hub`
in their container, excluded from backups.
Besides App Sandbox, only downloading requires an entitlement
for outgoing network connections.

#### Tones

Caramel-2 reads a tone description before the text.
Only the six tones for which Cloudy reports results are available.

```swift
var options = SynthesisOptions()
options[custom: CaramelSpeechSynthesisModel.self] = .init(tone: .happy)
try await synthesizer.speak("I can't believe you remembered.", options: options)
```

`Tone(named:)` accepts the same names as `--tone` and otherwise returns `nil`.

On the same Mac, identical text, markup, runs, voice, tone, noise `seed`,
sampling `steps`, and take count give the same speech.
The best of four takes isn't always the first.
For streaming input, timing can change the runs.

#### Text and pauses

Write out numbers and abbreviations.
Caramel-2 reads text as written, without expanding numbers.
In tests, it misread "3.50 dollars" and "1998".
It makes more mistakes in long text,
so the model speaks a text in runs of up to three sentences
and no more than 300 characters,
as Cloudy's model card asks.
A run can be longer to keep a pause tag or a control token whole.

When you [speak text as it arrives](#speak-text-as-it-arrives),
each run takes consecutive sentences ready at its start, within those limits.
A cut at 300 characters waits for more text only while the text so far
ends with a control token or the start of one.
It doesn't wait for more.
A skipped sentence forces a break.

During each run, the synthesizer reads ahead for the next,
stopping at 600 UTF-16 code units or more.
It discards empty elements.
After 8 in a row, it waits until a run needs text.

With `SpeechText.caramel` or `--markup caramel`,
`<p:200>`, `<p:500>`, and `<p:900>` suggest short, medium, and long pauses.
In plain text, Caramel-2 reads the tags as text.

```swift
try await synthesizer.speak(.caramel("I did. <p:500> I still can't believe it."))
```

The numbers aren't durations in milliseconds.
For a longer pause, try another seed.
On 2026-12-18, the longest gap in "I did. <p:900> I still can't believe it."
ranged from 50 to 1,070 ms, compared with 60 to 340 ms without the tag
(`caramel-2-female`, one take, seeds 1 through 6).

**Control tokens.** Like Cloudy's code, the tokenizer treats each of eleven
special strings as one control token, even in plain text.
The pause tags use `<|tool_call|>`, `<|execute_start|>`, and `<|execute_end|>`.
The others are `<unk>`, `<s>`, `</s>`, `<|im_end|>`, `<|im_start|>`,
`<|fim_prefix|>`, `<|fim_middle|>`, and `<|fim_suffix|>`.

Caramel-2 wasn't trained to speak these tokens, so they can affect speech.
For untrusted input, such as webpages or language model output,
replace each control token and pause tag with a space.

```swift
let text = CaramelSpeechSynthesisModel.removingControlTokens(from: reply)
try await synthesizer.speak(SpeechText(text))
```

#### Streaming and files

As in Cloudy's `stream` and `generate`, the default is 7 sampling steps
per 160 ms patch for streaming and playback, 16 for files and single values.
Streams and playback return pairs of patches, with a possible final single patch.
Cancellation takes effect after the current patch.

Caramel-2 handles one request at a time.
A request takes its turn when the synthesizer asks for its first piece.
It keeps the turn until the model reports no more pieces,
throws an error, or is released.
The model makes a piece only when the synthesizer reads it,
so a stream iterator that the app stops reading, and still holds,
keeps the other requests waiting.

For files and single values, the model batches four takes per run
with different noise, as Cloudy's `generate` does.
It scores clarity, similarity to the stored voice, and duration,
favoring typical lengths.
It masters the best take to about -16 LUFS with a -1.35 dB peak limit.
When `ffmpeg` is installed, Cloudy's `generate` encodes the mastered audio
with Opus and decodes it again; this version doesn't.

```swift
var options = SynthesisOptions()
options[custom: CaramelSpeechSynthesisModel.self] = .init(takes: 2)
try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"), options: options)
```

`takes` ranges from 1 through 4.
Fewer takes use less time; one take is still mastered.
In the measurements below, one take didn't lower the peak memory.

#### Loudness

Mastering needs the whole run.
Streaming and playback use one take with automatic gain and a limiter.
Both work without lookahead or delay.
Cloudy's `stream` uses neither.

The vocoder's low output varies by up to 19 dB between runs.
Gain and limiting raise median loudness by about 7.5 dB.
To keep the vocoder's level, set `mastersLoudness` to `false`.
This disables streaming gain and limiting or skips mastering the selected take.

```swift
options[custom: CaramelSpeechSynthesisModel.self] = .init(mastersLoudness: false)
```

| Part | Setting |
| --- | --- |
| Gain at the start of each run | 9 dB |
| Measure | An estimate of the loudness of the run so far: K-weighted blocks of 5 ms, without a pause after about its first 0.46 s when the speech before it is at the mean level of the run. The file meter reads blocks of 400 ms, so its value can differ. |
| Target | -14.5 LUFS before the limiter, which gives about -16 LUFS after it |
| Speed | 3 dB in a second at most, up or down, with a smoothing time constant of 0.3 s |
| Limits of the gain | 3 to 21 dB |
| Start of a run | The measure is a guess with the weight of 0.5 s of speech, so the gain moves less and less as the run goes on |
| Pauses | The gain keeps moving toward the value that the measure asks for, then rests |
| Limiter | Peaks at -1.35 dB; it lowers its gain at the sample that would pass the limit, and recovers with a time constant of 50 ms |

Resetting gain to 9 dB per run gave more consistent levels than carrying it over.
The limiter spans runs even with streaming input,
so a loud ending can lower the next sentence's start.

On 2026-12-18, a release build produced 72 streams at 7 steps
(6 texts, both voices, six tones, one run of 2 to 8 seconds each).

| | Vocoder's own level | Fixed gain of 9 dB and limiter | Automatic gain and limiter |
| --- | --- | --- | --- |
| Median loudness | -23.9 LUFS | -16.2 LUFS | -16.4 LUFS |
| Least and greatest loudness | -37.6 and -19.0 LUFS | -28.6 and -12.8 LUFS | -25.6 and -14.2 LUFS |
| Range | 18.6 dB | 15.9 dB | 11.4 dB |
| Standard deviation | 3.9 dB | 3.1 dB | 2.0 dB |
| 5th to 95th percentile | -32.2 to -19.9 LUFS | -23.2 to -13.8 LUFS | -21.7 to -14.5 LUFS |
| Samples that the limiter lowers by more than 1 dB | | 12.0% | 10.6% |

The -1.35 dB limit applies at 48 kHz, before `volume` and resampling.
After 9 dB fixed gain, limiting, and resampling to 44.1 kHz,
the highest peak was 0.881 (-1.1 dBFS), below full scale.

Gain changed by at most 3.0 dB per second
and ended at 4.5 to 18.0 dB (median 9.5 dB).
Total gain changes exceeded the absolute net change
by a median of 2.0 dB and at most 7.4 dB.
The same audio had median levels of -16.9 dBFS RMS after file mastering
and -17.0 dBFS RMS with automatic gain.

The gain makes runs more alike, but not equal.
File mastering comes closer:
it aims each run at -16 LUFS, with at most 24 dB of gain.
To avoid audible changes, gain adjusts slowly.
Short, quiet runs can end before reaching the target.

Before gain, the female voice was 2.9 dB quieter than the male at the median.
Tone medians differed by at most 3.2 dB.
Peaks (median -5.1 dBFS) were about 20 dB above the vocoder's level,
triggering the limiter in most streams.

#### Performance and memory

Measurements on 2026-12-17 used release builds with MLX Swift 0.33.1
on an idle M4 Max (36 GB, macOS 27.0.1) with model files in the system cache.

| | Stream, 7 steps | Stream, 16 steps | File, 1 take | File, 4 takes |
| --- | --- | --- | --- | --- |
| Time to the first audio | 0.07 to 0.08 s | 0.14 to 0.15 s | The whole run | The whole run |
| Time for 1 s of audio | 0.21 to 0.23 s | 0.43 s | 0.43 to 0.44 s | 0.85 to 1.18 s |
| Time for one patch (160 ms of audio) | 0.03 s | 0.06 s | 0.06 s | |

The first stream per process loads weights (0.5 to 0.7 s)
and compiles the model's steps.
With weights loaded, first audio took 0.4 s.

A 5 s file (one run) took 2.2 s with one take and 4.9 s with four.
Across 12 texts, four takes took 0.89 to 1.00 s per 1 s of audio,
longer for some short texts.
One take matched streaming speed at 16 steps despite mastering,
which added no measurable time.

For the 5 s file, `speak` peaked at 3.5 GB with one take and 3.4 GB with four.
Streaming the same text peaked at 2.7 GB by MLX's count.
For 320 patches (51 s), MLX peaked at 3.0 GB decoding 4 patches at a time,
compared with 10.2 GB in one vocoder call.

Runs share 2.3 GB of weights until 30 seconds after the last request's release,
which can follow the end of its audio.

**MLX cache.** `Memory.cacheLimit` controls the process-wide cache
of freed GPU buffers.
Like Cloudy's code, Caramel-2 caps higher limits at 256 MiB when loading weights.
It leaves lower or equal limits unchanged at load and release.
Caramel-2 clears the cache for all MLX code after each request
and when releasing weights.

On release, Caramel-2 restores a limit it lowered
only if the setting still reads 256 MiB.
Other packages can change the same setting independently.

- Your app's changes persist unless you set exactly 256 MiB.
- If another package lowers the limit further and releases last,
  restoring 256 MiB loses the original limit.
  Reverse release order preserves it.
- If both packages set 256 MiB, Caramel-2 can restore the higher limit
  while the other package still runs.

Set your limit below 256 MiB or reapply it when your MLX code starts.

#### Parity with Cloudy's code

`mise run test:parity` compares Swift with `caramel.py` tensors
for four runs and two texts with four takes each.
In the model's bfloat16 arithmetic,
one unit in the last place is up to 0.8% of a value.

| Stage | Limit | Measured |
| --- | --- | --- |
| Tokens, sizes of the run, and noise of a seed | Equal | Equal |
| Vocoder in float32, from Python's patches | 0.0001 | 0 |
| Hidden states after the text, and each sampling step from Python's state | 2% of the peak | 0 to 0.6% |
| First patch of a whole run | 5% of the peak | 0 to 4.1% |
| Number of patches of a whole run | Equal | Equal |
| Audio of a whole run: log-spectral distance | 3 dB | 0.11 to 0.90 dB |
| Audio of a whole run: level | 2 dB | 0.03 to 1.05 dB |
| Score of a take, from Python's patches and audio | 0.005 | 0.0000002 |
| Mastered audio, from Python's take | 0.0001 | 0.0000000003 |
| First patch of each of four takes | 5% of the peak | 0.7 to 4.4% |
| Median number of patches of four takes | 25% | 6 to 9% |

The first three stages use Python inputs with tolerances near one rounding step.
Each patch feeds the next, so rounding differences accumulate.
Later patches differ like separate takes.
Whole runs are compared by duration, spectrum, and level.

Swift's four takes had 28, 35, 30, and 34 patches,
Python's 28, 29, 30, and 42.
Swift kept the second take and Python the first.
Both kept the fourth for the other text.

The scoring and the mastering are in float64 on the CPU,
so from the same input they differ from Python's values
only by the small amounts in the table.
Without model files, `CaramelSignalTests` compares filters, loudness,
scoring, and mastering with SciPy 1.15.3, NumPy 2.2.6, and pyloudnorm 0.2.0.
Stream tests set `mastersLoudness` to `false` to match Python's `stream`.

On 2026-12-16, `hear --backend apple` transcribed 10 sentences (144 words)
per implementation and voice.
Counting numerals and contractions as their spoken words,
word error rates were 2.8 to 4.2% for Swift
and 2.1 to 4.9% for Cloudy's `stream`.
Most errors matched, including "quit" for "quick".
On 2026-12-17, Swift scored 2.1 to 6.2% for streams,
1.4 to 5.6% for one-take files, and 2.8 to 3.5% for four-take files.
These rates are 2 to 9 wrong words of 144.
No test checked whether the differences between them are more than chance.

#### License

Caramel-2's code and weights are under the Apache License, Version 2.0.
Apps built with the `MLX` trait distribute compiled code derived from Caramel-2,
even when users download the weights.
Include this package's complete [NOTICE](NOTICE) and [LICENSE](LICENSE)
(Apache License, Version 2.0), for example in your app's acknowledgments.

`NOTICE` includes Caramel-2's attribution and the MIT license for pyloudnorm,
whose loudness meter the port includes.
That license must accompany every copy.
The model's `attribution` is only a display credit and doesn't replace `NOTICE`.

The package downloads the weights and doesn't include them.
If you bundle or host them, you also distribute them
and must include Caramel-2's `LICENSE` and `NOTICE` files with them.

### Custom models

Implement `SpeechSynthesisModel` for configuration
and `SpeechSynthesisExecutor` for each utterance.
The synthesizer validates text, markup, and options,
handles files, streams, and playback, and calls `next()` on demand.
When synthesis stops, it releases the executor.
Free resources in the executor's deinitializer.

For word timing, implement `takeWordMarkers()`.
If it returns `nil` until your engine reports its first marker,
also return `true` from `mayReportWordMarkers`.
The synthesizer converts seconds from the start of your audio to output frames.

This model generates a one-second tone for any text.

```swift
import AnySpeechSynthesizer
import Foundation
import Synchronization

struct ToneModel: SpeechSynthesisModel {
    var availability: Availability<Never> { .available }

    func voices() async throws -> [SpeechSynthesizer.Voice] {
        [SpeechSynthesizer.Voice(id: "a4", name: "A4")]
    }

    func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
        if let voice = request.voice, voice.id != "a4" {
            throw SpeechSynthesisError.voiceNotFound("The model has no voice with the identifier \(voice.id).")
        }
        return ToneExecutor()
    }
}

final class ToneExecutor: SpeechSynthesisExecutor {
    private let remaining = Mutex(10)

    func next() async throws -> AudioSamples? {
        let isDone = remaining.withLock { count in
            count -= 1
            return count < 0
        }
        guard !isDone else { return nil }
        let samples = (0 ..< 2_400).map { frame in
            Float(0.25 * sin(2 * Double.pi * 440 * Double(frame) / 24_000))
        }
        return AudioSamples(samples, sampleRate: 24_000)
    }
}

let synthesizer = SpeechSynthesizer(model: ToneModel())
```

Your model receives each request unchanged,
with the text, the markup, and shared option values already checked.
Use `request.validate(for:)` if callers can invoke `makeExecutor(for:)` directly.
Ignore options you can't apply.
Reject unknown voice identifiers and, without a voice, unsupported languages.
Check the range of your custom options yourself.

`delivery` is `incremental` for streaming and playback,
with one executor per sentence for text in pieces.
Reserve whole-utterance operations like take selection
for `whole` delivery (files and single values).

Report required files in `availability`,
return a request from `assetInstallationRequest()`,
and provide credits in `attribution`.

## Limitations

- The package compiles for iOS but hasn't run there.
- Caramel-2 is untested below 36 GB of memory.
  Tests use only MLX Swift 0.33.1.
- `speak` tests use controlled output.
  Device changes on the default output are untested.
- Tests check format, duration, and silence, not sound quality.
  The owner has listened to file and stream samples of both engines,
  on one Mac (2026-12-17 and 2026-12-18).

A model for hosted services is planned.

## Development

The [mise](https://mise.jdx.dev/) tasks use Swift from the selected Xcode.
MLX tasks require Apple silicon and the Metal toolchain.

| Task | Description |
| --- | --- |
| `mise run setup` | Resolve package dependencies. |
| `mise run build` | Build the library and the `speak` command. |
| `mise run build:ios` | Compile the library for iOS. |
| `mise run build:mlx` | Build the library and `speak` with the `MLX` trait. |
| `mise run test` | Run the tests, which use the system's voices and need no download, network, or audio file. |
| `mise run test:mlx` | Run the tests with the `MLX` trait and its GPU tests, without a download. |
| `mise run test:parity` | Compare the Caramel-2 port with tensors from Cloudy's Python code. Needs the files from `prepare:caramel`, and runs `reference:caramel`. |
| `mise run reference:caramel` | Run Cloudy's Python code and write reference tensors into `.build/caramel-parity`, which Git ignores. Downloads the code (60 KB) and its Python packages (about 380 MB) into a temporary directory, unless the tensors are current. Needs [uv](https://docs.astral.sh/uv/). |
| `mise run prepare:caramel` | Download and verify the files of Caramel-2 (2.4 GB). |
| `mise run lint` | Check the formatting of the Swift sources. |
| `mise run format` | Format the Swift sources in place. |

## License

AnySpeechSynthesizer is available under the [Apache License, Version 2.0](LICENSE).
The Caramel-2 model is a port of Cloudy's code.
See [NOTICE](NOTICE).
