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
The `ZONOS3` trait adds `Zonos3SpeechSynthesisModel` for
[ZONOS3-Small](#zonos3-small) with a local Python server.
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

The [ZONOS3-Small server](#start-the-server) needs a Mac with Apple silicon
and 33 GB of model files.

## Installation

Add the package to your `Package.swift`.

```swift
.package(url: "https://github.com/mattt/AnySpeechSynthesizer", from: "0.1.0")
```

With the default traits, the library has no dependencies.
Enable `MLX` to add Caramel-2,
[MLX Swift](https://github.com/ml-explore/mlx-swift),
and [swift-huggingface](https://github.com/huggingface/swift-huggingface).

```swift
.package(url: "https://github.com/mattt/AnySpeechSynthesizer", from: "0.1.0", traits: ["MLX"])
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
ZONOS3-Small interprets directions in brackets in plain text.
The other models ignore tag meanings in plain text and decide how to pronounce them.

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
    print("Installing \(request.progress.totalUnitCount.formatted(.byteCount(style: .file)))")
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

Caramel-2 and [ZONOS3-Small](#direct-a-reading) both accept `--seed`.
Only Caramel-2 uses `--steps` and the following options.

- `--tone` accepts only `normal`, `thinking`, `happy`, `excited`, `serious`,
  or `shout`.
- `--takes` sets the number of takes per run for files (1 through 4).
- `--no-mastering` disables file mastering
  or playback's automatic gain and limiter.

Run `swift run speak synthesize --help` for all options.

## Models

### System

| | |
| --- | --- |
| Audio | Mono, at the voice's own sample rate: 22.05 kHz for most voices, 16 kHz for the Eloquence voices, such as Eddy |
| Speed | Much faster than real time |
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
The speed at a given rate differs by voice.
`SynthesisOptions.rate` uses a conversion table made for Samantha.
The custom `rate` sets the utterance rate directly.

**Volume.** The package applies `volume` itself,
because the system's utterance volume gives each voice a different gain.

**SSML.** Use `<prosody>`.
The system ignores `rate` and `pitch` in SSML, including custom options.
`capabilities` reports `adjustsRate` and `adjustsPitch` as `true`
for plain text and can't vary by markup.

Unknown `<voice>` identifiers, including names like Eddy,
cause substitutions the package can't detect.
With mixed sample rates, the package resamples to the first voice's rate
unless you set `sampleRate`.

**Word timing.** Check for `nil` in `wordMarkers`.
On macOS 26, the system sometimes reports no markers
for a voice and text that get them on a later attempt.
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

The five files come from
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
For example, it can misread "3.50 dollars" and "1998".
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
The length of a pause depends on the seed,
from almost nothing to about a second.
For a longer pause, try another seed.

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

#### Loudness

Mastering needs the whole run,
so streams and playback use one take with an automatic gain and a limiter instead.
Both work without lookahead or delay.
Cloudy's `stream` uses neither.

The vocoder's own level is low and varies by up to 19 dB between runs.
Each run starts with 9 dB of gain,
which then moves toward about -16 LUFS by at most 3 dB a second.
The limiter holds peaks at -1.35 dB and spans runs,
so a loud ending can lower the start of the next sentence.
The gain brings runs closer together than a fixed gain,
but not as close as file mastering,
and a short, quiet run can end before it reaches the target.

To keep the vocoder's level, set `mastersLoudness` to `false`.
This turns off the gain and the limiter of streams and the mastering of files.

```swift
options[custom: CaramelSpeechSynthesisModel.self] = .init(mastersLoudness: false)
```

#### Performance and memory

On an M4 Max, a stream makes speech about four times faster than real time,
and its first audio comes in under a tenth of a second.
The first request in a process also loads the weights and compiles the model,
which adds about a second.
A file waits for the whole run, and four takes take about as long as the audio.
Synthesis peaks at about 3.5 GB of memory, including 2.3 GB of weights,
which stay loaded until 30 seconds after the last request is released.

**MLX cache.** As in Cloudy's code, Caramel-2 lowers `Memory.cacheLimit`,
the process-wide cache of freed GPU buffers, to 256 MiB when it loads its weights.
It leaves a lower limit unchanged, clears the cache after each request,
and on release restores your limit only if the setting still reads 256 MiB.
If other MLX code in your app sets its own limit,
set it below 256 MiB or set it again when that code starts.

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

The scoring and the mastering are in float64 on the CPU,
so from the same input they differ from Python's values
only by the small amounts in the table.
Without model files, `CaramelSignalTests` compares filters, loudness,
scoring, and mastering with SciPy 1.15.3, NumPy 2.2.6, and pyloudnorm 0.2.0.
Stream tests set `mastersLoudness` to `false` to match Python's `stream`.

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

### ZONOS3-Small

Use `Zonos3SpeechSynthesisModel` to direct a reading with instructions,
inline cues, and an optional reference recording.
The Swift client streams 44.1 kHz mono audio from a Python server on your Mac.
The server uses [MLX Audio](https://github.com/Neywa-Labs/mlx-audio)
and [Jamshoot's 3-bit conversion of ZONOS3-Small](https://huggingface.co/Jamshoot/ZONOS3-Small-3bit-MLX).
On a Mac with 36 GB of memory, generation is slower than playback.
Write a file if you want to hear the speech without interruptions.

#### Start the server

Use a Mac with Apple silicon, [mise](https://mise.jdx.dev/),
[uv](https://docs.astral.sh/uv/), and room for 33 GB of model files.
Run these commands in a checkout of this repository.

```sh
export ZONOS3_WEIGHTS_DIR="$HOME/Models/ZONOS3-Small-3bit-MLX"
mise run prepare:zonos3
mise run serve:zonos3
```

The first task downloads the [checkpoint](https://huggingface.co/Jamshoot/ZONOS3-Small-3bit-MLX/tree/93e97524afd452c75a4817fa8ab03fd4c6843348)
and verifies the files against its SHA-256 manifest.
Skip that task if you already have the files.
The second task installs Python dependencies and starts the server at
`http://127.0.0.1:8093`.
The server handles one request at a time.
`isAvailable` doesn't contact the server.
Use `try await synthesizer.voices()` or `speak status --model zonos3`
to check the connection.

The server reads expert weights from disk as the model selects them.
Use a fast local drive.
By default, the server keeps 32 experts per layer in memory.
It stops if memory pressure becomes critical or system swap usage grows
by more than 512 MB, including swap used by other processes.
To use less memory, try `mise run serve:zonos3 -- --slots 16`.

#### Direct a reading

Enable the `ZONOS3` package trait.
The client doesn't require the `MLX` trait.

```swift
let synthesizer = SpeechSynthesizer(model: Zonos3SpeechSynthesisModel())
var options = SynthesisOptions()
options[custom: Zonos3SpeechSynthesisModel.self] = .init(
    instructions: "Amused, whispering a secret at first, then laughing out loud.",
    seed: 11
)
let text = "[soft, exasperated sigh] [whispering conspiratorially] The kettle has opinions again... "
    + "[bursts out laughing] [louder, still laughing] and this time, "
    + "[incredulous emphasis] the neighbors can hear them!"
try await synthesizer.synthesize(text, to: URL(filePath: "kettle.wav"), options: options)
```

Put the direction just before the words it applies to.
The model interprets square brackets in plain text.
Keep each cue on one line with up to 80 characters inside the brackets
so the server can apply tag guidance.
It infers the language and ignores `language`, `rate`, and `pitch`.
Use `instructions` to describe the voice, pace, or pitch.

For a consistent voice across requests, start the server with a recording
that you have permission to use.
Give it at least one second of speech.
The server uses up to 240 seconds.
If you have a transcript, put it beside the recording as `reference.wav.txt`.

```sh
mise run serve:zonos3 -- --add-voice reader=reference.wav
```

In another terminal, use the name of the recording as the voice identifier.

```sh
swift run --traits ZONOS3 speak --model zonos3 --voice reader --seed 11 \
    --instructions "Amused, whispering a secret at first, then laughing out loud." \
    --output secret.wav "[whispering conspiratorially] The kettle has opinions again... [bursts out laughing]"
```

Without a recording, the model can change speakers between requests,
including between sentences when text arrives in pieces.
A seed fixes the starting point for sampling.
Changing the recording, instructions, or server settings can change the result.

| Custom option | Server default | Effect |
| --- | --- | --- |
| `referenceGuidance` | 1.4 | Emphasizes the reference recording. |
| `instructionGuidance` | 2 | Emphasizes the instructions. |
| `tagGuidance` | 1.5 | Emphasizes inline directions. |
| `temperature` | 0.75 | Controls sampling randomness, from 0 through 2. |
| `topP` | 0.5 | Sets the cumulative probability threshold from 0 through 1. Zero always selects the most likely token. |
| `pauses` | `true` | Asks for pauses of 0.35 seconds or more only where marked. A tag such as `[pause:1.5]` also enables this mode. |
| `maximumDuration` | Based on text length | Limits each request to a positive number of seconds, up to 600. |

Each guidance scale accepts 1 through 5.
For each condition present with a scale above 1,
the server runs the model once more per step.
It compares the result with and without that condition.
Set a scale to 1 to save that work while keeping the cue in the prompt.

For long passages, send text in pieces.
If the model hits its own time limit, the request fails.
An explicit `maximumDuration` lets the server stop early and return the audio
it has generated so far.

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
| `mise run build:zonos3` | Build the library and `speak` with the `ZONOS3` trait. |
| `mise run prepare:zonos3` | Download and verify ZONOS3-Small (33 GB) in `ZONOS3_WEIGHTS_DIR`. |
| `mise run serve:zonos3` | Start the local MLX server. Downloads Python packages only. |
| `mise run test:zonos3-server` | Test guidance, sampling options, and expert caching without weights. Downloads Python packages only. |
| `mise run test:zonos3` | Test the Swift client with a stub. Set `ZONOS3_SERVER_URL` to test a running server too, and `ZONOS3_SAMPLES_DIR` to save WAV files. |
| `mise run lint` | Check the formatting of the Swift sources. |
| `mise run format` | Format the Swift sources in place. |

## License

AnySpeechSynthesizer is available under the [Apache License, Version 2.0](LICENSE).
The Caramel-2 model is a port of Cloudy's code.
The ZONOS3-Small server adapts code from MLX Audio and Zyphra.
See [NOTICE](NOTICE).
