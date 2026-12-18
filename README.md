# AnySpeechSynthesizer

AnySpeechSynthesizer is a Swift package that turns text into speech
with your choice of engine.

```swift
import AnySpeechSynthesizer
import Foundation

let synthesizer = SpeechSynthesizer()
try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"))
```

The default `SystemSpeechSynthesisModel` uses Apple's built-in `AVSpeechSynthesizer`
and needs no download.
With the `MLX` trait, `CaramelSpeechSynthesisModel` runs
[Caramel-2](https://huggingface.co/naklecha/caramel-2) on a Mac with Apple silicon.
Switch engines by passing another `SpeechSynthesisModel` to `SpeechSynthesizer`.
Synthesis calls stay the same.

[AnySpeechRecognizer](https://github.com/mattt/AnySpeechRecognizer)
turns speech into text.

## Requirements

- Swift 6.3 or later, with Xcode 26.4 or later
- macOS 26 or later, or iOS 26 or later

The Caramel-2 model supports macOS on Apple silicon.
Install the Metal toolchain with `xcodebuild -downloadComponent MetalToolchain`.
Command-line builds need SwiftPM support for MLX's Metal shaders.

## Installation

Until the first release, specify a branch in your `Package.swift`.

```swift
.package(url: "https://github.com/mattt/AnySpeechSynthesizer", branch: "main")
```

With the default traits, the library has no dependencies.
Enable the `MLX` trait to add the Caramel-2 model,
[MLX Swift](https://github.com/ml-explore/mlx-swift),
and [swift-huggingface](https://github.com/huggingface/swift-huggingface).

```swift
.package(url: "https://github.com/mattt/AnySpeechSynthesizer", branch: "main", traits: ["MLX"])
```

## Usage

### Write a file

Choose the format by filename extension.
`.wav` holds 16-bit integers, which most software reads.
`.caf` preserves Float32 samples exactly.
Use `.m4a` for smaller, lossy AAC files.

```swift
let synthesizer = SpeechSynthesizer()
try await synthesizer.synthesize(chapter, to: URL(filePath: "chapter.m4a"))
```

Before synthesis, the synthesizer checks the destination and text,
then creates an empty temporary file alongside the destination.
Missing or unwritable directories cause an immediate error.
On failure or cancellation, the synthesizer removes the temporary file
and preserves the destination.
The last cancellation check comes after the temporary file closes,
just before it replaces the destination.

### Synthesize in memory

For short passages, `synthesize(_:)` returns a single value.

```swift
let audio = try await synthesizer.synthesize("Hello, world.")
print(audio.duration, audio.samples.sampleRate)
```

`SynthesizedAudio` stores immutable Float32 `samples`, one array per channel.
`makeBuffer()` copies the samples into a new `AVAudioPCMBuffer`
for `AVAudioEngine` or `AVAudioFile`.
It throws if a buffer can't hold the audio.

### Stream audio

Call `streamSynthesis(of:)` to play or send audio during synthesis.

```swift
for try await audio in synthesizer.streamSynthesis(of: chapter) {
    enqueue(try audio.makeBuffer())
}
```

`framePosition` locates each `SynthesizedAudio` in the utterance.
Sample rate and channel count stay constant.
Iteration starts synthesis and requests audio on demand.
To stop, exit the loop or cancel the task.

### Time words

When a model reports word timing, each `SynthesizedAudio` has `wordMarkers`.
A marker gives a word's range in the text and the frame where the word starts.

```swift
let text = "One two three."
let audio = try await synthesizer.synthesize(text)
for marker in audio.wordMarkers ?? [] {
    guard let range = marker.range(in: text) else { continue }
    let seconds = Double(marker.framePosition) / audio.samples.sampleRate
    print(text[range], seconds)
}
```

`wordMarkers` is `nil` if the model reports no timing,
and empty if no word starts in that piece of a stream.
The first pieces of a stream can have `nil` until the model's first report.
`framePosition` counts frames of the output from the start of the utterance,
so markers stay correct at any `sampleRate`.
`textRange` counts UTF-16 code units, and `range(in:)` converts it for a `String`.
For SSML, ranges refer to the SSML source.
Models differ on whether a word includes adjacent punctuation.
To attach late markers, a stream with markers holds each piece
until the model returns the next.

### Speak text as it arrives

`speak` and `streamSynthesis(of:)` also accept text in pieces,
such as the output of a language model.
Pass any `AsyncSequence` of strings.

```swift
let (text, continuation) = AsyncStream.makeStream(of: String.self)
let speech = Task { try await synthesizer.speak(text) }

continuation.yield("The answer is for")
continuation.yield("ty-two. Do you want")
continuation.yield(" to know why?")
continuation.finish()
try await speech.value
```

Each element is the next part of the text, not all of the text so far.
Elements can end anywhere, even inside a word.
The synthesizer speaks one sentence in each run of the model, with the same voice and options.
Caramel-2 is the exception: it speaks up to three complete sentences in one run, as its section describes.
A sentence is ready to speak when the first letter of the next sentence arrives, or when the text ends.
A sentence that ends its line is ready when text arrives after the line: the newline alone is not enough.
Text of more than 300 characters with no end of a sentence is cut after its last space in that length,
or at 300 characters when it has no space, and the part before the cut is ready at once.
The cuts don't depend on where elements end.
A sentence without letters or digits, such as a lone emoji, is skipped.
Text with nothing but such sentences causes an `invalidText` error.
The text must be plain.

The result is one utterance.
`framePosition` continues across sentences, the format stays constant,
and marker ranges refer to all the text received, in order.
An error from the sequence ends the stream after the audio of earlier sentences.

### Play speech

`speak` streams to the default audio output and returns when playback finishes.
Cancel the task to stop.

```swift
try await synthesizer.speak("The build finished.")
```

If output stops unexpectedly, as during a device change,
`speak` throws a `playbackInterrupted` error without restarting.

On iOS, `speak` uses your app's audio session without changing its category.
First set a category that supports playback.
Starting the engine can activate the session.

For pauses, other outputs, or mixing, schedule buffers on your own player.
With `AVAudioPlayerNode`, call `scheduleBuffer(_:completionHandler:)`
from a synchronous function.
The asynchronous form returns only when the player has consumed the buffer,
so a loop that awaits it schedules each piece too late and can leave gaps.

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

`supports(_:)` compares language components, so an `en-GB` voice supports `en`.
`Locale.Language` equality requires every component to match,
so `en` doesn't equal `en-GB`.

Each model selects voices by identifier alone.
If you know the identifier, create the voice directly.

```swift
let samantha = SpeechSynthesizer.Voice(id: "com.apple.voice.compact.en-US.Samantha")
try await synthesizer.speak("Hello.", voice: samantha)
```

The default voice follows `SynthesisOptions.language`.
With neither voice nor language specified, the system follows the user's language.
Unknown voice identifiers cause a `voiceNotFound` error.

### Options

Shared settings in `SynthesisOptions` default to `nil` (the model's choice).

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

The synthesizer applies `volume` and `sampleRate` for every model.
Default sample rates vary by model and voice.
Check `capabilities` for `rate` and `pitch` support.
`adjustsRate` and `adjustsPitch` describe the model, not each request:
the system model reports `true` for both and ignores both options for SSML text.
Models ignore options that they can't apply,
such as a `rate` for a model with one speed or another model's custom options.
A value out of range causes an `unsupportedConfiguration` error.
Without a `voice`, a `language` that no voice of the model supports
causes an `unsupportedLanguage` error.
With a `voice`, the voice decides and `language` causes no error.

Use custom options for model-specific settings.

```swift
var options = SynthesisOptions()
options[custom: SystemSpeechSynthesisModel.self] = .init(pitchMultiplier: 1.5)
```

### Markup

Pass plain text directly or use `SpeechText` for markup.

```swift
try await synthesizer.speak(.ssml("<speak>One <break time=\"500ms\"/> two.</speak>"))
```

`capabilities.markup` lists supported formats.
Models can supplement `plain` and `ssml` with custom syntax,
such as the [pause tags of Caramel-2](#text-and-pauses).
Unsupported formats cause an `unsupportedMarkup` error.
Text in an unsupported format is never spoken, with or without its markup.
Plain text has no markup: models don't obey tags in it,
and each model decides how to speak them.

### Choose a model

Install any required assets before synthesis.

```swift
let synthesizer = SpeechSynthesizer(model: SystemSpeechSynthesisModel())
if let request = try await synthesizer.assetInstallationRequest() {
    try await request.downloadAndInstall()
}
guard synthesizer.isAvailable else { return }
```

The system model needs no files, so `assetInstallationRequest()` returns `nil`.
Synthesis never downloads files.
Missing files cause a `missingAssets` error.

`CaramelSpeechSynthesisModel` downloads and verifies five files (2.4 GB) on request.

```swift
let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
if let request = try await synthesizer.assetInstallationRequest() {
    print("Downloading \(request.progress.totalUnitCount) bytes")
    try await request.downloadAndInstall()
}
try await synthesizer.speak("Hey, um... I'm Caramel. This is actually my voice.")
```

### Errors

For errors such as empty text, the package throws `SpeechSynthesisError`,
with `kind`, `message`, and `underlyingError` properties.
Cancellation throws `CancellationError`.
Errors from custom models, the file system, and `AVAudioFile`
pass through unchanged.

```swift
do {
    try await synthesizer.speak(text, voice: voice)
} catch let error as SpeechSynthesisError where error.kind == .voiceNotFound {
    print("Choose another voice: \(error.message)")
}
```

### Command-line tool

`speak` reads text aloud or writes a file with `--output`.
Omit the text argument to read standard input.

```console
$ swift run speak "Hello, world."
$ swift run speak "Hello, world." --output hello.wav
$ swift run speak --voice com.apple.voice.compact.en-GB.Daniel --rate 1.2 < chapter.txt
$ swift run speak --markup ssml '<speak>One <break time="500ms"/> two.</speak>'
$ swift run speak voices --language en
$ swift run speak status
$ swift run speak prepare
```

`--markup` names the markup of the text: `plain` (the default) or `ssml`.
`--ssml` is the same as `--markup ssml`.
A model that doesn't accept the markup causes an `unsupportedMarkup` error; `speak` doesn't remove the markup.

`status` checks availability and `prepare` installs assets.
If the first argument names a subcommand, `speak` runs it.
To say the name, use `swift run speak synthesize "status"`.
SIGINT and SIGTERM cancel even while `speak` waits for standard input.

With `MLX` enabled, `prepare` verifies the Caramel-2 files in the Hugging Face cache,
downloading them (2.4 GB) if needed.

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

`--tone` takes one of `normal`, `thinking`, `happy`, `excited`, `serious`, and `shout`;
another name is an error.
`--takes` sets the number of takes of each run for a file, from 1 through 4.
`--no-mastering` gives audio at the vocoder's own level:
a file without the loudness mastering, and playback without its automatic gain and limiter.
Only the caramel model reads `--tone`, `--seed`, `--steps`, `--takes`, and `--no-mastering`;
the system model ignores them.
With `MLX` enabled, `--markup` also takes `caramel`, which is `SpeechText.caramel`:
the tags `<p:200>`, `<p:500>`, and `<p:900>` request a short, medium, or long pause.
Without it, the caramel model reads these characters as text.
The caramel model doesn't accept `ssml`, and the system model doesn't accept `caramel`;
each is an `unsupportedMarkup` error.
Neither synthesis nor `status` downloads files.
Run `swift run speak synthesize --help` for options.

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
Personal Voice appears only with the user's permission.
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
The model converts `SynthesisOptions.rate` using a table of speeds
measured for Samantha.
The custom `rate` option sets the utterance rate directly.

**Volume.** At an utterance volume of 0.5,
gain was 0.25 for Samantha, 0.5 for Fred, and 0.16 for Eddy.

**SSML.** The system ignores the utterance's rate and pitch,
so `rate` and `pitch` have no effect, even as custom options.
Use `<prosody>`.
The model's `capabilities` still report `adjustsRate` and `adjustsPitch` as `true`,
because the two values are true for plain text and can't differ by markup.

For unknown `<voice>` identifiers, including names like Eddy,
the system silently substitutes another voice.
The package can't detect the substitution.

When a text names voices with different sample rates,
the first voice sets the rate unless you set `sampleRate`.
The package resamples the rest.

**Word timing.** The system reports a marker for each word, but not for every utterance.
On macOS 26, some utterances in automated tests had no markers,
while later ones with the same voice and text had them.
`wordMarkers` is then `nil`, so check for it.
Some voices include a following period in the word's range, and others don't.
In SSML with several voices, markers stay on the timeline of the whole utterance.

**Main thread.** The system delivers audio and markers on the main thread.
Synthesis can't finish while that thread is blocked.

**Memory.** The system generates speech much faster than real time
regardless of demand.
The model buffers unread audio (88 kB per second at 22.05 kHz).

**Cancellation.** `AVSpeechSynthesizer` can't stop a write.
Canceling releases the synthesizer, stopping delivery.
System cancellation also throws `CancellationError` without a partial result.

### Caramel-2

`CaramelSpeechSynthesisModel` is a Swift port of
[Caramel-2](https://huggingface.co/naklecha/caramel-2) by Cloudy,
a text-to-speech model with 1.1 billion parameters that is distilled from VoxCPM2 by OpenBMB.
It runs with MLX on a Mac with Apple silicon, and it speaks English.
The port is of revision `c9d3330b16626cbbf49339387c67386326aed792`.

| | |
| --- | --- |
| Audio | Mono at 48 kHz. A stream or playback has pieces of 320 ms, and the last piece of a run can be 160 ms. A file or a single value has one piece for each run. |
| Voices | `caramel-2-female` (the default) and `caramel-2-male` |
| Markup | Plain text, and text with pause tags |
| Rate and pitch | One speed and one pitch; the model ignores `rate` and `pitch` |
| Word timing | None |

#### Install the model

The model uses five files (2,390,171,130 bytes)
from [`naklecha/caramel-2`](https://huggingface.co/naklecha/caramel-2).
`assetInstallationRequest()` returns a request, or `nil` if the model is ready.
It throws if the hardware cannot run the model.
Call `downloadAndInstall()` to fetch the pinned revision,
verify the size and SHA-256 digest of each file, and record verification.
The request's progress counts the bytes of all five files that are in the cache,
before their verification.
A file that another tool cached counts at once, and it is verified without a second download.

Other tools can share the Hugging Face cache.
Set `HF_HUB_CACHE` to choose the cache directory.
Otherwise, the package uses `hub` under `HF_HOME` if set,
or `~/.cache/huggingface/hub`.
Without either variable, a sandboxed app uses
`Application Support/AnySpeechSynthesizer/HuggingFace/hub` in its container,
which the package excludes from backups.
Besides App Sandbox, only downloading requires an entitlement for outgoing network connections.

#### Tones

A tone is a description that the model reads before the text.
The package has the six tones of Cloudy's code:
`normal`, `thinking`, `happy`, `excited`, `serious`, and `shout`.

```swift
var options = SynthesisOptions()
options[custom: CaramelSpeechSynthesisModel.self] = .init(tone: .happy)
try await synthesizer.speak("I can't believe you remembered.", options: options)
```

The model has no other tone, because Cloudy states results for these six only.
`Tone(named:)` gives the tone with one of the six names, and `nil` for another name.
The custom options also set the `seed` of the noise and the number of sampling `steps`.
The same text, voice, tone, steps, seed, and number of takes give the same speech on one machine,
when the text has the same runs.
A file with one take can be another reading than a file with four, because the take that scores best
is not always the first.
The runs of a text that arrives in pieces depend on when its sentences arrive,
so the same text can give other speech from one time to the next.

#### Text and pauses

The model reads text as it is written.
Write numbers and abbreviations as words: in tests, it read "3.50 dollars" and "1998" wrong.
It makes more mistakes in long text,
so the model speaks a text in runs of up to three sentences and no more than 300 characters,
as Cloudy's model card asks.
Intonation doesn't carry from one run to the next.
For a text that arrives in pieces, a run starts when one or more sentences are ready,
as [Speak text as it arrives](#speak-text-as-it-arrives) defines it.
The run has the sentences that are ready at that time and follow each other in the text, with the same limits.
It does not wait for further text to fill the run,
so the first sentence is spoken alone when the second is not ready yet.
The last sentence so far is not ready, so it does wait: for the next letter, or for the end of the text.
A sentence after one that is not spoken, such as a lone emoji, starts a run.
While the model speaks a run, the synthesizer reads further elements,
so the sentences that become ready during a run share the next run.
It stops reading when it has 600 UTF-16 code units or more after the text of the current run.
It does not keep empty elements, and after 8 of them in a row it reads again only when a run needs text.

With `SpeechText.caramel`, the tags `<p:200>`, `<p:500>`, and `<p:900>`
request a short, medium, or long pause.
The model treats a tag as a hint, not as a length in milliseconds.
The length of a pause also changes with the seed.
On 2026-12-18, "I did. <p:900> I still can't believe it." with `caramel-2-female` and one take
gave a longest gap of 50 to 1,070 ms over the seeds 1 through 6,
and the same text without the tag gave a longest gap of 60 to 340 ms.
If you need a longer pause, try another seed.

```swift
try await synthesizer.speak(.caramel("I did. <p:500> I still can't believe it."))
```

With the `speak` command, use `--markup caramel`.

The model's tokenizer also finds eleven special tokens in a text, as Cloudy's code does:
`<unk>`, `<s>`, `</s>`, `<|im_end|>`, `<|im_start|>`, `<|tool_call|>`, `<|execute_start|>`,
`<|execute_end|>`, `<|fim_prefix|>`, `<|fim_middle|>`, and `<|fim_suffix|>`.
Each becomes one control token for the model and not its characters, in plain text also.
`<|tool_call|>`, `<|execute_start|>`, and `<|execute_end|>` are the tokens of the three pause tags.
The model was not trained to speak these tokens, so a text that has them can change the speech.
For text from a source that you don't control, such as a web page or the reply of a language model,
remove them first:

```swift
let text = CaramelSpeechSynthesisModel.removingControlTokens(from: reply)
try await synthesizer.speak(SpeechText(text))
```

The function puts a space in place of each special token and each pause tag.

#### Streaming

In a stream or playback, the model makes each piece of audio when the synthesizer asks for it.
The model makes audio in patches of 160 ms, and a piece of a stream is two patches.
The last piece of a run has one patch when the run has an odd number of them.
A stream or playback uses 7 sampling steps for each patch,
and a file or a single value uses 16, as `stream` and `generate` do in Cloudy's code.
Cancellation takes effect after the patch in progress.

The model runs one request at a time; a second request waits for the first.
A request keeps its turn from its first piece until it returns its last piece or is released.
The model makes a piece only when the synthesizer reads it,
so a stream that the app stops reading, and still holds, keeps the other requests waiting.

#### Takes and loudness

For a file or a single value, the model makes four takes of each run in one batch,
each from other noise, as `generate` does in Cloudy's code.
It keeps the take that scores best and masters its loudness to about -16 LUFS,
with a peak limit of -1.35 dB.
The score prefers a clear voice that is near the stored voice and has a usual length.
The audio of such a run arrives as one piece when the run is complete.

```swift
var options = SynthesisOptions()
options[custom: CaramelSpeechSynthesisModel.self] = .init(takes: 2)
try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"), options: options)
```

`takes` is from 1 through 4. Fewer takes use less time and memory; one take is still mastered.

A stream or playback has one take, and the model can't master it,
because the mastering measures the loudness of the whole run.
The vocoder's own level is low, and it differs by up to 19 dB from one run to the next.
So the model gives a stream a gain that follows the loudness of each run slowly, and then a limiter.
Neither reads a sample ahead, so the first audio is not later.
Cloudy's `stream` has neither.

| Part | Setting |
| --- | --- |
| Gain at the start of each run | 9 dB |
| Measure | The loudness of the run so far, as the loudness meter measures it: K-weighted, without the pauses |
| Target | -14.5 LUFS before the limiter, which gives about -16 LUFS after it |
| Speed | 3 dB in a second at most, up or down, with a smoothing time constant of 0.3 s |
| Limits of the gain | 3 to 21 dB |
| Start of a run | The measure is a guess with the weight of 0.5 s of speech, so the gain moves less and less as the run goes on |
| Limiter | Peaks at -1.35 dB; it lowers its gain at the sample that would pass the limit, and recovers with a time constant of 50 ms |

Each run starts anew at 9 dB, because the level of one run says little about the level of the next:
in a test, a gain that kept the level of the run before gave a wider spread than a fresh start.
The limiter carries on from one run to the next, for the whole stream.
When the text arrives in pieces, the stream is every run of the text,
so a loud end of one sentence still holds down the start of the next sentence.

The limit of -1.35 dB is for the model's own samples at 48 kHz.
The synthesizer applies `volume` and converts to another sample rate after the limiter,
and a conversion can give peaks that are a little over the limit:
when the limited audio of the 72 streams below was converted to 44.1 kHz with the fixed gain of 9 dB,
the highest peak was 0.881 (-1.1 dBFS), which is still under full scale.

These are the values of 72 streams with 7 steps (6 texts, both voices, and the six tones),
each of which is one run of 2 to 8 seconds, measured with a release build on 2026-12-18:

| | Vocoder's own level | Fixed gain of 9 dB and limiter | Automatic gain and limiter |
| --- | --- | --- | --- |
| Median loudness | -23.9 LUFS | -16.2 LUFS | -16.4 LUFS |
| Least and greatest loudness | -37.6 and -19.0 LUFS | -28.6 and -12.8 LUFS | -25.6 and -14.2 LUFS |
| Range | 18.6 dB | 15.9 dB | 11.4 dB |
| Standard deviation | 3.9 dB | 3.1 dB | 2.0 dB |
| 5th to 95th percentile | -32.2 to -19.9 LUFS | -23.2 to -13.8 LUFS | -21.7 to -14.5 LUFS |
| Samples that the limiter lowers by more than 1 dB | | 12.0% | 10.6% |

The gain never changed by more than 3.0 dB in a second.
At the end of a stream it was from 4.5 to 18.0 dB, with a median of 9.5 dB.
In the median stream, the gain moved 2.0 dB more than the distance from its start to its end,
which is the part that went up and came down again; the most was 7.4 dB.
After the mastering of a file, the same audio had a median level of -16.9 dBFS RMS,
and the streams with the automatic gain had -17.0 dBFS RMS.

The gain makes runs more alike, but not equal: only the mastering of a file does that.
The gain is slow so that a listener does not hear the level move,
and a quiet run of a few seconds ends before the gain arrives.
At the vocoder's own level, the female voice was 2.9 dB quieter than the male voice in the median,
and the medians of the six tones were within 3.2 dB of each other.
The vocoder's peaks are about 20 dB over its level, with a median peak of -5.1 dBFS,
so the limiter works in most streams.

An earlier version gave a stream and playback the vocoder's own level.
A stream and playback now have the gain and the limiter by default,
so they are about 7.5 dB louder in the median than before.

Set `mastersLoudness` to `false` for audio at the vocoder's own level,
which is the level of the earlier version,
for example when your app has its own loudness processing.
A file then has the chosen take without the mastering,
and a stream or playback has neither the gain nor the limiter:

```swift
options[custom: CaramelSpeechSynthesisModel.self] = .init(mastersLoudness: false)
```

#### What this version does not do

Cloudy's `generate` encodes the mastered audio with Opus and decodes it again; this version doesn't.
It doesn't expand numbers, clone voices, or report word timing,
and it doesn't run on iOS.

#### Performance and memory

These measurements used release builds with MLX Swift 0.33.1
on an M4 Max with 36 GB of memory running macOS 27.0.1, on 2026-12-17,
with no other work on the Mac.
Model files were in the system's file cache.

| | Stream, 7 steps | Stream, 16 steps | File, 1 take | File, 4 takes |
| --- | --- | --- | --- | --- |
| Time to the first audio | 0.07 to 0.08 s | 0.14 to 0.15 s | The whole run | The whole run |
| Time for 1 s of audio | 0.21 to 0.23 s | 0.43 s | 0.43 to 0.44 s | 0.85 to 1.18 s |
| Time for one patch (160 ms of audio) | 0.03 s | 0.06 s | 0.06 s | |

A file has no audio before its first run is complete,
so a text of one run of 5 s waits 2.2 s with one take and 4.9 s with four.
Four takes of 12 texts took 0.89 to 1.00 s for 1 s of audio; some short texts took more.
The first stream of a process also loads the weights, which took 0.5 to 0.7 s,
and compiles the model's steps: with the weights loaded, its first audio came after 0.4 s.
Mastering does not add a measurable time: a file with one take has the speed of a stream with 16 steps.

The loaded weights use 2.3 GB.
Writing a file of 5 s with the `speak` command had a peak memory footprint of 3.5 GB with one take
and 3.4 GB with four takes.
A stream of the same text had a peak of 2.7 GB in MLX's own count.
The vocoder decodes a take 4 patches at a time, because the memory of one call grows with its length:
for a take of 320 patches (51 s), MLX's peak was 3.0 GB in such pieces and 10.2 GB in one call.
Runs share the loaded weights.
The weights stay loaded for 30 seconds after the last request is released,
which can be later than the end of its audio.

**The cache limit of MLX.** MLX keeps the GPU buffers that a computation frees, up to `Memory.cacheLimit`.
That limit is one setting for the whole process, and the model changes it.
When the weights load and the limit is over 256 MiB, the model remembers the limit and sets 256 MiB,
as Cloudy's code does; a limit of 256 MiB or less stays.
When the weights are released, the model puts the remembered limit back,
but only if the limit is still exactly 256 MiB, and it clears the cache.
So other MLX code in your app also runs with 256 MiB while the weights are loaded,
which is until 30 seconds after the last request is released.
The model also clears the cache after each request, which frees the cached buffers of other MLX code.

Your app, or another package, can change the same setting, and nothing coordinates the changes.
The cases below are for a limit that was over 256 MiB when the weights loaded.
Only then does the model remember a limit and put it back;
with a limit of 256 MiB or less at that time, the model sets nothing at the load and at the release.
The limit after the release depends on the order of the changes:

- A limit that your app sets while the weights are loaded stays after the release,
  unless it is exactly 256 MiB.
  The model takes that value for its own and replaces it with the limit that it remembered.
- If another package lowers the limit after this model, and this model's weights are released first,
  the model changes nothing.
  A package that puts back the limit that it found then sets 256 MiB, and the limit from before both is lost.
  It comes back only when the two release in the reverse order.
- If another package also holds the limit at 256 MiB,
  this model's release puts the earlier limit back while the other package still computes.

If your app needs one limit for its own MLX code,
set a limit under 256 MiB, which the model never changes,
or set your limit again when your own work starts.

#### Parity with Cloudy's code

`mise run test:parity` compares the port with tensors from `caramel.py` for four runs
and for two texts with four takes each.
The model's arithmetic is in bfloat16, where one unit in the last place is up to 0.8% of a value.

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

The first three stages have limits near one rounding step, because they start from Python's own values.
In a whole run, each patch is an input of the next, so a rounding difference grows:
later patches of the port and of Python differ as two takes of one text do.
For that reason, the whole run has limits on what a listener hears,
the length and the spectrum and level of the audio, and no limit on each patch.

The takes of the port are also other takes than Python's after their first patches.
For one of the two texts, the four takes had 28, 35, 30, and 34 patches,
where Python's had 28, 29, 30, and 42, and the port kept the second take where Python kept the first.
For the other text, both kept the fourth take.
The scoring and the mastering are in float64 on the CPU, so from the same input they give Python's values.
The tests in `CaramelSignalTests` compare the filters, the loudness meter, the scores, and the mastering
with values from SciPy 1.15.3, NumPy 2.2.6, and pyloudnorm 0.2.0, and they need no model files.
Python's `stream` has no gain, so the tests compare a stream with `mastersLoudness` set to `false`,
which is the audio before the package's gain.

A recognizer transcribed 10 sentences (144 words) from each implementation and voice,
with `hear --backend apple` on 2026-12-16.
With numerals and contractions counted as their words, the word error rate was
2.8 to 4.2% for the port and 2.1 to 4.9% for Cloudy's `stream`.
Most errors were the same words in both, such as "quit" for "quick".
On 2026-12-17, the same measurement of the port gave 2.1 to 6.2% for a stream,
1.4 to 5.6% for a file with one take, and 2.8 to 3.5% for a file with four takes.
These rates are 2 to 9 wrong words of 144, so the differences between them are within chance.

#### License

Caramel-2's code and weights are under the Apache License, Version 2.0.
An app built with the `MLX` trait contains this port of Caramel-2's code in compiled form.
Such an app distributes a work derived from that code, also when its users download the weights.
Include this package's complete [NOTICE](NOTICE) file and its [LICENSE](LICENSE) file,
which is the Apache License, Version 2.0, with the app, for example in its acknowledgments.
The NOTICE file has Caramel-2's attribution and the MIT license of pyloudnorm,
whose loudness meter the port contains; that license must go with every copy.
The model's `attribution` is the credit of the model only, for an app to show.
It does not replace the NOTICE file.

The package downloads the weights and doesn't contain them.
An app that bundles the weights or hosts a copy also distributes the weights,
and must include Caramel-2's `LICENSE` and `NOTICE` files with them.

### Custom models

Implement `SpeechSynthesisModel` for configuration
and `SpeechSynthesisExecutor` for each utterance.
The synthesizer validates text, markup, and options
and handles files, streams, and playback.
It calls `next()` on demand, so you can generate just the audio requested.
When synthesis stops, it releases the executor.
Free resources in the executor's deinitializer.
If your engine reports word timing, also implement `takeWordMarkers()`.
Give each word's time in seconds from the start of your audio;
the synthesizer converts times to output frames.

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

Your model receives each request unchanged, with option values already checked for range.
Ignore options that it can't apply, such as `rate` for a model with one speed.
Reject unknown voice identifiers, and a `language` it has no voice for when the request names no voice.
If callers can invoke `makeExecutor(for:)` directly, use `request.validate(for:)`.

`delivery` is `incremental` for streaming and playback,
or `whole` for files and single values.
Reserve modes requiring the entire utterance, such as choosing among takes,
for `whole`.
For text in pieces, the synthesizer creates one executor per sentence,
each with `incremental` delivery.

Report required files in `availability`
and return a request from `assetInstallationRequest()`.
Provide any credits in `attribution`.

## Limitations

- Text in pieces is spoken sentence by sentence.
  Each sentence is a separate run of the model, so intonation doesn't carry across sentences,
  and an abbreviation with a period can end a run early.
  Caramel-2 joins up to three sentences in a run when they are complete before the run starts.
- The `speak` command reads all of standard input before it starts.
- The package compiles for iOS but hasn't run there.
- Caramel-2 does not run on iOS or on an Intel Mac, and it is untested with less than 36 GB of memory.
  A stream or playback has one take of each run, with a slow automatic gain in place of the loudness mastering
  of a file, so the loudness of its runs can differ.
  The package's tests run it with MLX Swift 0.33.1 only.
- Tests use a controlled output for `speak`.
  Device changes on the default output are untested.
- Tests check format, duration, and whether the audio is silent.
  For Caramel-2, a recognizer also transcribed the speech.
  Nobody has checked sound quality by ear.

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
The Caramel-2 model is a port of Cloudy's code; see [NOTICE](NOTICE).
