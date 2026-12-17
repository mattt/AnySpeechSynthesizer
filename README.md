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
It's the only engine included.
Switch engines by passing another `SpeechSynthesisModel` to `SpeechSynthesizer`.
Synthesis calls stay the same.

[AnySpeechRecognizer](https://github.com/mattt/AnySpeechRecognizer)
turns speech into text.

## Requirements

- Swift 6.3 or later, with Xcode 26.4 or later
- macOS 26 or later, or iOS 26 or later

## Installation

Until the first release, specify a branch in your `Package.swift`.

```swift
.package(url: "https://github.com/mattt/AnySpeechSynthesizer", branch: "main")
```

The library has no dependencies.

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
The synthesizer speaks one sentence at a time, with the same voice and options.
It starts a sentence when the next one's first letter arrives or the text ends,
and cuts sentences longer than 300 characters at a space.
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
Models can supplement `plain` and `ssml` with custom syntax, such as pause tags.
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
$ swift run speak voices --language en
$ swift run speak status
$ swift run speak prepare
```

`status` checks availability and `prepare` installs assets.
If the first argument names a subcommand, `speak` runs it.
To say the name, use `swift run speak synthesize "status"`.
SIGINT and SIGTERM cancel even while `speak` waits for standard input.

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
- The `speak` command reads all of standard input before it starts.
- The package compiles for iOS but hasn't run there.
- Tests use a controlled output for `speak`.
  Device changes on the default output are untested.
- Tests check format, duration, and whether the audio is silent.
  Nobody has checked sound quality by ear.

[MLX](https://github.com/ml-explore/mlx-swift) models that run downloaded weights
on the device and a model for hosted services are planned.

## Development

The [mise](https://mise.jdx.dev/) tasks use Swift from the selected Xcode.

| Task | Description |
| --- | --- |
| `mise run setup` | Resolve package dependencies. |
| `mise run build` | Build the library and the `speak` command. |
| `mise run build:ios` | Compile the library for iOS. |
| `mise run test` | Run the tests, which use the system's voices and need no download, network, or audio file. |
| `mise run lint` | Check the formatting of the Swift sources. |
| `mise run format` | Format the Swift sources in place. |

## License

AnySpeechSynthesizer is available under the [Apache License, Version 2.0](LICENSE).
