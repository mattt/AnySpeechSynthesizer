# AnySpeechSynthesizer

AnySpeechSynthesizer is a Swift package that turns text into speech,
with a choice of engine.

```swift
import AnySpeechSynthesizer
import Foundation

let synthesizer = SpeechSynthesizer()
try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"))
```

By default, `SpeechSynthesizer` uses Apple's `AVSpeechSynthesizer`,
which is part of the system and needs no download.
A model is the engine that makes the speech.
Each model conforms to one protocol, `SpeechSynthesisModel`,
so an app can change its engine without a change to the code that speaks.
The protocol is designed for three kinds of engine:
the system's, a model that runs downloaded weights on the device,
and a hosted service.
The system engine is the only one in the package now.

Every model returns Float32 audio,
as a file, one value, a stream of pieces, or playback.
An empty text, a voice that the model does not have, and unsupported markup are errors, and never silence.

AnySpeechSynthesizer is the counterpart of
[AnySpeechRecognizer](https://github.com/mattt/AnySpeechRecognizer),
which turns speech into text.

## Requirements

- Swift 6.3 or later, with Xcode 26.4 or later
- macOS 26 or later, or iOS 26 or later

## Installation

Add the package to your `Package.swift`.
The package has no released version yet, so name the branch.

```swift
.package(url: "https://github.com/mattt/AnySpeechSynthesizer", branch: "main")
```

The library has no dependencies.

## Usage

### Write a file

The path extension of the destination selects the file type.
Use `.wav` or `.caf` to keep the Float32 samples exactly,
or `.m4a` for a smaller, lossy AAC file.

```swift
let synthesizer = SpeechSynthesizer()
try await synthesizer.synthesize(chapter, to: URL(filePath: "chapter.m4a"))
```

Before the model does any work, the synthesizer checks the destination and the text,
and creates an empty temporary file next to the destination.
So a directory that does not exist, or that you cannot write to, is an error at once.
If synthesis fails or you cancel the task,
the synthesizer removes the temporary file and leaves the destination as it was.

For a short text, `synthesize(_:)` without a destination returns all of the speech in one value.

```swift
let audio = try await synthesizer.synthesize("Hello, world.")
print(audio.duration, audio.samples.sampleRate)
```

A `SynthesizedAudio` holds its samples as arrays, one for each channel, and it does not change.
For `AVAudioEngine` or `AVAudioFile`, `makeBuffer()` returns a new `AVAudioPCMBuffer` with a copy of the samples.

### Stream the speech

To play or send the start of a long text before the model reaches its end,
call `streamSynthesis(of:)`.

```swift
for try await audio in synthesizer.streamSynthesis(of: chapter) {
    enqueue(audio.makeBuffer())
}
```

Each `SynthesizedAudio` has its `samples` and its `framePosition` in the whole speech.
All the pieces of one stream have one sample rate and one channel count.
The stream does no work until you iterate it,
and it asks the model for audio only when you ask the stream.
To stop early, leave the loop or cancel the task.

### Play the speech

`speak` plays the stream through the default audio output
and returns when the speech has played.
Cancel the task to stop the speech.

```swift
try await synthesizer.speak("The build finished.")
```

If the audio output stops by itself before the speech has played,
such as when the output device changes,
`speak` throws an error of the kind `playbackInterrupted` and does not start again.

On iOS, `speak` uses your app's audio session and does not set its category.
Set a category that plays audio before you call it.
Starting the audio engine can activate the session.

For a pause, another output device, or your own mix,
schedule the buffers of a stream on your own player.
With `AVAudioPlayerNode`, call `scheduleBuffer(_:completionHandler:)` from a synchronous function.
The asynchronous form of that method returns after the buffer has played,
so a loop that awaits it leaves a gap between the pieces.

### Choose a voice

Each engine names its voices in its own way.
`voices()` returns a model's voices with the same properties for every engine:
an identifier, a name, languages, and where the model states them, a gender, a quality, and traits.

```swift
let voices = try await synthesizer.voices()
let british = voices.first { voice in
    voice.supports(Locale.Language(identifier: "en-GB")) && !voice.traits.contains(.novelty)
}
try await synthesizer.speak("Mind the gap.", voice: british)
```

`supports(_:)` compares the parts of a language, so a voice for `en-GB` supports `en`.
`Locale.Language` values are equal only when their identifiers are the same.

A model selects a voice by its identifier only.
When you know the identifier, create the voice directly.

```swift
let samantha = SpeechSynthesizer.Voice(id: "com.apple.voice.compact.en-US.Samantha")
try await synthesizer.speak("Hello.", voice: samantha)
```

Without a voice, a model uses its default voice for `SynthesisOptions.language`.
Without a language, the system model follows the user's language.
A voice that you pass and that the model does not have is an error of the kind `voiceNotFound`.

### Options

`SynthesisOptions` has the settings that more than one engine has.
Each is `nil` by default, which leaves the choice to the model.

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

The package applies `volume` and `sampleRate` itself, so they work with every model.
A model applies `rate` and `pitch`, and it states in `capabilities` whether it can.
An option that the model cannot apply is an error of the kind `unsupportedConfiguration`,
because a setting that is ignored is a wrong result that nobody sees.

Without `sampleRate`, the audio has the model's own rate,
which differs between models and between voices.

A setting that only one engine has goes in that model's custom options.

```swift
var options = SynthesisOptions()
options[custom: SystemSpeechSynthesisModel.self] = .init(pitchMultiplier: 1.5)
```

### Markup

Plain text needs no wrapper.
For text with markup, use `SpeechText`.

```swift
try await synthesizer.speak(.ssml("<speak>One <break time=\"500ms\"/> two.</speak>"))
```

A model lists the markup that it accepts in `capabilities.markup`.
The package defines `plain` and `ssml`,
and a model with its own syntax, such as tags for pauses, adds a value for it.
For markup that the model does not accept, synthesis throws an error of the kind `unsupportedMarkup`.
A model never speaks markup aloud, and it never removes markup without an error.

### Choose a model

Pass a model to `SpeechSynthesizer`, and install its assets before synthesis.
The system model needs no files, so its request is always `nil`.

```swift
let synthesizer = SpeechSynthesizer(model: SystemSpeechSynthesisModel())
if let request = try await synthesizer.assetInstallationRequest() {
    try await request.downloadAndInstall()
}
guard synthesizer.isAvailable else { return }
```

Synthesis never downloads.
A model without its files throws an error of the kind `missingAssets`.

### Errors

The package throws `SpeechSynthesisError`, which has a `kind`, a `message`, and an `underlyingError`.
Cancellation is `CancellationError`.
An error from your own model, from the file system, or from `AVAudioFile` arrives unchanged.

```swift
do {
    try await synthesizer.speak(text, voice: voice)
} catch let error as SpeechSynthesisError where error.kind == .voiceNotFound {
    print("Choose another voice: \(error.message)")
}
```

### Command-line tool

`speak` speaks a text aloud, or writes the speech to a file with `--output`.
Without a text argument, it reads the text from standard input.

```console
$ swift run speak "Hello, world."
$ swift run speak "Hello, world." --output hello.wav
$ swift run speak --voice com.apple.voice.compact.en-GB.Daniel --rate 1.2 < chapter.txt
$ swift run speak voices --language en
$ swift run speak status
$ swift run speak prepare
```

`status` reports whether the model can run, and `prepare` installs a model's assets.
A first argument that is the name of a subcommand selects that subcommand.
To speak such a word, name the subcommand: `swift run speak synthesize "status"`.
SIGINT and SIGTERM cancel the command, also while it waits for standard input.

Run `swift run speak synthesize --help` for the options of synthesis.
The command's name is provisional.

## Models

### System

`SystemSpeechSynthesisModel` uses `AVSpeechSynthesizer`.
The statements in this section are measurements on macOS 27.0.1 with an Apple M4 Max.
The package compiles for iOS, and nobody has run it there.

| | |
| --- | --- |
| Audio | Mono, at the voice's own sample rate: 22.05 kHz for most voices, 16 kHz for the Eloquence voices, such as Eddy |
| Speed | A text of 19 minutes took 12 seconds |
| Markup | Plain text and SSML |
| Rate | From 0.56 to 4 times the normal speed for voices such as Samantha; approximate for other voices |
| Pitch | From 0.5 to 2 times the normal pitch |

**Voices.** The list has the voices that are installed, which differ from one device to the next.
The user installs voices of a higher quality in the Accessibility settings; an app cannot install them.
A Personal Voice is in the list only after the user gives the app access,
which the app requests with `AVSpeechSynthesizer.requestPersonalVoiceAuthorization(completionHandler:)`.
The package's tests do not use a Personal Voice.
A voice's identifier is the identifier of its `AVSpeechSynthesisVoice`:

```swift
let voice = SpeechSynthesizer.Voice(AVSpeechSynthesisVoice(language: "en-GB")!)
let systemVoice = AVSpeechSynthesisVoice(identifier: voice.id)
```

**Rate.** `AVSpeechUtterance` has a rate from 0 through 1 whose meaning depends on the voice:
at 1, Samantha spoke 4.0 times as fast as normal, and Eddy 11.4 times.
The model converts `SynthesisOptions.rate` with a table that was measured for Samantha.
For an exact setting, set `rate` in the model's custom options, which is the utterance's own value.

**Volume.** The package applies the gain itself.
The utterance's own volume is not the same gain for every voice:
a value of 0.5 gave a gain of 0.25 with Samantha, 0.5 with Fred, and 0.16 with Eddy.

**SSML.** The system ignores an utterance's rate and pitch for SSML,
so `rate` and `pitch` with SSML are an error, also as custom options. Use the `<prosody>` element.
The system finds a voice that a `<voice>` element names by its identifier.
For a value that it does not find, such as the name Eddy, it speaks with another voice and reports no error;
the package cannot detect this.
A text that names two voices with different sample rates gives audio at the rate of the first voice;
the package resamples the rest.

**The main thread.** The system delivers audio on the main thread.
Synthesis does not complete while the main thread is blocked.

**Memory.** The system makes audio much faster than real time and does not wait for a reader.
The model holds the audio that you have not read yet,
which is 88 kB for each second of speech at 22.05 kHz.

**Cancellation.** `AVSpeechSynthesizer` has no way to stop a write.
When you cancel, the model releases the synthesizer, and the audio stops arriving.
A cancellation that the system reports is a `CancellationError` too, and never a short result.

### Custom models

Implement `SpeechSynthesisModel` for configuration and `SpeechSynthesisExecutor` for each text.
The synthesizer checks the text, the markup, and the options,
calls the executor's `next()` for each piece of audio,
applies the volume and the sample rate, and handles files, streams, and playback.

The synthesizer pulls the audio: it calls `next()` only when the caller wants more.
An executor that makes audio on demand does no work that nobody waits for.
To stop, the synthesizer releases the executor, so free the engine's resources in its deinitializer.

This model speaks every text as one second of a tone.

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

The synthesizer does not know a model's voices, so the model refuses a voice that it does not have.
A model whose `makeExecutor(for:)` other code can call checks the request with `request.validate(for:)`.

A request has a `delivery`: `incremental` for a stream or playback, and `whole` for a file or one value.
A model with a mode that needs the whole utterance, such as a choice among several takes,
uses that mode only when the delivery is `whole`.

A model that needs files reports them in `availability`
and returns an installation request from `assetInstallationRequest()`.
A model that has an attribution to show returns it from `attribution`.

## Limitations

- The system model is the only engine.
  Models that run with [MLX](https://github.com/ml-explore/mlx-swift) and a model for hosted services are planned.
- The package hasn't been run on iOS, and the measurements of the system model are from macOS 27 only.
- `speak` has tests with an output that the tests control.
  Nobody has tested what the default output does when the output device changes.
- Nobody has checked the sound of the output by ear.
  The tests check the format, the length, and that the speech is not silent.
- The package does not report the timing of words.
- The text must be whole before synthesis starts.
  The package does not take a stream of text, such as the output of a language model.
- The file method writes Float32 samples to `.wav` and `.caf` files, and not 16-bit integers.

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
