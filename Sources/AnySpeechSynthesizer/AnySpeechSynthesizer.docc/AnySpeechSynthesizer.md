# ``AnySpeechSynthesizer``

Turn text into speech with your choice of engine.

## Overview

Create a ``SpeechSynthesizer`` with a ``SpeechSynthesisModel``.
The default ``SystemSpeechSynthesisModel`` uses Apple's `AVSpeechSynthesizer`
without a download.

```swift
let synthesizer = SpeechSynthesizer()
try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"))
```

- ``SpeechSynthesizer/synthesize(_:voice:to:options:)-(SpeechText,_,_,_)``
  writes a file.
- ``SpeechSynthesizer/synthesize(_:voice:options:)-(SpeechText,_,_)``
  returns one value.
- ``SpeechSynthesizer/streamSynthesis(of:voice:options:)-(SpeechText,_,_)``
  streams audio during synthesis.
- ``SpeechSynthesizer/speak(_:voice:options:)-(SpeechText,_,_)`` plays audio.

Pass a `String` for plain text or ``SpeechText`` for markup such as SSML.

``SynthesizedAudio`` stores each model's Float32 samples in arrays.
``SynthesizedAudio/makeBuffer()`` returns an `AVAudioPCMBuffer`
for `AVAudioEngine` or `AVAudioFile`.
Sample rate and channel count stay constant per utterance.
``SynthesisOptions/sampleRate`` overrides the model's sample rate.

``SpeechSynthesizer/streamSynthesis(of:voice:options:)-(Text,_,_)`` and
``SpeechSynthesizer/speak(_:voice:options:)-(Text,_,_)`` accept text in pieces,
such as the output of a language model, and speak each sentence when it is complete.

When a model reports word timing, ``SynthesizedAudio/wordMarkers`` gives each word's range in the text
and the frame where the word starts.
The value is `nil` for a model that reports none.

List voices with ``SpeechSynthesizer/voices()``.
Models share the same ``SpeechSynthesizer/Voice`` properties
and select voices by identifier.
Filter by language with ``SpeechSynthesizer/Voice/supports(_:)``.

With ``SynthesisOptions``, the synthesizer applies volume and sample rate.
Each model handles rate and pitch.
Models ignore options that they can't apply.
Unsupported markup and values out of range throw errors.

Install assets with the ``AssetInstallationRequest``
from ``SpeechSynthesizer/assetInstallationRequest()``.
Synthesis never downloads files.

### Engines

The system model is always included.
With the `MLX` package trait, `CaramelSpeechSynthesisModel` runs Caramel-2 on a Mac with Apple silicon,
after an app installs its files (2.4 GB).
It speaks a text in runs of up to three sentences.
A stream or playback gets one take of each run as the model makes it, with a gain that follows its loudness slowly.
A file gets the best of four takes of each run, with its loudness mastered, as in Caramel-2's own code.
The model protocol also supports hosted services.
The synthesizer pulls audio from a ``SpeechSynthesisExecutor``,
so the executor can generate just what you request.

## Topics

### Synthesis

- ``SpeechSynthesizer``
- ``SpeechText``
- ``SynthesisOptions``
- ``SynthesizedAudio``
- ``SynthesisStream``

### Models

- ``SystemSpeechSynthesisModel``

### Custom models

- ``SpeechSynthesisModel``
- ``SpeechSynthesisExecutor``
- ``SpeechSynthesisRequest``
- ``SpeechSynthesisCapabilities``
- ``CustomSynthesisOptions``
- ``AudioSamples``
- ``SpeechSynthesisWordMarker``

### Preparation and errors

- ``Availability``
- ``AssetInstallationRequest``
- ``SpeechSynthesisError``
