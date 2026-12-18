# ``AnySpeechSynthesizer``

Turn text into speech.

## Overview

Create a ``SpeechSynthesizer`` with a ``SpeechSynthesisModel``.
The default ``SystemSpeechSynthesisModel`` uses Apple's built-in
`AVSpeechSynthesizer` without a download.

```swift
let synthesizer = SpeechSynthesizer()
try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"))
```

- ``SpeechSynthesizer/synthesize(_:voice:to:options:)-(SpeechText,_,_,_)``
  writes a file.
- ``SpeechSynthesizer/synthesize(_:voice:options:)-(SpeechText,_,_)``
  returns one value.
- ``SpeechSynthesizer/streamSynthesis(of:voice:options:)-(SpeechText,_,_)``
  streams audio.
- ``SpeechSynthesizer/speak(_:voice:options:)-(SpeechText,_,_)`` plays audio.

Use `String` for plain text or ``SpeechText`` for markup like SSML.

``SynthesizedAudio`` stores Float32 samples in arrays.
``SynthesizedAudio/makeBuffer()`` returns an `AVAudioPCMBuffer`
for `AVAudioEngine` or `AVAudioFile`.
Sample rate and channel count stay constant per utterance.
``SynthesisOptions/sampleRate`` overrides the model's default.

``SpeechSynthesizer/streamSynthesis(of:voice:options:)-(Text,_,_)`` and
``SpeechSynthesizer/speak(_:voice:options:)-(Text,_,_)``
speak incoming text, including language model output, as sentences finish.

``SynthesizedAudio/wordMarkers`` gives each word's text range and start frame,
or `nil` without timing.

``SpeechSynthesizer/voices()`` lists ``SpeechSynthesizer/Voice`` values.
Filter by language with ``SpeechSynthesizer/Voice/supports(_:)``
and select by identifier.

With ``SynthesisOptions``, the synthesizer applies volume and sample rate.
Models handle rate and pitch and ignore unsupported options.
Unsupported markup and out-of-range values throw errors.

Install assets with the ``AssetInstallationRequest``
from ``SpeechSynthesizer/assetInstallationRequest()``.
Synthesis never downloads files.

### Engines

The `MLX` trait adds `CaramelSpeechSynthesisModel` for Macs with Apple silicon.
Caramel-2 (2.4 GB) speaks up to three sentences per run.
Streams and playback use one take with gradual gain adjustments.
Files use the best of four takes with Caramel-2's loudness mastering.

Custom models, including hosted services,
supply audio on demand through a ``SpeechSynthesisExecutor``.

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
