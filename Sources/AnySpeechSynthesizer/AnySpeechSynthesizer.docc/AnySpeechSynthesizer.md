# ``AnySpeechSynthesizer``

Turn text into speech, with a choice of engine.

## Overview

Create a ``SpeechSynthesizer`` with a ``SpeechSynthesisModel``.
The default ``SystemSpeechSynthesisModel`` uses Apple's `AVSpeechSynthesizer` without a download.

```swift
let synthesizer = SpeechSynthesizer()
try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"))
```

Use ``SpeechSynthesizer/synthesize(_:voice:to:options:)-(SpeechText,_,_,_)`` for a file,
``SpeechSynthesizer/synthesize(_:voice:options:)-(SpeechText,_,_)`` for one value,
``SpeechSynthesizer/streamSynthesis(of:voice:options:)-(SpeechText,_,_)`` for audio as the model makes it,
or ``SpeechSynthesizer/speak(_:voice:options:)-(SpeechText,_,_)`` to play the speech.
Each method takes a `String` or a ``SpeechText``, which holds text with markup such as SSML.

Every model returns Float32 audio, which a ``SynthesizedAudio`` holds as arrays of samples.
Its ``SynthesizedAudio/makeBuffer()`` method returns an `AVAudioPCMBuffer` for `AVAudioEngine` or `AVAudioFile`.
The sample rate is the model's own unless ``SynthesisOptions/sampleRate`` names another,
and all the audio of one text has one sample rate and one channel count.

List a model's voices with ``SpeechSynthesizer/voices()``.
A ``SpeechSynthesizer/Voice`` has the same properties for every engine,
and a model selects a voice by its identifier.
To find the voices for a language, use ``SpeechSynthesizer/Voice/supports(_:)``.

``SynthesisOptions`` has the settings that more than one engine has.
The package applies the volume and the sample rate, so they work with every model.
A model applies the rate and the pitch.
An option or a markup that a model does not support is an error, not a silent change.

Install model files with the ``AssetInstallationRequest`` from
``SpeechSynthesizer/assetInstallationRequest()``.
Synthesis never downloads files.

### Engines

The engine interface is one protocol for three kinds of engine:
the system's, a model that runs downloaded weights on the device, and a hosted service.
The synthesizer pulls audio from a ``SpeechSynthesisExecutor``,
so an engine that makes audio on demand does no work that nobody waits for.
The system model is the only engine in the package now.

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

### Preparation and errors

- ``Availability``
- ``AssetInstallationRequest``
- ``SpeechSynthesisError``
