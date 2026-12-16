import AVFoundation
import Foundation

/// Turns text into speech, with a choice of engine.
///
/// Create a synthesizer with a model, which is the engine that does the work,
/// then ask for the speech as a file, one buffer, a stream of buffers, or playback:
///
/// ```swift
/// let synthesizer = SpeechSynthesizer()
/// try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"))
/// ```
///
/// Every method takes the same three things:
///
/// - **The text**, as a `String` or a ``SpeechText`` with markup.
/// - **A voice** from ``voices()``, or `nil` for the model's default voice.
/// - **Options**, such as the rate and the volume.
///
/// Every model gives audio with the same properties:
///
/// - The samples are deinterleaved Float32.
/// - The sample rate and the channel count are the model's own,
///   unless ``SynthesisOptions/sampleRate`` names a rate. All the audio of one text has one format.
/// - An empty text, an unknown voice, and unsupported markup are errors, and never silence.
///
/// A synthesizer is a value with no state.
/// You can use one synthesizer for many texts at the same time; each has its own executor.
public struct SpeechSynthesizer: Sendable {
    /// The engine that makes the speech.
    public let model: any SpeechSynthesisModel

    /// Creates a synthesizer.
    ///
    /// Creating a synthesizer does not load a model.
    ///
    /// - Parameter model: The engine to use.
    ///   The default is the system's speech synthesizer, which needs no download.
    public init(model: any SpeechSynthesisModel = SystemSpeechSynthesisModel()) {
        self.model = model
    }

    /// Whether the model is ready to synthesize speech.
    public var isAvailable: Bool { model.isAvailable }

    /// Returns a request that installs the model's assets,
    /// or `nil` when the model needs none or they are installed.
    ///
    /// Synthesis never downloads.
    /// For a model with assets, call this method first and install what it asks for:
    ///
    /// ```swift
    /// if let request = try await synthesizer.assetInstallationRequest() {
    ///     try await request.downloadAndInstall()
    /// }
    /// ```
    ///
    /// - Throws: An error when the model cannot run on this device.
    public func assetInstallationRequest() async throws -> AssetInstallationRequest? {
        try await model.assetInstallationRequest()
    }

    /// Returns the voices that the model can speak with.
    ///
    /// - Throws: An error when the model cannot list its voices.
    public func voices() async throws -> [Voice] {
        try await model.voices()
    }

    // MARK: - A file

    /// Speaks a text and writes the speech to an audio file.
    ///
    /// The destination's path extension selects the file type:
    /// `wav` and `caf` hold Float32 samples and so hold the speech exactly;
    /// `m4a` holds AAC, which is smaller and is not exact.
    /// A destination cannot be a directory.
    /// The synthesizer checks the destination and the text before the model does any work.
    ///
    /// The synthesizer writes the speech to a temporary file in the destination's directory.
    /// When all the audio is written, it moves the temporary file to the destination,
    /// which replaces an existing file there.
    /// If synthesis fails or is cancelled before that,
    /// the synthesizer removes the temporary file and leaves the destination as it was:
    /// an existing file keeps its content, and no new file appears.
    ///
    /// The model receives a request with the delivery ``SpeechSynthesisRequest/Delivery/whole``,
    /// so it can use a mode that is better and slower than the one for a stream.
    ///
    /// - Parameters:
    ///   - text: The text to speak.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - destination: The location for the speech.
    ///   - options: Options for this text, such as the rate and the volume.
    /// - Throws: A ``SpeechSynthesisError``, an error from the model, or `CancellationError`.
    public func synthesize(
        _ text: SpeechText,
        voice: Voice? = nil,
        to destination: URL,
        options: SynthesisOptions = SynthesisOptions()
    ) async throws {
        let location = try AudioFile.destination(destination)
        let stream = stream(text, voice: voice, options: options, delivery: .whole)
        var staged: StagedAudioFile?
        do {
            for try await audio in stream {
                if staged == nil {
                    staged = try StagedAudioFile(destination: location, format: audio.buffer.format)
                }
                try staged?.write(audio.buffer)
            }
            try Task.checkCancellation()
            try staged?.replaceDestination()
        } catch {
            staged?.discard()
            throw error
        }
    }

    /// Speaks a plain text and writes the speech to an audio file.
    ///
    /// See ``synthesize(_:voice:to:options:)-(SpeechText,_,_,_)`` for the file types
    /// and for what happens when synthesis fails.
    ///
    /// - Parameters:
    ///   - text: The plain text to speak.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - destination: The location for the speech.
    ///   - options: Options for this text, such as the rate and the volume.
    /// - Throws: A ``SpeechSynthesisError``, an error from the model, or `CancellationError`.
    public func synthesize(
        _ text: String,
        voice: Voice? = nil,
        to destination: URL,
        options: SynthesisOptions = SynthesisOptions()
    ) async throws {
        try await synthesize(SpeechText(text), voice: voice, to: destination, options: options)
    }

    // MARK: - One buffer

    /// Speaks a text and returns all of the speech in one buffer.
    ///
    /// Use this method for a short text.
    /// The buffer holds the whole speech in memory:
    /// a minute at 48 kHz is 11.5 MB.
    /// For a long text, write a file or read a stream.
    ///
    /// The model receives a request with the delivery ``SpeechSynthesisRequest/Delivery/whole``.
    ///
    /// - Parameters:
    ///   - text: The text to speak.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - options: Options for this text, such as the rate and the volume.
    /// - Returns: The speech, with a frame position of 0.
    /// - Throws: A ``SpeechSynthesisError``, an error from the model, or `CancellationError`.
    public func synthesize(
        _ text: SpeechText,
        voice: Voice? = nil,
        options: SynthesisOptions = SynthesisOptions()
    ) async throws -> SynthesizedAudio {
        var format: AVAudioFormat?
        var samples: AudioSamples?
        for try await audio in stream(text, voice: voice, options: options, delivery: .whole) {
            let piece = PCM.floatSamples(from: audio.buffer)
            format = audio.buffer.format
            if samples == nil {
                samples = piece
            } else {
                for channel in piece.channels.indices {
                    samples?.channels[channel] += piece.channels[channel]
                }
            }
        }
        try Task.checkCancellation()
        guard let format, let samples else {
            throw SpeechSynthesisError.invalidResult("The model returned no audio for the text.")
        }
        return SynthesizedAudio(owning: try PCM.buffer(from: samples, format: format), framePosition: 0)
    }

    /// Speaks a plain text and returns all of the speech in one buffer.
    ///
    /// - Parameters:
    ///   - text: The plain text to speak.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - options: Options for this text, such as the rate and the volume.
    /// - Returns: The speech, with a frame position of 0.
    /// - Throws: A ``SpeechSynthesisError``, an error from the model, or `CancellationError`.
    public func synthesize(
        _ text: String,
        voice: Voice? = nil,
        options: SynthesisOptions = SynthesisOptions()
    ) async throws -> SynthesizedAudio {
        try await synthesize(SpeechText(text), voice: voice, options: options)
    }

    // MARK: - A stream

    /// Speaks a text and returns the speech in pieces while the model makes it.
    ///
    /// Use this method to play or send the start of a long text before the model reaches its end:
    ///
    /// ```swift
    /// for try await audio in synthesizer.streamSynthesis(of: chapter) {
    ///     await player.scheduleBuffer(audio.buffer)
    /// }
    /// ```
    ///
    /// The method does no work and throws no error.
    /// The stream starts the model, and reports an error, when you iterate it.
    ///
    /// - Parameters:
    ///   - text: The text to speak.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - options: Options for this text, such as the rate and the volume.
    /// - Returns: A stream that starts the model when you iterate it.
    public func streamSynthesis(
        of text: SpeechText,
        voice: Voice? = nil,
        options: SynthesisOptions = SynthesisOptions()
    ) -> SynthesisStream {
        stream(text, voice: voice, options: options, delivery: .incremental)
    }

    /// Speaks a plain text and returns the speech in pieces while the model makes it.
    ///
    /// - Parameters:
    ///   - text: The plain text to speak.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - options: Options for this text, such as the rate and the volume.
    /// - Returns: A stream that starts the model when you iterate it.
    public func streamSynthesis(
        of text: String,
        voice: Voice? = nil,
        options: SynthesisOptions = SynthesisOptions()
    ) -> SynthesisStream {
        streamSynthesis(of: SpeechText(text), voice: voice, options: options)
    }

    // MARK: - Playback

    /// Speaks a text through the default audio output, and returns when the speech has played.
    ///
    /// The method plays the stream of ``streamSynthesis(of:voice:options:)-(SpeechText,_,_)``
    /// with an `AVAudioEngine`, so playback starts before the model is done,
    /// and it is the same for every model.
    /// To stop the speech, cancel the task; the method then throws `CancellationError`.
    ///
    /// On iOS, the method uses the app's audio session and does not configure or activate it.
    /// Set a category that plays audio, such as `playback`, before you call the method.
    ///
    /// For control of the playback, such as a pause or another output device,
    /// schedule the buffers of a stream on your own player.
    ///
    /// - Parameters:
    ///   - text: The text to speak.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - options: Options for this text, such as the rate and the volume.
    /// - Throws: A ``SpeechSynthesisError``, an error from the model, or `CancellationError`.
    nonisolated(nonsending) public func speak(
        _ text: SpeechText,
        voice: Voice? = nil,
        options: SynthesisOptions = SynthesisOptions()
    ) async throws {
        try await SpeechPlayer.play(streamSynthesis(of: text, voice: voice, options: options))
    }

    /// Speaks a plain text through the default audio output, and returns when the speech has played.
    ///
    /// See ``speak(_:voice:options:)-(SpeechText,_,_)`` for cancellation and the audio session.
    ///
    /// - Parameters:
    ///   - text: The plain text to speak.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - options: Options for this text, such as the rate and the volume.
    /// - Throws: A ``SpeechSynthesisError``, an error from the model, or `CancellationError`.
    nonisolated(nonsending) public func speak(
        _ text: String,
        voice: Voice? = nil,
        options: SynthesisOptions = SynthesisOptions()
    ) async throws {
        try await speak(SpeechText(text), voice: voice, options: options)
    }

    private func stream(
        _ text: SpeechText,
        voice: Voice?,
        options: SynthesisOptions,
        delivery: SpeechSynthesisRequest.Delivery
    ) -> SynthesisStream {
        SynthesisStream(
            model: model,
            request: SpeechSynthesisRequest(text: text, voice: voice, options: options, delivery: delivery)
        )
    }
}
