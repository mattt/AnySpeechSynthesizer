import AVFoundation
import Foundation

/// Turns text into speech, with a choice of engine.
///
/// Create a synthesizer with a model, which is the engine that does the work,
/// then ask for the speech as a file, one value, a stream of pieces, or playback:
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
/// - The samples are Float32, with one array for each channel.
/// - The sample rate and the channel count are the model's own,
///   unless ``SynthesisOptions/sampleRate`` names a rate. All the audio of one text has one format.
/// - An empty text, a voice that the model does not have, and unsupported markup are errors, and never silence.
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
    /// `wav` holds 16-bit integers, which most programs read;
    /// `caf` holds Float32 samples and so holds the speech exactly;
    /// `m4a` holds AAC, which is smaller and is not exact.
    /// A destination cannot be a directory.
    /// A destination that is a symbolic link must have the extension of the file that it names.
    ///
    /// Before the model does any work, the synthesizer checks the destination and the text,
    /// and creates an empty temporary file in the destination's directory.
    /// A directory that does not exist, or that cannot be written to, is an error at that point.
    /// The synthesizer writes the speech to the temporary file.
    /// It checks for cancellation the last time after it closes that file, immediately before the move.
    /// A cancellation after that check does not prevent the replacement of the destination.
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
    /// - Throws: A ``SpeechSynthesisError``, an error from the model, `CancellationError`,
    ///   or an error from the file system or `AVAudioFile`, which the synthesizer does not change.
    public func synthesize(
        _ text: SpeechText,
        voice: Voice? = nil,
        to destination: URL,
        options: SynthesisOptions = SynthesisOptions()
    ) async throws {
        let location = try AudioFile.destination(destination)
        // Check the request before the temporary file exists, so that a refused request creates nothing.
        try SpeechSynthesisRequest(text: text, voice: voice, options: options, delivery: .whole)
            .validate(for: model.capabilities)
        try Task.checkCancellation()
        var staged = try StagedAudioFile(destination: location)
        do {
            for try await audio in stream(text, voice: voice, options: options, delivery: .whole) {
                try staged.write(audio.makeBuffer())
            }
            try Task.checkCancellation()
            try staged.replaceDestination()
        } catch {
            staged.discard()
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

    /// Speaks a text and returns all of the speech in one value.
    ///
    /// Use this method for a short text.
    /// The value holds the whole speech in memory:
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
        var samples: AudioSamples?
        var wordMarkers: [SynthesizedAudio.WordMarker]?
        for try await audio in stream(text, voice: voice, options: options, delivery: .whole) {
            if let new = audio.wordMarkers { wordMarkers = (wordMarkers ?? []) + new }
            if samples == nil {
                samples = audio.samples
            } else {
                samples?.append(audio.samples)
            }
        }
        try Task.checkCancellation()
        guard let samples else {
            throw SpeechSynthesisError.invalidResult("The model returned no audio for the text.")
        }
        return SynthesizedAudio(samples: samples, framePosition: 0, wordMarkers: wordMarkers)
    }

    /// Speaks a plain text and returns all of the speech in one value.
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
    ///     enqueue(try audio.makeBuffer())
    /// }
    /// ```
    ///
    /// To play the pieces on an `AVAudioPlayerNode`, schedule each buffer and do not wait for it:
    /// call `scheduleBuffer(_:completionHandler:)` from a synchronous function.
    /// The asynchronous form of that method returns only when the player has consumed the buffer,
    /// so a loop that awaits it schedules each piece too late and can leave gaps.
    ///
    /// Connect an `AVAudioPlayerNode` with the format of the first buffer, or set
    /// ``SynthesisOptions/sampleRate`` so that you know the format before the stream starts.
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
    /// When the audio output stops by itself before the speech has played,
    /// such as when the output device changes, the method stops and throws an error of the kind
    /// ``SpeechSynthesisError/Kind/playbackInterrupted``. It does not start the speech again.
    ///
    /// On iOS, the method uses the app's audio session and does not set its category.
    /// Set a category that plays audio, such as `playback`, before you call the method.
    /// Starting the audio engine can activate the session.
    /// An interruption of the session, such as a telephone call, ends the method with the same error.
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
        try await SpeechPlayer.play(
            streamSynthesis(of: text, voice: voice, options: options),
            through: EngineSpeechOutput()
        )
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
