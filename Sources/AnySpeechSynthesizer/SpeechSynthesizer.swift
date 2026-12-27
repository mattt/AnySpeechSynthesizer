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
    /// The sample rate of a `wav` or `caf` file is from 8,000 through 192,000 Hz,
    /// and that of a `wav` file is a whole number.
    /// An `m4a` file has one of the rates of the AAC encoder:
    /// 8,000, 11,025, 12,000, 16,000, 22,050, 24,000, 32,000, 44,100, or 48,000 Hz.
    /// Another rate, from ``SynthesisOptions/sampleRate`` or from the model, is an error of the kind
    /// ``SpeechSynthesisError/Kind/unsupportedConfiguration``.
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
        // Check the request before the temporary file exists, so that a refused request creates nothing.
        let location = try checkFile(text, voice: voice, to: destination, options: options)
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

    /// Checks everything about a file and its request that is known before the model works.
    ///
    /// The `speak` command calls this method before it reads a text that can take a long time to arrive.
    ///
    /// - Returns: The location that the output replaces.
    @discardableResult
    package func checkFile(
        _ text: SpeechText,
        voice: Voice? = nil,
        to destination: URL,
        options: SynthesisOptions
    ) throws -> URL {
        let location = try AudioFile.destination(destination)
        try SpeechSynthesisRequest(text: text, voice: voice, options: options, delivery: .whole)
            .validate(for: model.capabilities)
        if let sampleRate = options.sampleRate { try AudioFile.checkSampleRate(sampleRate, for: location) }
        return location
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

    /// Speaks a plain text that arrives in pieces, such as the output of a language model,
    /// and returns the speech while the text still arrives.
    ///
    /// Each element of the sequence is the next part of the text, not all of the text so far.
    /// The elements can end anywhere, also inside a word:
    ///
    /// ```swift
    /// let (text, continuation) = AsyncStream.makeStream(of: String.self)
    /// Task {
    ///     for try await audio in synthesizer.streamSynthesis(of: text) {
    ///         enqueue(try audio.makeBuffer())
    ///     }
    /// }
    /// continuation.yield("The answer is for")
    /// continuation.yield("ty-two. Do you want")
    /// continuation.yield(" to know why?")
    /// continuation.finish()
    /// ```
    ///
    /// The synthesizer speaks the text sentence by sentence, in runs of the model with the same voice and options.
    /// A run is one sentence, with one exception: the Caramel-2 model joins sentences, as described below.
    /// A sentence is ready to speak when the text after it can no longer continue it, or when the text ends,
    /// because the last sentence so far can still grow.
    /// After a full stop, the first letter of the next sentence makes the sentence ready:
    /// in "It costs 3. 50", the number can still be part of the first sentence.
    /// After "!" or "?", the first character of the next sentence is enough, also a digit.
    /// A sentence that ends its line is ready when text arrives after the line; the newline alone is not enough.
    /// Text of more than 300 characters with no sentence that is ready is cut after its last whitespace
    /// in that length, or at 300 characters when it has no whitespace, and the part before the cut is ready at once.
    /// So the text that waits for the end of a sentence is never longer than that.
    /// Characters with very many code units, such as a letter with hundreds of combining marks,
    /// are also cut at 2,400 UTF-16 code units, between two characters.
    /// One character of more than 2,400 UTF-16 code units has no place for a cut: after the audio of the
    /// sentences before it, the stream throws an error of the kind ``SpeechSynthesisError/Kind/invalidText``.
    /// The sentences do not depend on where the elements end.
    ///
    /// The Caramel-2 model speaks up to three sentences, and up to 300 characters, in one run.
    /// A run can be longer to keep a pause tag or a control token whole.
    /// A cut at 300 characters is then not ready at once in one case:
    /// while the text so far ends with a control token or the start of one, the cut waits for the text after it.
    /// A run starts when one or more sentences are ready. It has the sentences that are ready then
    /// and follow each other in the text: it does not wait for further text to fill the run.
    /// The last sentence so far is not ready, so it does wait for the text after it or the end of the text.
    /// For this model, the stream also reads further elements while the model speaks a run,
    /// so the sentences that become ready during a run can share the next run.
    /// It stops reading when it has 600 UTF-16 code units or more after the text of the current run,
    /// and continues when a run takes text. An element is never cut, so it can hold one element above that amount.
    /// It does not keep empty elements, and after 8 of them, one after the other,
    /// it reads again only when a run needs text.
    /// The system model speaks one sentence in each run.
    /// A sentence with no letter and no digit, such as one emoji or a punctuation mark alone,
    /// is not spoken, because a model can have no audio for it. The speech continues with the next sentence.
    /// A sentence is what Foundation finds for the current locale,
    /// so an abbreviation with a period can end a run early.
    /// The text is plain: markup such as SSML cannot be cut safely.
    ///
    /// The stream is one speech: ``SynthesizedAudio/framePosition`` continues from one sentence to the next,
    /// all the pieces have one sample rate and channel count,
    /// and the range of a word marker is in all of the text, in the order in which it arrived.
    ///
    /// For a model that speaks one sentence in each run, the stream asks for the next element
    /// only when it has no complete sentence to speak.
    /// A task of the stream iterates the sequence, so the sequence's iterator does not run on the caller's actor.
    /// An error of the sequence ends the stream with that error, after the audio of the sentences
    /// that were ready before it, also when the stream read the error during a run.
    /// The last sentence before the error was not ready, so it is not spoken.
    /// Markup that the model does not accept, and an option with a value out of its range,
    /// are errors before the stream reads the sequence.
    /// That includes the custom options of the system model and of the Caramel-2 model.
    /// A model of your own checks its custom options when it makes its first executor,
    /// which is after the first sentence has arrived.
    /// A text with nothing to speak, which includes a text with no letter and no digit,
    /// is an error of the kind ``SpeechSynthesisError/Kind/invalidText``, when the sequence ends.
    /// A sentence with words for which the model returns no audio is an error of the kind
    /// ``SpeechSynthesisError/Kind/invalidResult``.
    /// To stop, stop iterating or cancel the task.
    /// A cancellation ends a wait for text at once, and it cancels the task that iterates the sequence.
    /// That task ends when the sequence's iterator returns or throws for the cancellation,
    /// as the iterators of `AsyncStream` and `URLSession` do.
    /// While a model makes audio, the stream ends when the model returns from its call:
    /// the Caramel-2 model checks for a cancellation after each patch of 160 ms.
    /// Each iteration of the stream iterates the sequence again,
    /// so iterate the stream once when the sequence can be read once.
    ///
    /// - Parameters:
    ///   - text: The parts of the text, in order.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - options: Options for every sentence, such as the rate and the volume.
    /// - Returns: A stream that reads the text and starts the model when you iterate it.
    public func streamSynthesis<Text: AsyncSequence & Sendable>(
        of text: Text,
        voice: Voice? = nil,
        options: SynthesisOptions = SynthesisOptions()
    ) -> SynthesisStream where Text.Element == String {
        SynthesisStream(
            model: model,
            source: .pieces(voice: voice, options: options) {
                var iterator = text.makeAsyncIterator()
                return { actor in try await iterator.next(isolation: actor) }
            }
        )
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
    /// A sample rate above 384,000 Hz is an error of the kind
    /// ``SpeechSynthesisError/Kind/unsupportedConfiguration``, after the model has made its first audio.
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

    /// Speaks a plain text that arrives in pieces through the default audio output,
    /// and returns when the speech has played.
    ///
    /// Playback starts when the first sentence is complete, while the rest of the text still arrives.
    /// See ``streamSynthesis(of:voice:options:)-(Text,_,_)`` for how the text is cut,
    /// and ``speak(_:voice:options:)-(SpeechText,_,_)`` for cancellation and the audio session.
    /// When the text arrives more slowly than it is spoken, the speech has silence between sentences.
    ///
    /// - Parameters:
    ///   - text: The parts of the text, in order.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - options: Options for every sentence, such as the rate and the volume.
    /// - Throws: A ``SpeechSynthesisError``, an error from the model or from the sequence, or `CancellationError`.
    nonisolated(nonsending) public func speak<Text: AsyncSequence & Sendable>(
        _ text: Text,
        voice: Voice? = nil,
        options: SynthesisOptions = SynthesisOptions()
    ) async throws where Text.Element == String {
        try await SpeechPlayer.play(
            streamSynthesis(of: text, voice: voice, options: options),
            through: EngineSpeechOutput()
        )
    }

    private func stream(
        _ text: SpeechText,
        voice: Voice?,
        options: SynthesisOptions,
        delivery: SpeechSynthesisRequest.Delivery
    ) -> SynthesisStream {
        SynthesisStream(
            model: model,
            source: .request(SpeechSynthesisRequest(text: text, voice: voice, options: options, delivery: delivery))
        )
    }
}
