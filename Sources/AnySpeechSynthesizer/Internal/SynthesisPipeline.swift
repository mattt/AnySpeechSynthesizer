import AVFoundation

/// The speech of one text: the checks, the executors, and the conversion of their audio.
///
/// A text that the caller gives whole has one executor.
/// A text that arrives in pieces has one executor for each segment of a ``SentenceSplitter``, one after the other,
/// or for a ``SentenceJoiningModel`` one executor for the segments that wait together.
/// All the executors share one timeline, so the positions of the frames and of the word markers
/// continue from one segment to the next. The executors of a ``StreamStateModel`` also share a state.
///
/// The pipeline applies the options that are the package's work,
/// which are the volume and the sample rate, and counts the frames.
/// It gives every piece of a run one sample rate:
/// the rate of ``SynthesisOptions/sampleRate``, or the rate of the executor's first piece.
/// A piece at another rate is resampled, so a run whose engine changes its rate keeps one format.
/// A model that speaks several sentences in one run, when they wait together in a text that arrives in pieces.
///
/// The pipeline gives such a model the complete sentences that it has, joined, up to the model's limit.
/// It does not wait for a sentence that has not arrived.
/// For such a model, the pipeline reads further text while the model speaks a run,
/// so that the sentences that arrive during the run can join the next one.
protocol SentenceJoiningModel {
    /// The most sentences of one run.
    var maximumSentencesPerRun: Int { get }
}

/// A model whose executors of one stream share a state.
///
/// A text that arrives in pieces has several executors, one after the other, and their audio is one stream.
/// A model that processes its audio with a memory, such as a limiter, keeps that memory in the state,
/// so that the audio does not change where one executor follows another.
/// The pipeline makes one state for each stream, when the stream's first executor is needed,
/// and gives it to every executor of that stream.
protocol StreamStateModel {
    /// Makes the state of one stream.
    func makeStreamState() -> any Sendable

    /// Makes an executor that reads and changes the state of its stream.
    ///
    /// - Parameters:
    ///   - request: The text, the voice, and the options of the run.
    ///   - streamState: The value that ``makeStreamState()`` returned for the stream.
    func makeExecutor(
        for request: SpeechSynthesisRequest,
        streamState: any Sendable
    ) async throws -> any SpeechSynthesisExecutor
}

/// A model whose text can have strings that one run must have whole, such as control tokens.
///
/// The splitter keeps each control token or cue in one segment of a text that arrives in pieces.
protocol WholeStringModel {
    /// The strings in plain text. They have no whitespace, and no two of them can overlap in a text.
    var wholeStrings: [String] { get }

    /// Whether a bracketed cue can contain spaces and sentence punctuation.
    var keepsBracketedCues: Bool { get }
}

extension WholeStringModel {
    var wholeStrings: [String] { [] }
    var keepsBracketedCues: Bool { false }

    func makeSentenceSplitter() -> SentenceSplitter {
        SentenceSplitter(wholeStrings: wholeStrings, keepsBracketedCues: keepsBracketedCues)
    }
}

/// A model that can check the settings of a request before it has the text.
///
/// A text that arrives in pieces can stay open with no element, so the pipeline asks such a model
/// for the errors of the voice and the options before it reads the text.
protocol SettingsCheckingModel {
    /// Checks the parts of a request that do not depend on its text,
    /// with the errors that the model's `makeExecutor(for:)` throws for them.
    ///
    /// - Parameter request: A request whose text has the markup of the text to come, and any string.
    func checkSettings(of request: SpeechSynthesisRequest) throws
}

struct SynthesisPipeline {
    /// Returns the next piece of a text, or `nil` after the last piece.
    typealias TextReader = (isolated (any Actor)?) async throws -> String?

    /// The text of a stream of speech.
    enum Source: Sendable {
        /// A text that the caller gave whole.
        case request(SpeechSynthesisRequest)
        /// A plain text that arrives in pieces. Each iteration of the stream makes a new reader.
        case pieces(
            voice: SpeechSynthesizer.Voice?,
            options: SynthesisOptions,
            makeReader: @Sendable () -> TextReader
        )
    }

    let model: any SpeechSynthesisModel
    /// The voice, the options, and the delivery of every executor's request.
    private let template: SpeechSynthesisRequest

    /// The texts that wait for an executor, with their offsets in the whole text in UTF-16 code units.
    private var segments: [(text: SpeechText, offset: Int)] = []
    /// Makes the reader of a text that arrives in pieces, until the first call for a piece of speech.
    private var makeReader: (@Sendable () -> TextReader)?
    /// The task that reads a text that arrives in pieces, until the pipeline has the end of the text.
    private var readAhead: TextReadAhead?
    /// The error of the text, which the pipeline throws after the speech of the sentences before it.
    private var textError: (any Error)?
    private var splitter = SentenceSplitter()
    /// Whether the text had a segment to speak.
    private var hasText = false

    private var executor: (any SpeechSynthesisExecutor)?
    /// The state that the executors of a ``StreamStateModel`` share, from the first executor on.
    private var streamState: (any Sendable)?
    private var isFinished = false
    /// Whether the executor has returned its last piece.
    private var inputIsEnded = false
    /// The sample rate and channel count of every piece that the run returns.
    private var output: (sampleRate: Double, channelCount: Int)?
    /// The conversion of the executor's pieces to the output's rate.
    private var timeline: TimelineResampler?
    private var position: AVAudioFramePosition = 0
    /// The duration of the audio that the executors have returned, in seconds.
    private var inputDuration = 0.0
    /// The duration of the audio before the current executor's, in seconds.
    private var executorStart = 0.0
    /// The offset of the current executor's text in the whole text, in UTF-16 code units.
    private var textOffset = 0
    /// The length of the current executor's text, in UTF-16 code units.
    private var textLength = 0
    /// Whether an executor has given word markers.
    private var givesMarkers = false
    /// Whether the current executor can give its first word markers later.
    private var mayGiveMarkers = false
    /// The markers that are not in a returned piece yet, with their times in the whole speech.
    private var markers: [SpeechSynthesisWordMarker] = []
    /// The newest audio of the executor, which waits for the markers that the next call can report.
    /// The pipeline converts it after that call, so each piece of its audio has those markers.
    /// A run without markers, of an executor that cannot give them later, holds no audio.
    private var heldInput: AudioSamples?
    /// The newest piece of an executor that has ended, which waits to learn whether it is the last.
    private var held: SynthesizedAudio?
    /// Whether the current executor has ended, and the pieces of its audio are still to return.
    private var runIsEnding = false
    /// The number of frames that the current executor has returned.
    private var runFrameCount = 0
    /// The error of an executor, which the pipeline throws after the audio from before the error.
    private var runError: (any Error)?

    init(model: any SpeechSynthesisModel, source: Source) {
        self.model = model
        switch source {
        case .request(let request):
            template = request
            segments = [(request.text, 0)]
        case .pieces(let voice, let options, let makeReader):
            template = SpeechSynthesisRequest(
                text: SpeechText(""),
                voice: voice,
                options: options,
                delivery: .incremental
            )
            self.makeReader = makeReader
            if let model = model as? any WholeStringModel { splitter = model.makeSentenceSplitter() }
        }
    }

    /// The UTF-16 code units of text that the pipeline reads before it needs them, for a model that joins
    /// sentences: the most characters of two runs. The next run can then have its full length,
    /// with the first letter of the sentence after it, which completes its last sentence.
    static let readAheadLimit = 2 * SentenceSplitter.maximumLength

    /// The most sentences of one run: 1, or the limit of a ``SentenceJoiningModel``.
    private var maximumSentencesPerRun: Int {
        max((model as? any SentenceJoiningModel)?.maximumSentencesPerRun ?? 1, 1)
    }

    /// Returns the next text for an executor, or `nil` when the text has ended.
    ///
    /// The text is of the sentences that are complete in the text that has arrived.
    /// The function waits for text only when no sentence is complete.
    private mutating func nextSegment(
        isolation actor: isolated (any Actor)?
    ) async throws -> (text: SpeechText, offset: Int)? {
        if let makeReader {
            // The markup and the options are known before the text, and the text can stay open with no element.
            // So a request that the model refuses fails here, before the reader asks the text for anything.
            try template.validateMarkupAndOptions(for: model.capabilities)
            try (model as? any SettingsCheckingModel)?.checkSettings(of: template)
            // Only a model that joins sentences has a use for text that arrives during a run.
            readAhead = TextReadAhead(
                limit: maximumSentencesPerRun > 1 ? Self.readAheadLimit : 0,
                makeReader: makeReader
            )
            self.makeReader = nil
        }
        while true {
            if let readAhead {
                let (elements, end) = readAhead.take()
                var new = elements.flatMap { splitter.add($0) }
                switch end {
                case .finished:
                    new += splitter.finish()
                    self.readAhead = nil
                case .failed(let error):
                    // The sentence that the error cut is not spoken.
                    textError = error
                    self.readAhead = nil
                case nil:
                    break
                }
                if let failure = splitter.failure {
                    // The sentences before the character that the splitter cannot cut are spoken.
                    textError = failure
                    readAhead.cancel()
                    self.readAhead = nil
                }
                segments += new.map { (SpeechText($0.text), $0.offset) }
            }
            if !segments.isEmpty {
                let segment = takeSegment()
                readAhead?.didTake(upTo: segment.offset + segment.text.string.utf16.count)
                return segment
            }
            if let textError { throw textError }
            guard let readAhead else { return nil }
            try await readAhead.wait()
            // The wait can end after the task was cancelled.
            try Task.checkCancellation()
        }
    }

    /// Removes and returns the text of the next run from the segments that wait.
    ///
    /// The text is one segment, or for a ``SentenceJoiningModel`` the first segments, joined, while they are
    /// no more than the model's limit, have no more characters together than the splitter's limit for one,
    /// and follow each other in the text.
    /// A segment after a sentence that is not spoken starts a run,
    /// so the text of a run is one range of the whole text, and a word marker's range in it has one place.
    /// Only the segments that the splitter has returned can join: the run does not wait for more text.
    private mutating func takeSegment() -> (text: SpeechText, offset: Int) {
        let first = segments.removeFirst()
        let limit = maximumSentencesPerRun
        var text = first.text.string
        var count = 1
        while count < limit, let next = segments.first,
            first.offset + text.utf16.count == next.offset,
            text.count + next.text.string.count <= SentenceSplitter.maximumLength
        {
            text += next.text.string
            count += 1
            segments.removeFirst()
        }
        return count == 1 ? first : (SpeechText(text), first.offset)
    }

    /// Returns the next piece of speech, or `nil` after the last.
    mutating func next(isolation actor: isolated (any Actor)?) async throws -> SynthesizedAudio? {
        guard !isFinished else { return nil }
        do {
            while true {
                try Task.checkCancellation()
                if let samples = try timeline?.pull() {
                    if let audio = emit(samples) { return audio }
                    continue
                }
                if runIsEnding {
                    // Every frame of the executor's audio is counted now, so its last markers have a piece.
                    if let last = held {
                        held = nil
                        return release(last, isLast: true)
                    }
                    runIsEnding = false
                    // The next executor says for itself whether it gives markers.
                    givesMarkers = false
                    mayGiveMarkers = false
                    markers = []
                    if let runError { throw runError }
                    continue
                }
                if inputIsEnded {
                    finish()
                    return nil
                }
                guard let executor else {
                    guard let segment = try await nextSegment(isolation: actor) else {
                        guard hasText else { throw SpeechSynthesisError.invalidText("The text is empty.") }
                        inputIsEnded = true
                        timeline?.finishInput()
                        continue
                    }
                    var request = template
                    request.text = segment.text
                    try request.validate(for: model.capabilities)
                    hasText = true
                    textOffset = segment.offset
                    textLength = segment.text.string.utf16.count
                    executorStart = inputDuration
                    runFrameCount = 0
                    if let model = model as? any StreamStateModel {
                        let state = streamState ?? model.makeStreamState()
                        streamState = state
                        self.executor = try await model.makeExecutor(for: request, streamState: state)
                    } else {
                        self.executor = try await model.makeExecutor(for: request)
                    }
                    mayGiveMarkers = self.executor?.mayReportWordMarkers ?? false
                    continue
                }
                let samples: AudioSamples?
                do {
                    samples = try await executor.next()
                } catch {
                    guard !(error is CancellationError), !Task.isCancelled else { throw error }
                    // The audio from before the error is valid. Return all of it, then throw the error.
                    self.executor = nil
                    runError = error
                    try feedHeldInput()
                    try timeline?.finishRun()
                    runIsEnding = true
                    continue
                }
                // An executor can return from a long call after the task was cancelled.
                try Task.checkCancellation()
                if let new = executor.takeWordMarkers() {
                    givesMarkers = true
                    for marker in new {
                        let range = marker.textRange
                        // A marker from a model can have any values. Refuse those that have no place.
                        guard range.lowerBound >= 0, range.upperBound <= textLength, marker.time.isFinite else {
                            throw SpeechSynthesisError.invalidResult(
                                "The model returned a word marker with the range \(range) and the time "
                                    + "\(marker.time) for a text of \(textLength) UTF-16 code units."
                            )
                        }
                        markers.append(
                            SpeechSynthesisWordMarker(
                                textRange: range.lowerBound + textOffset ..< range.upperBound + textOffset,
                                time: executorStart + max(marker.time, 0)
                            )
                        )
                    }
                }
                guard var samples else {
                    // Release the executor now, so that the engine frees its resources.
                    self.executor = nil
                    guard runFrameCount > 0 else {
                        throw SpeechSynthesisError.invalidResult("The model returned no audio for the text.")
                    }
                    // The next segment can arrive much later, so the audio of this one does not wait for it:
                    // the converter returns the frames that it keeps for the input that follows.
                    try feedHeldInput()
                    try timeline?.finishRun()
                    runIsEnding = true
                    continue
                }
                try check(samples)
                // This call has reported the markers of the audio before it, also when it returns no frames.
                try feedHeldInput()
                guard samples.frameCount > 0 else { continue }
                if let volume = template.options.volume, volume != 1 {
                    samples.scale(by: Float(volume))
                }
                inputDuration += Double(samples.frameCount) / samples.sampleRate
                runFrameCount += samples.frameCount
                if givesMarkers || mayGiveMarkers {
                    heldInput = samples
                } else {
                    try timeline?.feed(samples)
                }
            }
        } catch {
            // A failure is the end of the run.
            finish()
            // A cancelled task gets `CancellationError`, whatever a reader or an executor throws for it.
            if Task.isCancelled { throw CancellationError() }
            throw error
        }
    }

    /// Releases the executor, which stops an engine that is still working.
    private mutating func finish() {
        isFinished = true
        executor = nil
        heldInput = nil
        readAhead?.cancel()
        readAhead = nil
        makeReader = nil
        timeline = nil
    }

    /// Gives the converter the audio that waited for the markers of the next call.
    private mutating func feedHeldInput() throws {
        guard let samples = heldInput else { return }
        heldInput = nil
        try timeline?.feed(samples)
    }

    /// Wraps samples in the output's format at the stream's position, and returns the piece that is ready.
    ///
    /// The executor has reported the markers of the audio that the converter has, so a piece has its markers.
    /// After the end of an executor with markers, the function returns the piece before this one,
    /// because the last piece also gets the markers after the end of the audio.
    private mutating func emit(_ samples: AudioSamples) -> SynthesizedAudio? {
        let audio = SynthesizedAudio(samples: samples, framePosition: position)
        position += AVAudioFramePosition(samples.frameCount)
        guard givesMarkers || mayGiveMarkers else { return audio }
        guard runIsEnding else { return release(audio, isLast: false) }
        defer { held = audio }
        return held.map { release($0, isLast: false) }
    }

    /// Adds the markers of a piece to it: those before the end of the piece,
    /// or all of them for the last piece of an executor.
    ///
    /// A marker's time is in seconds of the engine's audio, so the frame is correct at any output rate.
    /// A marker after the last frame of the last piece gets that frame,
    /// so every marker is in the audio that the stream has returned.
    private mutating func release(_ audio: SynthesizedAudio, isLast: Bool) -> SynthesizedAudio {
        // A piece that waited for markers that did not come has none.
        guard givesMarkers else { return audio }
        let end = audio.framePosition + AVAudioFramePosition(audio.samples.frameCount)
        let rate = audio.samples.sampleRate
        var taken: [SynthesizedAudio.WordMarker] = []
        var kept: [SpeechSynthesisWordMarker] = []
        for marker in markers {
            // A time that is finite can still be too large for a frame position.
            var frame = AVAudioFramePosition(exactly: (marker.time * rate).rounded()) ?? .max
            if isLast { frame = min(frame, end - 1) }
            if frame < end {
                taken.append(SynthesizedAudio.WordMarker(textRange: marker.textRange, framePosition: frame))
            } else {
                kept.append(marker)
            }
        }
        markers = kept
        return SynthesizedAudio(samples: audio.samples, framePosition: audio.framePosition, wordMarkers: taken)
    }

    /// Checks a piece from the executor, and sets the output's format from the first piece.
    private mutating func check(_ samples: AudioSamples) throws {
        // The format's initializer checks the rate and the channel count that the model gave.
        _ = try PCM.floatFormat(
            sampleRate: samples.sampleRate,
            channelCount: samples.channelCount,
            kind: .invalidResult
        )
        if let output {
            guard output.channelCount == samples.channelCount else {
                throw SpeechSynthesisError.invalidResult(
                    "The model changed its audio from \(output.channelCount) channels "
                        + "to \(samples.channelCount) channels during one run."
                )
            }
        } else {
            let sampleRate = template.options.sampleRate ?? samples.sampleRate
            // The format's initializer checks the rate of the option too.
            _ = try PCM.floatFormat(
                sampleRate: sampleRate,
                channelCount: samples.channelCount,
                kind: .unsupportedConfiguration
            )
            output = (sampleRate, samples.channelCount)
            timeline = TimelineResampler(outputRate: sampleRate, channelCount: samples.channelCount)
        }
    }
}

extension SpeechSynthesisRequest {
    /// Checks the parts of the request that do not depend on a model's voices.
    ///
    /// The synthesizer calls this method before it asks a model for an executor,
    /// so a refused request costs nothing.
    /// A model whose `makeExecutor(for:)` can be called directly calls it too,
    /// as ``SystemSpeechSynthesisModel`` does.
    ///
    /// The method checks that:
    ///
    /// - the model accepts the markup of the text;
    /// - the text has a character that is not whitespace;
    /// - ``SynthesisOptions/rate`` and ``SynthesisOptions/pitch`` are finite and greater than 0;
    /// - ``SynthesisOptions/volume`` is from 0 through 1;
    /// - ``SynthesisOptions/sampleRate`` is from 1 through 16,777,216 Hz.
    ///
    /// A rate or a pitch that the model does not apply passes the check: the model ignores it.
    /// A model can also refuse a request that passes, such as one with a voice that it does not have.
    ///
    /// - Parameter capabilities: The capabilities of the model that receives the request.
    /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/unsupportedMarkup``,
    ///   ``SpeechSynthesisError/Kind/invalidText``, or ``SpeechSynthesisError/Kind/unsupportedConfiguration``.
    public func validate(for capabilities: SpeechSynthesisCapabilities) throws {
        try validateMarkup(for: capabilities)
        guard text.string.contains(where: { !$0.isWhitespace }) else {
            throw SpeechSynthesisError.invalidText("The text is empty.")
        }
        try validateOptions(for: capabilities)
    }

    /// Checks the parts of the request that do not depend on the string of the text:
    /// the markup and the options, as ``validate(for:)`` checks them.
    ///
    /// The pipeline calls this method for a text that arrives in pieces, before it reads the text.
    func validateMarkupAndOptions(for capabilities: SpeechSynthesisCapabilities) throws {
        try validateMarkup(for: capabilities)
        try validateOptions(for: capabilities)
    }

    private func validateMarkup(for capabilities: SpeechSynthesisCapabilities) throws {
        guard capabilities.markup.contains(text.markup) else {
            let accepted = capabilities.markup.map(\.rawValue).sorted().joined(separator: ", ")
            throw SpeechSynthesisError.unsupportedMarkup(
                "The model does not accept \(text.markup.rawValue) markup. It accepts: \(accepted)."
            )
        }
    }

    private func validateOptions(for capabilities: SpeechSynthesisCapabilities) throws {
        if let rate = options.rate {
            guard rate.isFinite, rate > 0 else {
                throw SpeechSynthesisError.unsupportedConfiguration("The rate must be greater than 0; it is \(rate).")
            }
            guard capabilities.adjustsRate || !SynthesisOptions.unsupportedOptionsAreErrors else {
                throw SpeechSynthesisError.unsupportedConfiguration("The model cannot change the rate of speech.")
            }
        }
        if let pitch = options.pitch {
            guard pitch.isFinite, pitch > 0 else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The pitch must be greater than 0; it is \(pitch)."
                )
            }
            guard capabilities.adjustsPitch || !SynthesisOptions.unsupportedOptionsAreErrors else {
                throw SpeechSynthesisError.unsupportedConfiguration("The model cannot change the pitch of speech.")
            }
        }
        if let volume = options.volume {
            guard (0 ... 1).contains(volume) else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The volume must be from 0 through 1; it is \(volume)."
                )
            }
        }
        if let sampleRate = options.sampleRate {
            guard sampleRate.isFinite, sampleRate >= 1, sampleRate <= PCM.maximumSampleRate else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The sample rate must be from 1 through \(Int(PCM.maximumSampleRate)) Hz; it is \(sampleRate)."
                )
            }
        }
    }
}
