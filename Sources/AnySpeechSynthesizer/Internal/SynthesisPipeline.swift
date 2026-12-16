import AVFoundation

/// One run of a model: the checks, the executor, and the conversion of its audio.
///
/// The pipeline applies the options that are the package's work,
/// which are the volume and the sample rate, and counts the frames.
/// It gives every piece of a run one sample rate:
/// the rate of ``SynthesisOptions/sampleRate``, or the rate of the executor's first piece.
/// A piece at another rate is resampled, so a run whose engine changes its rate keeps one format.
struct SynthesisPipeline {
    let model: any SpeechSynthesisModel
    let request: SpeechSynthesisRequest

    private var executor: (any SpeechSynthesisExecutor)?
    private var isStarted = false
    private var isFinished = false
    /// Whether the executor has returned its last piece.
    private var inputIsEnded = false
    /// The sample rate and channel count of every piece that the run returns.
    private var output: (sampleRate: Double, channelCount: Int)?
    /// The conversion of the executor's pieces to the output's rate.
    private var timeline: TimelineResampler?
    private var position: AVAudioFramePosition = 0

    init(model: any SpeechSynthesisModel, request: SpeechSynthesisRequest) {
        self.model = model
        self.request = request
    }

    /// Returns the next piece of speech, or `nil` after the last.
    mutating func next(isolation actor: isolated (any Actor)?) async throws -> SynthesizedAudio? {
        guard !isFinished else { return nil }
        do {
            if !isStarted {
                isStarted = true
                try Task.checkCancellation()
                try request.validate(for: model.capabilities)
                executor = try await model.makeExecutor(for: request)
            }
            while true {
                try Task.checkCancellation()
                if let samples = try timeline?.pull() {
                    return emit(samples)
                }
                if inputIsEnded {
                    finish()
                    guard position > 0 else {
                        throw SpeechSynthesisError.invalidResult("The model returned no audio for the text.")
                    }
                    return nil
                }
                guard let executor else { return nil }
                let samples = try await executor.next()
                // An executor can return from a long call after the task was cancelled.
                try Task.checkCancellation()
                guard var samples else {
                    inputIsEnded = true
                    // Release the executor now, so that the engine frees its resources.
                    self.executor = nil
                    timeline?.finishInput()
                    continue
                }
                try check(samples)
                guard samples.frameCount > 0 else { continue }
                if let volume = request.options.volume, volume != 1 {
                    samples.scale(by: Float(volume))
                }
                try timeline?.feed(samples)
            }
        } catch {
            // A failure is the end of the run.
            finish()
            throw error
        }
    }

    /// Releases the executor, which stops an engine that is still working.
    private mutating func finish() {
        isFinished = true
        executor = nil
        timeline = nil
    }

    /// Wraps samples in the output's format at the stream's position.
    private mutating func emit(_ samples: AudioSamples) -> SynthesizedAudio {
        let audio = SynthesizedAudio(samples: samples, framePosition: position)
        position += AVAudioFramePosition(samples.frameCount)
        return audio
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
            let sampleRate = request.options.sampleRate ?? samples.sampleRate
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
    /// - ``SynthesisOptions/rate`` and ``SynthesisOptions/pitch`` are finite and greater than 0,
    ///   and the model applies them;
    /// - ``SynthesisOptions/volume`` is from 0 through 1;
    /// - ``SynthesisOptions/sampleRate`` is finite and at least 1.
    ///
    /// The method checks the request against what the capabilities state, and no more.
    /// A model can refuse a request that passes: the capabilities do not state every combination.
    /// For example, ``SystemSpeechSynthesisModel`` changes the rate, and it accepts SSML,
    /// but it refuses a rate with SSML when it makes the executor.
    ///
    /// - Parameter capabilities: The capabilities of the model that receives the request.
    /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/unsupportedMarkup``,
    ///   ``SpeechSynthesisError/Kind/invalidText``, or ``SpeechSynthesisError/Kind/unsupportedConfiguration``.
    public func validate(for capabilities: SpeechSynthesisCapabilities) throws {
        guard capabilities.markup.contains(text.markup) else {
            let accepted = capabilities.markup.map(\.rawValue).sorted().joined(separator: ", ")
            throw SpeechSynthesisError.unsupportedMarkup(
                "The model does not accept \(text.markup.rawValue) markup. It accepts: \(accepted)."
            )
        }
        guard text.string.contains(where: { !$0.isWhitespace }) else {
            throw SpeechSynthesisError.invalidText("The text is empty.")
        }

        if let rate = options.rate {
            guard rate.isFinite, rate > 0 else {
                throw SpeechSynthesisError.unsupportedConfiguration("The rate must be greater than 0; it is \(rate).")
            }
            guard capabilities.adjustsRate else {
                throw SpeechSynthesisError.unsupportedConfiguration("The model cannot change the rate of speech.")
            }
        }
        if let pitch = options.pitch {
            guard pitch.isFinite, pitch > 0 else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The pitch must be greater than 0; it is \(pitch)."
                )
            }
            guard capabilities.adjustsPitch else {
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
