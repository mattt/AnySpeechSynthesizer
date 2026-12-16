import AVFoundation

/// One run of a model: the checks, the executor, and the conversion of its audio.
///
/// The pipeline applies the options that are the package's work,
/// which are the volume and the sample rate, and counts the frames.
struct SynthesisPipeline {
    let model: any SpeechSynthesisModel
    let request: SpeechSynthesisRequest

    private var executor: (any SpeechSynthesisExecutor)?
    private var isFinished = false
    /// The rate and channel count of the executor's first piece, which every later piece must have.
    private var source: (sampleRate: Double, channelCount: Int)?
    private var format: AVAudioFormat?
    private var resampler: StreamResampler?
    private var position: AVAudioFramePosition = 0

    init(model: any SpeechSynthesisModel, request: SpeechSynthesisRequest) {
        self.model = model
        self.request = request
    }

    /// Returns the next piece of speech, or `nil` after the last.
    mutating func next(isolation actor: isolated (any Actor)?) async throws -> SynthesizedAudio? {
        guard !isFinished else { return nil }
        do {
            if executor == nil {
                try Task.checkCancellation()
                try Self.check(request, for: model)
                executor = try await model.makeExecutor(for: request)
            }
            while let executor {
                try Task.checkCancellation()
                let samples = try await executor.next()
                // An executor can return from a long call after the task was cancelled.
                try Task.checkCancellation()
                guard let samples else {
                    finish()
                    let tail = try resampler?.finish()
                    resampler = nil
                    if let tail, let audio = try emit(tail) { return audio }
                    guard position > 0 else {
                        throw SpeechSynthesisError.invalidResult("The model returned no audio for the text.")
                    }
                    return nil
                }
                if let audio = try emit(try convert(samples)) { return audio }
            }
            return nil
        } catch {
            // A failure is the end of the run.
            finish()
            resampler = nil
            throw error
        }
    }

    /// Releases the executor, which stops an engine that is still working.
    private mutating func finish() {
        isFinished = true
        executor = nil
    }

    /// Wraps samples in a buffer at the stream's position, or returns `nil` for no frames.
    private mutating func emit(_ samples: AudioSamples?) throws -> SynthesizedAudio? {
        guard let samples, samples.frameCount > 0, let format else { return nil }
        let audio = SynthesizedAudio(
            owning: try PCM.buffer(from: samples, format: format),
            framePosition: position
        )
        position += AVAudioFramePosition(samples.frameCount)
        return audio
    }

    /// Checks a piece from the executor, then applies the volume and the sample rate.
    private mutating func convert(_ samples: AudioSamples) throws -> AudioSamples? {
        guard samples.hasEqualChannelLengths, samples.channelCount > 0 else {
            throw SpeechSynthesisError.invalidResult(
                "The model returned channels with \(samples.channels.map(\.count)) samples."
            )
        }
        if let source {
            guard source.sampleRate == samples.sampleRate, source.channelCount == samples.channelCount else {
                throw SpeechSynthesisError.invalidResult(
                    "The model changed its audio from \(source.channelCount) channels at \(source.sampleRate) Hz "
                        + "to \(samples.channelCount) channels at \(samples.sampleRate) Hz during one run."
                )
            }
        } else {
            let outputRate = request.options.sampleRate ?? samples.sampleRate
            // The format's initializer checks the rate and the channel count that the model gave.
            _ = try PCM.floatFormat(
                sampleRate: samples.sampleRate,
                channelCount: samples.channelCount,
                kind: .invalidResult
            )
            format = try PCM.floatFormat(
                sampleRate: outputRate,
                channelCount: samples.channelCount,
                kind: .unsupportedConfiguration
            )
            if outputRate != samples.sampleRate {
                resampler = try StreamResampler(
                    from: samples.sampleRate,
                    to: outputRate,
                    channelCount: samples.channelCount
                )
            }
            source = (samples.sampleRate, samples.channelCount)
        }
        guard samples.frameCount > 0 else { return nil }

        var samples = samples
        if let volume = request.options.volume, volume != 1 {
            let gain = Float(volume)
            samples.channels = samples.channels.map { channel in channel.map { $0 * gain } }
        }
        if let resampler {
            return try resampler.convert(samples)
        }
        return samples
    }

    /// Checks the parts of a request that do not depend on the model's voices.
    ///
    /// The checks run before the model makes an executor, so a refused request costs nothing.
    static func check(_ request: SpeechSynthesisRequest, for model: any SpeechSynthesisModel) throws {
        let capabilities = model.capabilities
        let text = request.text
        guard capabilities.markup.contains(text.markup) else {
            let accepted = capabilities.markup.map(\.rawValue).sorted().joined(separator: ", ")
            throw SpeechSynthesisError.unsupportedMarkup(
                "The model does not accept \(text.markup.rawValue) markup. It accepts: \(accepted)."
            )
        }
        guard text.string.contains(where: { !$0.isWhitespace }) else {
            throw SpeechSynthesisError.invalidText("The text is empty.")
        }

        let options = request.options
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
