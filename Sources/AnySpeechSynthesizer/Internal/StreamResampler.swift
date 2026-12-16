import AVFoundation

/// Changes the sample rate of a stream of audio, one piece at a time.
///
/// The caller gives a piece with ``feed(_:)`` and then calls ``pull()`` until it returns `nil`.
/// Each pull returns a limited number of frames,
/// so a large ratio of the rates does not make one large piece,
/// and the caller can check for cancellation between pulls.
///
/// The output starts at the same instant as the input.
/// The converter keeps some frames until it has the input that follows them;
/// after ``finishInput()``, the pulls return the frames that remain.
final class StreamResampler {
    /// The largest number of frames that one pull returns.
    static let maximumBlock = 65_536

    /// The sample rate of the input, in hertz.
    let inputRate: Double

    private let converter: AVAudioConverter
    private let inputFormat: AVAudioFormat
    private let outputFormat: AVAudioFormat
    private var pending: AVAudioPCMBuffer?
    private var inputIsFinished = false
    /// Whether the converter can have output without new input.
    private var canHaveOutput = false

    /// Whether the input is finished and every frame has been pulled.
    private(set) var isEnded = false

    init(from inputRate: Double, to outputRate: Double, channelCount: Int) throws {
        self.inputRate = inputRate
        inputFormat = try PCM.floatFormat(sampleRate: inputRate, channelCount: channelCount, kind: .invalidResult)
        outputFormat = try PCM.floatFormat(
            sampleRate: outputRate,
            channelCount: channelCount,
            kind: .unsupportedConfiguration
        )
        guard let converter = AVAudioConverter(from: inputFormat, to: outputFormat) else {
            throw SpeechSynthesisError.unsupportedConfiguration(
                "Audio at \(inputRate) Hz cannot be resampled to \(outputRate) Hz."
            )
        }
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        self.converter = converter
    }

    /// Gives the next piece of the stream. Pull until `nil` before the next piece.
    func feed(_ input: AudioSamples) throws {
        precondition(pending == nil, "Pull every frame before the next piece.")
        guard input.frameCount > 0 else { return }
        pending = try PCM.buffer(from: input, format: inputFormat)
        canHaveOutput = true
    }

    /// States that the stream has no more input.
    func finishInput() {
        inputIsFinished = true
        canHaveOutput = true
    }

    /// Returns the next frames of the output, or `nil` when the converter needs input or has ended.
    func pull() throws -> AudioSamples? {
        guard canHaveOutput, !isEnded else { return nil }
        let ratio = outputFormat.sampleRate / inputFormat.sampleRate
        let expected = (Double(pending?.frameLength ?? 0) * ratio).rounded(.up) + 64
        let capacity = AVAudioFrameCount(min(max(4096, expected), Double(Self.maximumBlock)))
        guard let chunk = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else {
            throw SpeechSynthesisError(kind: .backendFailure, message: "An audio buffer could not be allocated.")
        }
        var error: NSError?
        let status = converter.convert(to: chunk, error: &error) { [self] _, inputStatus in
            if let next = pending {
                pending = nil
                inputStatus.pointee = .haveData
                return next
            }
            inputStatus.pointee = inputIsFinished ? .endOfStream : .noDataNow
            return nil
        }
        if let error { throw SpeechSynthesisError.backendFailure(underlying: error) }
        switch status {
        case .haveData:
            break
        case .inputRanDry:
            canHaveOutput = false
        case .endOfStream:
            isEnded = true
        case .error:
            throw SpeechSynthesisError(kind: .backendFailure, message: "The audio could not be resampled.")
        @unknown default:
            throw SpeechSynthesisError(kind: .backendFailure, message: "The audio could not be resampled.")
        }
        return chunk.frameLength > 0 ? PCM.floatSamples(from: chunk) : nil
    }
}
