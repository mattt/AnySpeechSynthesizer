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
    /// The input that the converter's block reads.
    ///
    /// The macOS 26 SDK declares the block as `Sendable`, and the macOS 27 SDK does not.
    /// The converter calls the block during `convert(to:error:withInputFrom:)`, on the caller's thread,
    /// so the block shares this object and does not capture the resampler.
    private final class Input: @unchecked Sendable {
        var pending: AVAudioPCMBuffer?
        var isFinished = false
    }

    private let source = Input()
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
        precondition(source.pending == nil, "Pull every frame before the next piece.")
        guard input.frameCount > 0 else { return }
        source.pending = try PCM.buffer(from: input, format: inputFormat)
        canHaveOutput = true
    }

    /// States that the stream has no more input.
    func finishInput() {
        source.isFinished = true
        canHaveOutput = true
    }

    /// Returns the next frames of the output, or `nil` when the converter needs input or has ended.
    func pull() throws -> AudioSamples? {
        guard canHaveOutput, !isEnded else { return nil }
        let ratio = outputFormat.sampleRate / inputFormat.sampleRate
        let expected = (Double(source.pending?.frameLength ?? 0) * ratio).rounded(.up) + 64
        let capacity = AVAudioFrameCount(min(max(4096, expected), Double(Self.maximumBlock)))
        guard let chunk = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else {
            throw SpeechSynthesisError(kind: .backendFailure, message: "An audio buffer could not be allocated.")
        }
        var error: NSError?
        let status = converter.convert(to: chunk, error: &error) { [source] _, inputStatus in
            if let next = source.pending {
                source.pending = nil
                inputStatus.pointee = .haveData
                return next
            }
            inputStatus.pointee = source.isFinished ? .endOfStream : .noDataNow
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

/// Converts pieces of audio at any sample rates to one rate, on one timeline.
///
/// A run is a sequence of pieces at one rate. A run at the output's rate passes unchanged.
/// A run at another rate has its own converter.
/// When the rate changes, two rules keep the join correct:
///
/// - **Time.** The resampler adds up the duration of the input.
///   Each run gives the output frames whose instants are in the run,
///   so the lengths of many runs do not add an error to the length of the output.
///   A frame of the output can be less than one frame early at a join,
///   because a run can start between two instants of the output.
/// - **History.** A converter assumes silence before its first frame and after its last,
///   which bends the samples at a join.
///   So a new converter first gets the end of the run before, at its own rate,
///   and the old converter gets the start of the new run before it ends.
///   The resampler discards the output for these extra frames.
///   It makes them with a cubic interpolation, which is exact enough for the few frames that a filter reaches.
///
/// The caller gives a piece with ``feed(_:)`` and then calls ``pull()`` until it returns `nil`.
struct TimelineResampler {
    /// The duration of the audio from a neighboring run that a converter gets, in seconds.
    static let contextDuration = 0.03

    /// The duration of the end of a run that is kept for the run that follows, in seconds.
    static let tailDuration = 0.12

    let outputRate: Double
    let channelCount: Int

    private struct Run {
        let rate: Double
        /// The converter, or `nil` for a run at the output's rate.
        let converter: StreamResampler?
        /// The index, in the output, of the first frame that belongs to the run.
        let firstIndex: Int
        /// The output frames for the history, which are still to discard.
        var skip: Int
        /// The output frames of the run that are returned.
        var emitted = 0
        /// The number of output frames of the run, when its input has ended.
        var target: Int?
        /// The last input frames of the run, for each channel.
        var tail: [[Float]]
    }

    private var run: Run?
    /// The end of the run before the current one, with the start of the current run at the old rate.
    private var previous: (bridge: [[Float]], tailCount: Int, rate: Double)?
    /// The end of the input so far, in frames of the output.
    private var inputEnd = 0.0
    private var ready: [AudioSamples] = []
    private var inputIsFinished = false

    init(outputRate: Double, channelCount: Int) {
        self.outputRate = outputRate
        self.channelCount = channelCount
    }

    /// The index of the first output frame at or after a position.
    private func index(at position: Double) -> Int {
        Int((position - 1e-6).rounded(.up))
    }

    /// Returns the value of a channel at a position between its samples.
    ///
    /// This is a Catmull-Rom interpolation. A position outside the samples has the value of the nearest sample.
    static func value(of samples: [Float], at position: Double) -> Float {
        guard !samples.isEmpty else { return 0 }
        let floor = position.rounded(.down)
        let index = Int(floor)
        let t = Float(position - floor)
        func sample(_ index: Int) -> Float { samples[min(max(index, 0), samples.count - 1)] }
        let p0 = sample(index - 1)
        let p1 = sample(index)
        let p2 = sample(index + 1)
        let p3 = sample(index + 2)
        let a = 2 * p0 - 5 * p1 + 4 * p2 - p3
        let b = 3 * (p1 - p2) + p3 - p0
        return p1 + 0.5 * t * (p2 - p0 + t * (a + t * b))
    }

    /// Gives the next piece. Pull until `nil` before the next piece.
    mutating func feed(_ piece: AudioSamples) throws {
        precondition(piece.channelCount == channelCount, "The channel counts differ.")
        guard piece.frameCount > 0 else { return }
        if let current = run, current.rate != piece.sampleRate {
            try endRun(before: piece)
        }
        if run == nil {
            try startRun(with: piece)
        } else if let converter = run?.converter {
            try converter.feed(piece)
        } else {
            run?.emitted += piece.frameCount
            ready.append(piece)
        }
        inputEnd += Double(piece.frameCount) * outputRate / piece.sampleRate
        let tailCount = Int(piece.sampleRate * Self.tailDuration) + 8
        for channel in 0 ..< channelCount {
            run?.tail[channel] += piece.channels[channel].suffix(tailCount)
            let extra = (run?.tail[channel].count ?? 0) - tailCount
            if extra > 0 { run?.tail[channel].removeFirst(extra) }
        }
    }

    /// Ends the current run, so that the pulls return every frame of the input so far.
    ///
    /// A converter keeps its last frames until it has the input that follows them.
    /// When that input can come much later, as the next sentence of a text in pieces does,
    /// the caller ends the run. The input that follows starts a new run, with this run's end as its history.
    mutating func finishRun() throws {
        guard var current = run else { return }
        previous = (current.tail, current.tail.first?.count ?? 0, current.rate)
        current.target = index(at: inputEnd) - current.firstIndex
        run = current
        if let converter = current.converter {
            converter.finishInput()
            while let block = try convert() { ready.append(block) }
        }
        run = nil
    }

    /// States that there is no more input.
    mutating func finishInput() {
        inputIsFinished = true
        guard var current = run else { return }
        current.target = index(at: inputEnd) - current.firstIndex
        current.converter?.finishInput()
        run = current
    }

    /// Returns the next frames of the output, or `nil` when the resampler needs input or has ended.
    mutating func pull() throws -> AudioSamples? {
        if !ready.isEmpty { return ready.removeFirst() }
        return try convert()
    }

    /// Starts a run with its first piece.
    private mutating func startRun(with piece: AudioSamples) throws {
        let rate = piece.sampleRate
        let firstIndex = index(at: inputEnd)
        let empty = [[Float]](repeating: [], count: channelCount)
        guard rate != outputRate else {
            run = Run(
                rate: rate,
                converter: nil,
                firstIndex: firstIndex,
                skip: 0,
                emitted: piece.frameCount,
                tail: empty
            )
            ready.append(piece)
            return
        }
        let converter = try StreamResampler(from: rate, to: outputRate, channelCount: channelCount)
        guard let previous else {
            run = Run(rate: rate, converter: converter, firstIndex: firstIndex, skip: 0, tail: empty)
            try converter.feed(piece)
            return
        }
        // The converter's output starts at the instant of its first input frame.
        // Choose the length of the history so that an output frame is at the run's first instant.
        let step = outputRate / rate
        let offset = Double(firstIndex) - inputEnd
        let shortest = max(Int(rate * Self.contextDuration), 16)
        var historyCount = shortest
        var smallestError = Double.infinity
        for count in shortest ..< shortest + 256 {
            let position = offset + Double(count) * step
            let error = abs(position - position.rounded())
            if error < smallestError {
                smallestError = error
                historyCount = count
            }
        }
        let skip = Int((offset + Double(historyCount) * step).rounded())
        let ratio = previous.rate / rate
        let channels = (0 ..< channelCount).map { channel -> [Float] in
            var samples = (0 ..< historyCount).map { frame -> Float in
                let position = Double(previous.tailCount) - Double(historyCount - frame) * ratio
                return Self.value(of: previous.bridge[channel], at: position)
            }
            samples += piece.channels[channel]
            return samples
        }
        run = Run(rate: rate, converter: converter, firstIndex: firstIndex, skip: skip, tail: empty)
        try converter.feed(AudioSamples(equalChannels: channels, sampleRate: rate))
    }

    /// Ends the current run, because the next piece has another rate.
    private mutating func endRun(before next: AudioSamples) throws {
        guard var current = run else { return }
        // The start of the next run, at the rate of this run.
        let ratio = next.sampleRate / current.rate
        let count = Int(current.rate * Self.contextDuration) + 1
        let lookahead = next.channels.map { channel in
            (0 ..< count).map { Self.value(of: channel, at: Double($0) * ratio) }
        }
        let tailCount = current.tail.first?.count ?? 0
        previous = (zip(current.tail, lookahead).map { $0 + $1 }, tailCount, current.rate)

        current.target = index(at: inputEnd) - current.firstIndex
        run = current
        if let converter = current.converter {
            while let block = try convert() { ready.append(block) }
            try converter.feed(AudioSamples(equalChannels: lookahead, sampleRate: current.rate))
            converter.finishInput()
            while let block = try convert() { ready.append(block) }
        }
        run = nil
    }

    /// Returns the next frames of the current run's converter that belong to the run.
    private mutating func convert() throws -> AudioSamples? {
        guard var current = run, let converter = current.converter else { return nil }
        defer { if run != nil { run = current } }
        while true {
            guard var block = try converter.pull() else {
                guard converter.isEnded, let target = current.target else { return nil }
                // A converter can end a frame or two before the run's last instant.
                let missing = target - current.emitted
                current.emitted = target
                run = nil
                guard missing > 0 else { return nil }
                let silence = [[Float]](repeating: [Float](repeating: 0, count: missing), count: channelCount)
                return AudioSamples(equalChannels: silence, sampleRate: outputRate)
            }
            if current.skip > 0 {
                let dropped = min(current.skip, block.frameCount)
                current.skip -= dropped
                block = block.frames(in: dropped ..< block.frameCount)
            }
            if let target = current.target {
                // The output for the lookahead is after the run's last instant.
                let kept = min(block.frameCount, max(target - current.emitted, 0))
                block = block.frames(in: 0 ..< kept)
            }
            guard block.frameCount > 0 else { continue }
            current.emitted += block.frameCount
            return block
        }
    }
}
