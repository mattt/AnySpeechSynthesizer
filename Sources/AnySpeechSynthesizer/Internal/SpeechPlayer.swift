import AVFoundation
import Synchronization

/// What an audio output reports about the buffers that it was given.
///
/// The output's callbacks run on the audio system's threads, and the player reads the record from its task.
final class PlaybackRecord: Sendable {
    private struct State {
        var playedFrames = 0
        var interruption: String?
        var interruptionHandler: (@Sendable () -> Void)?
    }

    private let state = Mutex(State())
    private let wake: AsyncStream<Void>.Continuation

    /// A stream with one element for each report, for the player to wait on.
    let reports: AsyncStream<Void>

    init() {
        (reports, wake) = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
    }

    /// The number of frames that the output has played.
    var playedFrames: Int { state.withLock { $0.playedFrames } }

    /// The reason for which the output stopped by itself, or `nil` while it runs.
    var interruption: String? { state.withLock { $0.interruption } }

    /// Reports that the output device has played some frames.
    func played(frameCount: Int) {
        state.withLock { $0.playedFrames += frameCount }
        wake.yield()
    }

    /// Reports that the output stopped by itself. The first reason is the one that counts.
    func interrupted(_ reason: String) {
        let handler = state.withLock { state -> (@Sendable () -> Void)? in
            guard state.interruption == nil else { return nil }
            state.interruption = reason
            return state.interruptionHandler
        }
        handler?()
        wake.yield()
    }

    /// Sets what runs at the first interruption. It runs at once after an interruption.
    ///
    /// The player waits for speech from a model without reading ``reports``,
    /// so it uses this handler to end that wait.
    func onInterruption(_ handler: @escaping @Sendable () -> Void) {
        let isInterrupted = state.withLock { state in
            state.interruptionHandler = handler
            return state.interruption != nil
        }
        if isInterrupted { handler() }
    }

    /// Ends a wait on ``reports`` with no new report, so that the player looks at the output again.
    func check() {
        wake.yield()
    }
}

/// An audio output that plays buffers in order.
///
/// The player uses an output from one task. Tests give the player an output that they control.
protocol SpeechOutput: SendableMetatype {
    /// Starts the output for buffers of one format.
    ///
    /// - Parameter record: Where the output reports played frames and an interruption.
    mutating func start(format: AVAudioFormat, record: PlaybackRecord) throws

    /// Queues a buffer after those that are queued already.
    mutating func schedule(_ buffer: AVAudioPCMBuffer)

    /// Stops the output and discards the buffers that have not played.
    mutating func stop()

    /// Whether the output still plays. An output that stopped by itself returns `false`.
    ///
    /// A player can call back for a buffer that it discards when its engine stops.
    /// The player reads this property after the last report,
    /// so such a callback does not count as speech that played.
    var isRunning: Bool { get }
}

/// An output that the two tasks of a player share: the task that plays, and the task that watches the output.
///
/// A lock guards every use of the output, so each task uses it alone.
/// The type is `@unchecked Sendable` for that reason: an output and its buffers are not `Sendable`.
private final class SharedSpeechOutput<Output: SpeechOutput>: @unchecked Sendable {
    private let lock = NSLock()
    private var output: Output
    /// Whether the player has started the output and has not stopped it.
    private var isStarted = false

    init(_ output: sending Output) {
        self.output = output
    }

    /// Whether the output stopped by itself: the player started it and did not stop it, and it does not run.
    var hasStopped: Bool {
        lock.withLock { isStarted && !output.isRunning }
    }

    func start(format: AVAudioFormat, record: PlaybackRecord) throws {
        try lock.withLock {
            try output.start(format: format, record: record)
            isStarted = true
        }
    }

    func schedule(_ buffer: AVAudioPCMBuffer) {
        lock.withLock { output.schedule(buffer) }
    }

    /// Stops the output, when the player has started it.
    func stop() {
        lock.withLock {
            guard isStarted else { return }
            isStarted = false
            output.stop()
        }
    }
}

/// Plays a stream of speech through an audio output.
enum SpeechPlayer {
    /// The most audio that waits in the output, in seconds.
    ///
    /// The player asks the stream for more only below this amount,
    /// so a model that makes audio on demand stays a little ahead of the playback and no further.
    static let lead = 2.0

    /// The longest time between two looks at the output while frames wait in it.
    ///
    /// An output can stop with no report. The player finds that at its next look,
    /// also while it waits for the model or for text.
    static let checkInterval = Duration.milliseconds(100)

    /// Plays every piece of a stream and returns when the last frame has played.
    ///
    /// The playback runs in its own task, so that an interruption of the output can end a wait for the model:
    /// the interruption cancels that task and not the caller's.
    ///
    /// - Throws: `CancellationError` when the task is cancelled,
    ///   a ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/playbackInterrupted``
    ///   when the output stops by itself, or the error of the stream.
    static func play(_ stream: SynthesisStream, through output: sending some SpeechOutput) async throws {
        let record = PlaybackRecord()
        let output = SharedSpeechOutput(output)
        let playback = Task {
            try await run(stream, through: output, record: record)
        }
        record.onInterruption { playback.cancel() }
        let timer = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: checkInterval)
                // The playback task can wait for the model or for text, where it does not look at the output.
                // This task looks for it, and the interruption ends that wait.
                if output.hasStopped { record.interrupted(stoppedMessage) }
                record.check()
            }
        }
        defer { timer.cancel() }
        do {
            try await withTaskCancellationHandler {
                try await playback.value
            } onCancel: {
                playback.cancel()
            }
        } catch {
            // The caller's cancellation wins over an error that it caused.
            try Task.checkCancellation()
            throw error
        }
    }

    private static let stoppedMessage = "The audio output stopped while the speech played."

    private static func run<Output: SpeechOutput>(
        _ stream: SynthesisStream,
        through output: SharedSpeechOutput<Output>,
        record: PlaybackRecord
    ) async throws {
        var reports = record.reports.makeAsyncIterator()
        var scheduledFrames = 0

        /// Throws when the output has stopped or the task is cancelled.
        func requireOutput() throws {
            if let reason = record.interruption {
                throw SpeechSynthesisError.playbackInterrupted(reason)
            }
            try Task.checkCancellation()
            if output.hasStopped {
                throw SpeechSynthesisError.playbackInterrupted(stoppedMessage)
            }
        }

        /// Waits until the output has played up to a number of frames behind what is scheduled.
        func wait(untilBehindBy allowance: Int) async throws {
            while true {
                try requireOutput()
                guard scheduledFrames - record.playedFrames > allowance else { return }
                // The reports end early only when the task is cancelled.
                guard await reports.next() != nil else {
                    throw CancellationError()
                }
            }
        }

        do {
            var iterator = stream.makeAsyncIterator()
            var isStarted = false
            while let audio = try await iterator.next() {
                let buffer = try audio.makeBuffer()
                if !isStarted {
                    try output.start(format: buffer.format, record: record)
                    isStarted = true
                }
                // Do not schedule audio on an output that has stopped.
                try requireOutput()
                output.schedule(buffer)
                scheduledFrames += audio.samples.frameCount
                try await wait(untilBehindBy: Int(lead * audio.samples.sampleRate))
            }
            try await wait(untilBehindBy: 0)
            // An engine that stops calls back for the buffers that it discards, as if they played.
            try requireOutput()
        } catch {
            output.stop()
            // An interruption cancels this task to end a wait for the model.
            if error is CancellationError, let reason = record.interruption {
                throw SpeechSynthesisError.playbackInterrupted(reason)
            }
            throw error
        }
        output.stop()
    }
}

/// The default audio output: an `AVAudioEngine` with one player node.
///
/// The engine stops itself when the output device changes its format, such as on a route change.
/// The output reports that as an interruption, and ``isRunning`` is then `false`.
final class EngineSpeechOutput: SpeechOutput {
    /// The highest sample rate that the output plays, in hertz.
    ///
    /// `AVAudioEngine` raises an Objective-C exception, which Swift cannot catch,
    /// when it connects a player at a rate that is too high.
    /// On macOS 27, it accepts 2,500,000 Hz and raises the exception at 3,000,000 Hz.
    /// The limit is far below that, and above any rate of real speech.
    static let maximumSampleRate = 384_000.0

    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private var record: PlaybackRecord?
    private var observers: [any NSObjectProtocol] = []

    var isRunning: Bool { engine.isRunning }

    func start(format: AVAudioFormat, record: PlaybackRecord) throws {
        guard format.sampleRate <= Self.maximumSampleRate else {
            throw SpeechSynthesisError.unsupportedConfiguration(
                "The sample rate for playback must be at most \(Int(Self.maximumSampleRate)) Hz; "
                    + "it is \(format.sampleRate)."
            )
        }
        self.record = record
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        observers.append(
            NotificationCenter.default.addObserver(
                forName: .AVAudioEngineConfigurationChange,
                object: engine,
                queue: nil
            ) { _ in
                record.interrupted("The audio output changed while the speech played.")
            }
        )
        #if os(iOS)
            observers.append(
                NotificationCenter.default.addObserver(
                    forName: AVAudioSession.interruptionNotification,
                    object: nil,
                    queue: nil
                ) { notification in
                    let value = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
                    if value == AVAudioSession.InterruptionType.began.rawValue {
                        record.interrupted("The audio session was interrupted while the speech played.")
                    }
                }
            )
        #endif
        do {
            try engine.start()
        } catch {
            removeObservers()
            throw SpeechSynthesisError.backendFailure(underlying: error)
        }
        player.play()
    }

    func schedule(_ buffer: AVAudioPCMBuffer) {
        guard let record else { return }
        let frameCount = Int(buffer.frameLength)
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { _ in
            record.played(frameCount: frameCount)
        }
    }

    func stop() {
        removeObservers()
        player.stop()
        engine.stop()
    }

    private func removeObservers() {
        for observer in observers {
            NotificationCenter.default.removeObserver(observer)
        }
        observers = []
    }
}
