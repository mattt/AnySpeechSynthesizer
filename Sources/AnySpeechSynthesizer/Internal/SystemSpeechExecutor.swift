import AVFoundation
import Synchronization

/// Speaks one utterance with an `AVSpeechSynthesizer` and returns its audio.
///
/// These facts about `write(_:toBufferCallback:)` are measurements on macOS 27.0.1,
/// and the executor depends on them:
///
/// - The system calls back on the main thread, whichever thread starts the write.
/// - A buffer with no frames arrives after each part of a long text, not only at the end.
///   The delegate's `didFinish` is the end.
/// - `stopSpeaking(at:)` does not stop a write. Releasing the synthesizer stops the callbacks,
///   also when another thread releases it: 200 releases off the main thread during a write
///   gave no callback afterward.
/// - The system delivers the audio much faster than real time and does not wait for a reader.
/// - An SSML text with two voices gives buffers at each voice's sample rate.
final class SystemSpeechExecutor: SpeechSynthesisExecutor {
    /// The most frames in one piece, so that a reader gets the start of a long text early.
    static let maximumPieceLength = 16_384

    private struct State: @unchecked Sendable {
        /// The utterance until the first call, which starts the write.
        var utterance: AVSpeechUtterance?
        /// The synthesizer while it writes. Releasing it stops the callbacks.
        var synthesizer: AVSpeechSynthesizer?
    }

    private let state: Mutex<State>

    /// The audio that is not read yet. The synthesizer's callback and its delegate hold the queue
    /// and not the executor, so the executor's release also releases the synthesizer.
    let queue = SystemSpeechQueue()

    /// Creates an executor.
    ///
    /// - Parameter utterance: The utterance to speak.
    ///   With `nil`, the executor starts no synthesizer, and a test gives audio to the ``queue``.
    init(utterance: AVSpeechUtterance?) {
        state = Mutex(State(utterance: utterance))
    }

    /// Whether the executor holds a synthesizer, which it does from the first call until the end.
    var isWriting: Bool {
        state.withLock { $0.synthesizer != nil }
    }

    func next() async throws -> AudioSamples? {
        guard !Task.isCancelled else {
            // A call in a cancelled task ends the utterance, also when no call was waiting.
            queue.close(with: .cancelled)
            stop()
            throw CancellationError()
        }
        start()
        let queue = queue
        do {
            let samples = try await withTaskCancellationHandler {
                try await queue.next(maximumLength: Self.maximumPieceLength)
            } onCancel: {
                queue.close(with: .cancelled)
            }
            // The speech can end and the task can be cancelled before this call continues.
            // The cancellation wins. The queue keeps its normal end for another reader.
            try Task.checkCancellation()
            if samples == nil { stop() }
            return samples
        } catch {
            stop()
            throw error
        }
    }

    /// Starts the write on the first call.
    private func start() {
        let queue = queue
        state.withLock { state in
            guard let utterance = state.utterance else { return }
            state.utterance = nil
            let synthesizer = AVSpeechSynthesizer()
            synthesizer.delegate = queue
            synthesizer.write(utterance) { buffer in
                queue.append(buffer)
            }
            state.synthesizer = synthesizer
        }
    }

    /// Releases the synthesizer, which stops the system's callbacks.
    private func stop() {
        state.withLock { state in
            state.utterance = nil
            state.synthesizer = nil
        }
    }
}

/// The audio that the system has delivered for one utterance and that is not read yet.
///
/// The queue is the synthesizer's delegate. It learns the end of the utterance from the delegate's calls:
/// `didFinish` is the normal end, and `didCancel` is a cancellation, which a reader gets as `CancellationError`.
final class SystemSpeechQueue: NSObject, AVSpeechSynthesizerDelegate, Sendable {
    /// How the audio of an utterance ended.
    enum End {
        /// The system spoke the whole utterance.
        case finished
        /// The task or the system cancelled the utterance.
        case cancelled
        /// The system returned audio that the package cannot use.
        case failed(SpeechSynthesisError)
    }

    private struct State {
        var pending: [AudioSamples] = []
        /// The index of the first piece in `pending` that is not read.
        /// Read pieces stay in the array until ``compact()`` removes them,
        /// so reading does not move the rest of the array each time.
        var head = 0
        var end: End?
        var waiters: [CheckedContinuation<Void, Never>] = []
        var callbackCount = 0

        /// Removes the pieces that are read, when they are most of the array.
        mutating func compact() {
            if head == pending.count {
                pending.removeAll(keepingCapacity: head < 4_096)
                head = 0
            } else if head >= 1_024, head * 2 >= pending.count {
                pending.removeFirst(head)
                head = 0
            }
        }

        /// Takes every waiting reader, to resume them outside the lock.
        mutating func takeWaiters() -> [CheckedContinuation<Void, Never>] {
            defer { waiters = [] }
            return waiters
        }
    }

    private let state = Mutex(State())

    /// The number of buffers that the system has delivered, including those with no frames.
    var callbackCount: Int { state.withLock { $0.callbackCount } }

    /// The number of readers that wait for audio.
    var waiterCount: Int { state.withLock { $0.waiters.count } }

    /// Adds a buffer from the system. Runs on the system's callback thread.
    func append(_ buffer: AVAudioBuffer) {
        guard let buffer = buffer as? AVAudioPCMBuffer, let samples = PCM.samples(from: buffer) else {
            state.withLock { $0.callbackCount += 1 }
            close(with: .failed(.invalidResult("The system returned audio that is not PCM: \(buffer.format).")))
            return
        }
        // A voice has one channel. For another count, the average of the channels keeps the speech.
        var mono = samples.channels.first ?? []
        if samples.channelCount > 1 {
            for channel in samples.channels.dropFirst() {
                for index in mono.indices { mono[index] += channel[index] }
            }
            let scale = 1 / Float(samples.channelCount)
            for index in mono.indices { mono[index] *= scale }
        }
        let waiters = state.withLock { state -> [CheckedContinuation<Void, Never>] in
            state.callbackCount += 1
            guard state.end == nil, !mono.isEmpty else { return [] }
            state.pending.append(AudioSamples(mono, sampleRate: samples.sampleRate))
            return state.takeWaiters()
        }
        for waiter in waiters { waiter.resume() }
    }

    /// Ends the audio. The first end is the one that counts.
    func close(with end: End) {
        let waiters = state.withLock { state -> [CheckedContinuation<Void, Never>] in
            if state.end == nil { state.end = end }
            return state.takeWaiters()
        }
        for waiter in waiters { waiter.resume() }
    }

    /// Waits for audio and returns what has arrived at one sample rate, up to a maximum length.
    ///
    /// More than one task can call this method at the same time.
    /// Every call returns: an arrival or an end resumes all of the waiting readers,
    /// and each takes what is there.
    ///
    /// - Returns: A piece of audio, or `nil` after the normal end.
    /// - Throws: `CancellationError` after a cancellation, or the error that ended the audio.
    func next(maximumLength: Int) async throws -> AudioSamples? {
        while true {
            let piece = try state.withLock { state -> AudioSamples?? in
                switch state.end {
                case .cancelled:
                    // Audio from before a cancellation is not part of a result.
                    state.pending = []
                    state.head = 0
                    throw CancellationError()
                case .failed(let error):
                    throw error
                case .finished, nil:
                    break
                }
                guard state.head < state.pending.count else {
                    return state.end == nil ? nil : .some(nil)
                }
                // Take at least one buffer, then more at the same rate while they fit.
                let sampleRate = state.pending[state.head].sampleRate
                var samples = state.pending[state.head].channels[0]
                state.head += 1
                while state.head < state.pending.count,
                    state.pending[state.head].sampleRate == sampleRate,
                    samples.count + state.pending[state.head].frameCount <= maximumLength
                {
                    samples += state.pending[state.head].channels[0]
                    state.head += 1
                }
                state.compact()
                return AudioSamples(samples, sampleRate: sampleRate)
            }
            if let piece { return piece }
            await withCheckedContinuation { continuation in
                let isReady = state.withLock { state in
                    if state.head == state.pending.count, state.end == nil {
                        state.waiters.append(continuation)
                        return false
                    }
                    return true
                }
                if isReady { continuation.resume() }
            }
        }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        close(with: .finished)
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        close(with: .cancelled)
    }
}
