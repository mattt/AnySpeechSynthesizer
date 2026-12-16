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
/// - `stopSpeaking(at:)` does not stop a write. Releasing the synthesizer stops the callbacks.
/// - The system delivers the audio much faster than real time and does not wait for a reader.
final class SystemSpeechExecutor: SpeechSynthesisExecutor {
    /// The most frames in one piece, so that a reader gets the start of a long text early.
    private static let maximumPieceLength = 16_384

    private struct State: @unchecked Sendable {
        /// The utterance until the first call, which starts the write.
        var utterance: AVSpeechUtterance?
        /// The synthesizer while it writes. Releasing it stops the callbacks.
        var synthesizer: AVSpeechSynthesizer?
    }

    private let state: Mutex<State>
    private let queue = Queue()

    init(utterance: AVSpeechUtterance) {
        state = Mutex(State(utterance: utterance))
    }

    func next() async throws -> AudioSamples? {
        try Task.checkCancellation()
        start()
        let queue = queue
        let piece = await withTaskCancellationHandler {
            await queue.next(maximumLength: Self.maximumPieceLength)
        } onCancel: {
            queue.close(with: .success(()))
        }
        if Task.isCancelled {
            stop()
            throw CancellationError()
        }
        switch piece {
        case .success(let samples):
            if samples == nil { stop() }
            return samples
        case .failure(let error):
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

    /// The audio that the system has delivered and that is not read yet.
    ///
    /// The synthesizer's callback and its delegate hold the queue and not the executor,
    /// so the executor's release also releases the synthesizer.
    private final class Queue: NSObject, AVSpeechSynthesizerDelegate, Sendable {
        private struct State {
            var pending: [[Float]] = []
            var pendingLength = 0
            var sampleRate: Double?
            var end: Result<Void, SpeechSynthesisError>?
            var waiter: CheckedContinuation<Void, Never>?
        }

        private let state = Mutex(State())

        /// Adds a buffer from the system. Runs on the system's callback thread.
        func append(_ buffer: AVAudioBuffer) {
            guard let buffer = buffer as? AVAudioPCMBuffer, let samples = PCM.samples(from: buffer) else {
                close(
                    with: .failure(.invalidResult("The system returned audio that is not PCM: \(buffer.format)."))
                )
                return
            }
            guard samples.frameCount > 0 else { return }
            // A voice has one channel. For another count, the average of the channels keeps the speech.
            var mono = samples.channels[0]
            if samples.channelCount > 1 {
                for channel in samples.channels.dropFirst() {
                    for index in mono.indices { mono[index] += channel[index] }
                }
                let scale = 1 / Float(samples.channelCount)
                for index in mono.indices { mono[index] *= scale }
            }
            let waiter = state.withLock { state -> CheckedContinuation<Void, Never>? in
                guard state.end == nil else { return nil }
                if let sampleRate = state.sampleRate, sampleRate != samples.sampleRate {
                    state.end = .failure(
                        .invalidResult(
                            "The system changed the sample rate from \(sampleRate) Hz to \(samples.sampleRate) Hz."
                        )
                    )
                } else {
                    state.sampleRate = samples.sampleRate
                    state.pending.append(mono)
                    state.pendingLength += mono.count
                }
                defer { state.waiter = nil }
                return state.waiter
            }
            waiter?.resume()
        }

        /// Ends the audio. The first end is the one that counts.
        func close(with end: Result<Void, SpeechSynthesisError>) {
            let waiter = state.withLock { state -> CheckedContinuation<Void, Never>? in
                if state.end == nil { state.end = end }
                defer { state.waiter = nil }
                return state.waiter
            }
            waiter?.resume()
        }

        /// Waits for audio and returns what has arrived, up to a maximum length.
        ///
        /// - Returns: A piece of audio, `nil` after the end, or the error that ended the audio.
        func next(maximumLength: Int) async -> Result<AudioSamples?, SpeechSynthesisError> {
            while true {
                let result = state.withLock { state -> Result<AudioSamples?, SpeechSynthesisError>? in
                    if case .failure(let error) = state.end { return .failure(error) }
                    if let sampleRate = state.sampleRate, !state.pending.isEmpty {
                        var samples: [Float] = []
                        samples.reserveCapacity(min(state.pendingLength, maximumLength))
                        var taken = 0
                        // Take at least one buffer, then more while they fit.
                        repeat {
                            samples += state.pending[taken]
                            taken += 1
                        } while taken < state.pending.count
                            && samples.count + state.pending[taken].count <= maximumLength
                        state.pending.removeFirst(taken)
                        state.pendingLength -= samples.count
                        return .success(AudioSamples(samples, sampleRate: sampleRate))
                    }
                    return state.end == nil ? nil : .success(nil)
                }
                if let result { return result }
                await withCheckedContinuation { continuation in
                    let isReady = state.withLock { state in
                        if state.pending.isEmpty, state.end == nil {
                            state.waiter = continuation
                            return false
                        }
                        return true
                    }
                    if isReady { continuation.resume() }
                }
            }
        }

        func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
            close(with: .success(()))
        }

        func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
            close(with: .success(()))
        }
    }
}
