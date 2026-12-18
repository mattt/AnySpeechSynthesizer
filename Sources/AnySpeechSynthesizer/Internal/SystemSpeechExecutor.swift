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
///
/// These facts about the marker callback of `write(_:toBufferCallback:toMarkerCallback:)`
/// are measurements on the same system:
///
/// - The callback runs on the main thread, as the buffer callback does.
/// - A marker's `textRange` is in UTF-16 code units of the utterance's string. For SSML, that is the SSML source.
///   For a string with a combining mark, the range counted the composed character,
///   so the model gives the system a composed string. See ``NormalizedText``.
/// - A marker's `byteSampleOffset` counts bytes of audio from the start of the current part,
///   and a new part starts after each buffer with no frames.
/// - A marker can arrive before the buffer that has its audio, or just after it.
/// - Most markers are for words. The system also sends some markers for sentences, with the same callback.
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

    /// The utterance's text, to convert the ranges of the markers to the request's text.
    private let text: NormalizedText?

    /// Creates an executor.
    ///
    /// - Parameters:
    ///   - utterance: The utterance to speak.
    ///     With `nil`, the executor starts no synthesizer, and a test gives audio to the ``queue``.
    ///   - text: The utterance's text with the places of its characters in the request's text,
    ///     or `nil` when the two are the same.
    init(utterance: AVSpeechUtterance?, text: NormalizedText? = nil) {
        state = Mutex(State(utterance: utterance))
        self.text = text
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
            } toMarkerCallback: { markers in
                queue.append(markers)
            }
            state.synthesizer = synthesizer
        }
    }

    /// The system reports the first marker before the audio of its word or just after it,
    /// and for some utterances it reports none.
    var mayReportWordMarkers: Bool { true }

    func takeWordMarkers() -> [SpeechSynthesisWordMarker]? {
        guard let markers = queue.takeMarkers() else { return nil }
        guard let text else { return markers }
        return markers.map { SpeechSynthesisWordMarker(textRange: text.originalRange(of: $0.textRange), time: $0.time) }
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

        /// The duration of the audio that the system has delivered, in seconds.
        var duration = 0.0
        /// The duration of the audio before the current part, in seconds.
        var partStart = 0.0
        /// The format of the current part's audio, when a buffer of the part has arrived.
        var partFormat: (sampleRate: Double, bytesPerFrame: Int)?
        /// The markers of the current part that arrived before its audio, with their offsets in bytes.
        var early: [(textRange: Range<Int>, byteOffset: Int)] = []
        /// Whether the system has called the marker callback for this utterance.
        var hasMarkers = false
        /// The markers that are not taken yet.
        var markers: [SpeechSynthesisWordMarker] = []
        /// The text range of the newest marker.
        var newestRange: Range<Int>?

        /// Gives a time to each marker that arrived before the audio of its part.
        mutating func resolveEarlyMarkers() {
            for marker in early {
                markers.append(
                    SpeechSynthesisWordMarker(textRange: marker.textRange, time: time(of: marker.byteOffset))
                )
            }
            early = []
        }

        /// The time of an offset in the current part. A part with no audio has all its markers at its start.
        func time(of byteOffset: Int) -> Double {
            guard let partFormat else { return partStart }
            return partStart + Double(byteOffset / partFormat.bytesPerFrame) / partFormat.sampleRate
        }

        /// Counts a buffer of the system's audio, and starts a new part when the system does.
        mutating func count(frameCount: Int, format: AVAudioFormat) {
            guard frameCount > 0 else {
                // A buffer with no frames ends a part. The offsets of the markers start again from 0.
                resolveEarlyMarkers()
                partStart = duration
                partFormat = nil
                return
            }
            if let partFormat, partFormat.sampleRate != format.sampleRate {
                // A new sample rate is a new voice, whose markers count from its first frame.
                partStart = duration
                self.partFormat = nil
            }
            if partFormat == nil {
                let bytesPerFrame = max(Int(format.streamDescription.pointee.mBytesPerFrame), 1)
                partFormat = (format.sampleRate, bytesPerFrame)
                resolveEarlyMarkers()
            }
            duration += Double(frameCount) / format.sampleRate
        }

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
            guard state.end == nil else { return [] }
            state.count(frameCount: mono.count, format: buffer.format)
            guard !mono.isEmpty else { return [] }
            state.pending.append(AudioSamples(mono, sampleRate: samples.sampleRate))
            return state.takeWaiters()
        }
        for waiter in waiters { waiter.resume() }
    }

    /// Adds markers from the system. Runs on the system's callback thread.
    ///
    /// The queue keeps the markers for words.
    /// The system can send two markers with one range, as it does for an emoji; the queue keeps the first.
    func append(_ markers: [AVSpeechSynthesisMarker]) {
        state.withLock { state in
            guard state.end == nil else { return }
            state.hasMarkers = true
            for marker in markers where marker.mark == .word && marker.textRange.location != NSNotFound {
                let range = marker.textRange.location ..< marker.textRange.location + marker.textRange.length
                guard range != state.newestRange else { continue }
                state.newestRange = range
                let byteOffset = max(Int(marker.byteSampleOffset), 0)
                if state.partFormat == nil, byteOffset > 0 {
                    state.early.append((range, byteOffset))
                } else {
                    state.markers.append(SpeechSynthesisWordMarker(textRange: range, time: state.time(of: byteOffset)))
                }
            }
        }
    }

    /// Returns the markers that have a time and are not taken yet, and removes them.
    ///
    /// - Returns: The markers, or `nil` when the system has not called the marker callback for this utterance.
    ///   The system does not report markers for every utterance:
    ///   on macOS 26, some utterances of a test run had none, and later ones with the same voice had them.
    func takeMarkers() -> [SpeechSynthesisWordMarker]? {
        state.withLock { state in
            guard state.hasMarkers else { return nil }
            defer { state.markers = [] }
            return state.markers
        }
    }

    /// Ends the audio. The first end is the one that counts.
    func close(with end: End) {
        let waiters = state.withLock { state -> [CheckedContinuation<Void, Never>] in
            if state.end == nil {
                state.end = end
                state.resolveEarlyMarkers()
            }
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
