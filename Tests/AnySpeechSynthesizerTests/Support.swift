import AVFoundation
import Foundation
import Synchronization
import Testing

@testable import AnySpeechSynthesizer

/// Signals and measurements for tests. No test reads a recording.
enum TestAudio {
    /// A sine tone with a peak of 0.5.
    static func tone(frameCount: Int, sampleRate: Double, frequency: Double = 220) -> [Float] {
        (0 ..< frameCount).map { frame in
            Float(0.5 * sin(2 * Double.pi * frequency * Double(frame) / sampleRate))
        }
    }

    /// The samples of each channel of a deinterleaved Float32 buffer.
    static func channels(_ buffer: AVAudioPCMBuffer) -> [[Float]] {
        PCM.floatSamples(from: buffer).channels
    }

    /// A deinterleaved Float32 buffer with one channel.
    static func buffer(_ samples: [Float], sampleRate: Double) throws -> AVAudioPCMBuffer {
        try SynthesizedAudio(samples: AudioSamples(samples, sampleRate: sampleRate), framePosition: 0).makeBuffer()
    }

    /// Waits for a task to end, and returns its result.
    ///
    /// A task that does not end in time is a failure of the test.
    /// The function then cancels the task, so that the test ends too.
    static func result<Success: Sendable>(
        of task: Task<Success, any Error>,
        within duration: Duration = .seconds(10),
        sourceLocation: SourceLocation = #_sourceLocation
    ) async -> Result<Success, any Error> {
        let deadline = Task {
            try await Task.sleep(for: duration)
            Issue.record("The task did not end in \(duration).", sourceLocation: sourceLocation)
            task.cancel()
        }
        defer { deadline.cancel() }
        return await task.result
    }

    /// Requires that a task ends in time with a ``SpeechSynthesisError`` of one kind.
    static func expectError<Success: Sendable>(
        _ kind: SpeechSynthesisError.Kind,
        from task: Task<Success, any Error>,
        sourceLocation: SourceLocation = #_sourceLocation
    ) async {
        switch await result(of: task, sourceLocation: sourceLocation) {
        case .success:
            Issue.record("No error was thrown; expected \(kind).", sourceLocation: sourceLocation)
        case .failure(let error as SpeechSynthesisError):
            #expect(error.kind == kind, "\(error.message)", sourceLocation: sourceLocation)
        case .failure(let error):
            Issue.record("Expected \(kind); the error is \(error).", sourceLocation: sourceLocation)
        }
    }

    /// Waits until a condition is true, and records an issue when it is not true in time.
    static func wait(
        for duration: Duration = .seconds(10),
        sourceLocation: SourceLocation = #_sourceLocation,
        until condition: () -> Bool
    ) async throws {
        let clock = ContinuousClock()
        let deadline = clock.now + duration
        while !condition() {
            guard clock.now < deadline else {
                Issue.record("The condition was not true in \(duration).", sourceLocation: sourceLocation)
                return
            }
            try await Task.sleep(for: .milliseconds(5))
        }
    }

    /// The root mean square of samples.
    static func level(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        return (samples.reduce(0) { $0 + $1 * $1 } / Float(samples.count)).squareRoot()
    }

    /// The largest absolute value of samples.
    static func peak(_ samples: [Float]) -> Float {
        samples.reduce(0) { max($0, abs($1)) }
    }

    /// Reads a whole audio file as deinterleaved Float32 samples.
    static func read(_ url: URL) throws -> (channels: [[Float]], sampleRate: Double) {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let capacity = AVAudioFrameCount(max(file.length, 1))
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: capacity))
        if file.length > 0 { try file.read(into: buffer) }
        return (channels(buffer), file.processingFormat.sampleRate)
    }

    /// Collects every piece of a stream.
    static func collect(_ stream: SynthesisStream) async throws -> [SynthesizedAudio] {
        var pieces: [SynthesizedAudio] = []
        for try await audio in stream { pieces.append(audio) }
        return pieces
    }
}

/// A directory for one test's files, inside the system's temporary directory.
struct Scratch {
    let directory: URL

    init() throws {
        directory = FileManager.default.temporaryDirectory
            .appending(path: "AnySpeechSynthesizerTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    func file(_ name: String) -> URL { directory.appending(path: name) }

    /// The names of all files in the directory, including hidden ones.
    func contents() throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
    }

    func remove() { try? FileManager.default.removeItem(at: directory) }
}

/// An error that only a test's model throws.
struct FakeEngineError: Error, Equatable {
    var code = 7
}

/// A model that returns the audio that a test gives it, and records how the synthesizer uses it.
struct FakeModel: SpeechSynthesisModel {
    struct CustomSynthesisOptions: AnySpeechSynthesizer.CustomSynthesisOptions {
        var tone: String?
    }

    /// What the synthesizer did with a model's executors.
    final class Log: Sendable {
        struct Counts {
            var requests: [SpeechSynthesisRequest] = []
            var nextCalls = 0
            var released = 0
            var blocked = 0
        }

        let counts = Mutex(Counts())

        var requests: [SpeechSynthesisRequest] { counts.withLock { $0.requests } }
        var nextCalls: Int { counts.withLock { $0.nextCalls } }
        var released: Int { counts.withLock { $0.released } }
        /// The number of calls that wait until their task is cancelled.
        var blocked: Int { counts.withLock { $0.blocked } }
    }

    /// The pieces that each executor returns, in order.
    var pieces: [AudioSamples]
    var capabilities = SpeechSynthesisCapabilities()
    /// The error that an executor throws after its pieces, in place of the end.
    var failure: FakeEngineError?
    /// The time that each call to an executor takes.
    var delay: Duration?
    /// The number of pieces after which an executor's call does not return until its task is cancelled.
    var blocksAfter: Int?
    /// The word markers that an executor reports after each of its calls, or `nil` for a model that gives none.
    /// The element after the last piece's is for the call that returns the end.
    var markers: [[SpeechSynthesisWordMarker]]?
    /// The number of calls to an executor after which it first says that it has markers.
    /// Before that, it returns `nil` for them, as an engine does that has not reported a marker yet.
    var callsWithoutMarkers = 0
    /// The pieces and the markers for one request, for a model whose audio depends on the text.
    var speech:
        (@Sendable (SpeechSynthesisRequest) -> (pieces: [AudioSamples], markers: [[SpeechSynthesisWordMarker]]?))?
    let log = Log()

    /// A model whose executor returns a number of pieces of a tone.
    init(pieceCount: Int = 3, pieceLength: Int = 1_000, sampleRate: Double = 24_000) {
        let tone = TestAudio.tone(frameCount: pieceCount * pieceLength, sampleRate: sampleRate)
        pieces = (0 ..< pieceCount).map { index in
            AudioSamples(Array(tone[index * pieceLength ..< (index + 1) * pieceLength]), sampleRate: sampleRate)
        }
    }

    /// All of the model's samples, in one array.
    var samples: [Float] { pieces.flatMap { $0.channels[0] } }

    func voices() async throws -> [SpeechSynthesizer.Voice] {
        [SpeechSynthesizer.Voice(id: "one"), SpeechSynthesizer.Voice(id: "two", name: "Two")]
    }

    func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
        log.counts.withLock { $0.requests.append(request) }
        if let voice = request.voice, !["one", "two"].contains(voice.id) {
            throw SpeechSynthesisError.voiceNotFound("The model has no voice with the identifier \(voice.id).")
        }
        let speech = speech?(request)
        let executor = Executor(
            pieces: speech?.pieces ?? pieces,
            failure: failure,
            delay: delay,
            blocksAfter: blocksAfter,
            log: log
        )
        executor.markers = speech.map(\.markers) ?? markers
        executor.callsWithoutMarkers = callsWithoutMarkers
        return executor
    }

    final class Executor: SpeechSynthesisExecutor {
        let pieces: [AudioSamples]
        let failure: FakeEngineError?
        let delay: Duration?
        let blocksAfter: Int?
        let log: Log
        let index = Mutex(0)
        nonisolated(unsafe) var markers: [[SpeechSynthesisWordMarker]]?
        nonisolated(unsafe) var callsWithoutMarkers = 0

        var mayReportWordMarkers: Bool { markers != nil && callsWithoutMarkers > 0 }

        func takeWordMarkers() -> [SpeechSynthesisWordMarker]? {
            guard let markers else { return nil }
            // The synthesizer calls this method after a call to `next()`, so the index is one more than the call's.
            let call = index.withLock { $0 } - 1
            guard call >= callsWithoutMarkers else { return nil }
            return markers.indices.contains(call) ? markers[call] : []
        }

        init(pieces: [AudioSamples], failure: FakeEngineError?, delay: Duration?, blocksAfter: Int?, log: Log) {
            self.pieces = pieces
            self.failure = failure
            self.delay = delay
            self.blocksAfter = blocksAfter
            self.log = log
        }

        deinit {
            log.counts.withLock { $0.released += 1 }
        }

        func next() async throws -> AudioSamples? {
            log.counts.withLock { $0.nextCalls += 1 }
            if let delay { try await Task.sleep(for: delay) }
            let index = index.withLock { index in
                defer { index += 1 }
                return index
            }
            if index == blocksAfter {
                log.counts.withLock { $0.blocked += 1 }
                try await Task.sleep(for: .seconds(3_600))
            }
            if index < pieces.count { return pieces[index] }
            if let failure { throw failure }
            return nil
        }
    }
}

/// An audio output that a test controls. It plays no sound.
final class FakeOutput: SpeechOutput, Sendable {
    /// What the output does with a buffer.
    enum Behavior {
        /// The output reports each buffer as played when it is scheduled.
        case plays
        /// The output reports nothing, as if the buffers wait in a device that is slow.
        case holds
        /// The output plays, then reports an interruption at the buffer with this index.
        case interrupts(at: Int)
        /// The output plays, then stops at the buffer with this index and reports nothing more.
        case halts(at: Int)
    }

    struct State {
        var format: AVAudioFormat?
        var record: PlaybackRecord?
        var scheduled: [Int] = []
        var stopCount = 0
        var isRunning = false
    }

    let behavior: Behavior
    let state = Mutex<State>(State())

    init(_ behavior: Behavior = .plays) {
        self.behavior = behavior
    }

    var sampleRate: Double? { state.withLock { $0.format?.sampleRate } }
    var scheduled: [Int] { state.withLock { $0.scheduled } }
    var stopCount: Int { state.withLock { $0.stopCount } }
    var isRunning: Bool { state.withLock { $0.isRunning } }

    func start(format: AVAudioFormat, record: PlaybackRecord) throws {
        state.withLock { state in
            state.format = format
            state.record = record
            state.isRunning = true
        }
    }

    func schedule(_ buffer: AVAudioPCMBuffer) {
        let frameCount = Int(buffer.frameLength)
        let (index, record) = state.withLock { state in
            state.scheduled.append(frameCount)
            return (state.scheduled.count - 1, state.record)
        }
        switch behavior {
        case .plays:
            record?.played(frameCount: frameCount)
        case .holds:
            break
        case .interrupts(let last):
            if index < last {
                record?.played(frameCount: frameCount)
            } else {
                state.withLock { $0.isRunning = false }
                record?.interrupted("The test interrupted the output.")
            }
        case .halts(let last):
            if index >= last { state.withLock { $0.isRunning = false } }
            // An engine that stops calls back for the buffers that it discards.
            record?.played(frameCount: frameCount)
        }
    }

    func stop() {
        state.withLock { state in
            state.stopCount += 1
            state.isRunning = false
        }
    }

    /// Reports an interruption, as an engine does when the output device changes.
    func interrupt() {
        let record = state.withLock { state in
            state.isRunning = false
            return state.record
        }
        record?.interrupted("The test interrupted the output.")
    }

    /// Stops the output with no report and no callback.
    func halt() {
        state.withLock { $0.isRunning = false }
    }

    /// Reports every scheduled buffer as played.
    func playAll() {
        let (frameCount, record) = state.withLock { ($0.scheduled.reduce(0, +), $0.record) }
        record?.played(frameCount: frameCount)
    }
}

/// A task executor that runs its jobs one at a time on a queue.
///
/// A test that runs code on ``queue`` knows that no job of a task with this executor runs at the same time.
final class SerialTaskExecutor: TaskExecutor {
    let queue = DispatchQueue(label: "AnySpeechSynthesizerTests.SerialTaskExecutor")

    func enqueue(_ job: consuming ExecutorJob) {
        let job = UnownedJob(job)
        queue.async { job.runSynchronously(on: self.asUnownedTaskExecutor()) }
    }
}

/// Requires that an operation throws a ``SpeechSynthesisError`` of one kind.
func expectError(
    _ kind: SpeechSynthesisError.Kind,
    sourceLocation: SourceLocation = #_sourceLocation,
    _ operation: () async throws -> Void
) async {
    do {
        try await operation()
        Issue.record("No error was thrown; expected \(kind).", sourceLocation: sourceLocation)
    } catch let error as SpeechSynthesisError {
        #expect(error.kind == kind, "\(error.message)", sourceLocation: sourceLocation)
    } catch {
        Issue.record("Expected \(kind); the error is \(error).", sourceLocation: sourceLocation)
    }
}

/// A value that a test sets from any task.
final class Shared<Value: Sendable>: Sendable {
    private let storage: Mutex<Value>
    init(_ value: Value) { storage = Mutex(value) }
    var value: Value {
        get { storage.withLock { $0 } }
        set { storage.withLock { $0 = newValue } }
    }
    func add(_ amount: Value) where Value == Int { storage.withLock { $0 += amount } }
    func update(_ change: (inout Value) -> Void) { storage.withLock { change(&$0) } }
}

/// A text in pieces that counts the elements that its reader has asked for.
///
/// The reader asks for an element only after it has kept the element before,
/// so a count of `n + 1` says that the reader has the first `n` elements.
struct CountingText: AsyncSequence, Sendable {
    typealias Element = String

    let base: AsyncThrowingStream<String, any Error>
    let requests = Shared(0)

    struct AsyncIterator: AsyncIteratorProtocol {
        var base: AsyncThrowingStream<String, any Error>.AsyncIterator
        let requests: Shared<Int>

        mutating func next() async throws -> String? {
            requests.add(1)
            return try await base.next()
        }
    }

    func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(base: base.makeAsyncIterator(), requests: requests)
    }
}
