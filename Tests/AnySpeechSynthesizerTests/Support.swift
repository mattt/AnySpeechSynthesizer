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
        }

        let counts = Mutex(Counts())

        var requests: [SpeechSynthesisRequest] { counts.withLock { $0.requests } }
        var nextCalls: Int { counts.withLock { $0.nextCalls } }
        var released: Int { counts.withLock { $0.released } }
    }

    /// The pieces that each executor returns, in order.
    var pieces: [AudioSamples]
    var capabilities = SpeechSynthesisCapabilities()
    /// The error that an executor throws after its pieces, in place of the end.
    var failure: FakeEngineError?
    /// The time that each call to an executor takes.
    var delay: Duration?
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
        return Executor(pieces: pieces, failure: failure, delay: delay, log: log)
    }

    final class Executor: SpeechSynthesisExecutor {
        let pieces: [AudioSamples]
        let failure: FakeEngineError?
        let delay: Duration?
        let log: Log
        let index = Mutex(0)

        init(pieces: [AudioSamples], failure: FakeEngineError?, delay: Duration?, log: Log) {
            self.pieces = pieces
            self.failure = failure
            self.delay = delay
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
            if index < pieces.count { return pieces[index] }
            if let failure { throw failure }
            return nil
        }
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
