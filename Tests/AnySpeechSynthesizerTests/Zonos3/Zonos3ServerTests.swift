#if ZONOS3
    import Foundation
    import Testing

    @testable import AnySpeechSynthesizer

    /// Tests that speak with a running ZONOS3 server.
    ///
    /// Set `ZONOS3_SERVER_URL` to run them.
    /// Set `ZONOS3_SAMPLES_DIR` to also keep the speech as WAV files in that directory.
    /// Register the synthetic reference voice as `notebook` to repeat the recorded-voice example.
    @Suite(
        .serialized,
        .timeLimit(.minutes(30)),
        .enabled(if: ProcessInfo.processInfo.environment["ZONOS3_SERVER_URL"] != nil)
    )
    struct Zonos3ServerTests {
        private static let environment = ProcessInfo.processInfo.environment
        private static let woman = "A warm, low-pitched woman in her forties, close to the microphone"
        private static let plain = "The kettle has opinions again, and this time the neighbors can hear them."
        private static let expressive =
            "[soft, exasperated sigh] [whispering conspiratorially] The kettle has opinions again... "
            + "[bursts out laughing] [louder, still laughing] and this time, "
            + "[incredulous emphasis] the neighbors can hear them!"

        private let model: Zonos3SpeechSynthesisModel
        private var synthesizer: SpeechSynthesizer { SpeechSynthesizer(model: model) }

        init() throws {
            let address = try #require(Self.environment["ZONOS3_SERVER_URL"])
            let url = try #require(URL(string: address))
            try #require(url.scheme == "http" || url.scheme == "https")
            try #require(url.host() != nil)
            model = Zonos3SpeechSynthesisModel(baseURL: url)
        }

        private struct Report: Encodable {
            var name: String
            var firstAudioSeconds: Double
            var totalSeconds: Double
            var audioSeconds: Double
            var pieces: Int
        }

        private static func options(_ instructions: String?, seed: UInt32 = 7) -> SynthesisOptions {
            var options = SynthesisOptions()
            options[custom: Zonos3SpeechSynthesisModel.self] = .init(
                instructions: instructions,
                seed: seed,
                maximumDuration: 20
            )
            return options
        }

        /// Records timing and optionally writes a WAV file as the samples arrive.
        private func measure(_ name: String, _ stream: SynthesisStream) async throws {
            var file = try Self.environment["ZONOS3_SAMPLES_DIR"].map { path in
                try #require(!path.isEmpty)
                let directory = URL(filePath: path, directoryHint: .isDirectory)
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                return try StagedAudioFile(destination: directory.appending(path: "\(name).wav"))
            }
            defer { file?.discard() }
            let clock = ContinuousClock()
            let start = clock.now
            var first: Duration?
            var duration = 0.0
            var pieces = 0
            for try await audio in stream {
                first = first ?? clock.now - start
                try #require(audio.samples.channelCount == 1)
                try #require(audio.samples.sampleRate == 44_100)
                try file?.write(audio.makeBuffer())
                duration += audio.duration
                pieces += 1
            }
            let total = clock.now - start
            try #require(duration > 0)
            try file?.replaceDestination()
            file = nil
            let report = Report(
                name: name,
                firstAudioSeconds: try #require(first) / .seconds(1),
                totalSeconds: total / .seconds(1),
                audioSeconds: duration,
                pieces: pieces
            )
            print(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))
        }

        @Test func speaksPlainly() async throws {
            let options = Self.options("\(Self.woman), speaking plainly and evenly.")
            try await measure("plain", synthesizer.streamSynthesis(of: Self.plain, options: options))
        }

        @Test func speaksExpressively() async throws {
            let options = Self.options("\(Self.woman), amused, whispering a secret at first, then laughing out loud.")
            try await measure("expressive", synthesizer.streamSynthesis(of: Self.expressive, options: options))
        }

        /// Uses the synthetic example voice if available, or the first voice on another server.
        @Test func speaksWithARecordedVoice() async throws {
            let voices = try await model.voices()
            guard let voice = voices.first(where: { $0.id == "notebook" }) ?? voices.first else { return }
            try await measure(
                "voice-plain",
                synthesizer.streamSynthesis(of: Self.plain, voice: voice, options: Self.options(nil, seed: 11))
            )
            let options = Self.options("Amused, whispering a secret at first, then laughing out loud.", seed: 11)
            try await measure(
                "voice-expressive",
                synthesizer.streamSynthesis(of: Self.expressive, voice: voice, options: options)
            )
        }

        @Test func speaksATextInPieces() async throws {
            let text = AsyncStream<String> { continuation in
                for piece in ["The kettle has opin", "ions again. ", "This time, the neighbors ", "can hear them."] {
                    continuation.yield(piece)
                }
                continuation.finish()
            }
            let voice = try await model.voices().first
            let options = Self.options(voice == nil ? Self.woman : nil)
            try await measure("pieces", synthesizer.streamSynthesis(of: text, voice: voice, options: options))
        }

        /// A cancelled stream ends promptly, and the server still answers voice requests.
        @Test func cancelsTheServersWork() async throws {
            let synthesizer = synthesizer
            let clock = ContinuousClock()
            let (signal, hasAudio) = AsyncStream.makeStream(of: Void.self, bufferingPolicy: .bufferingOldest(1))
            try await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask {
                    defer { hasAudio.finish() }
                    let text = "This sentence goes on and on, and it is long enough that nobody waits for its end."
                    for try await _ in synthesizer.streamSynthesis(of: text, options: Self.options(Self.woman)) {
                        hasAudio.yield()
                    }
                }
                var iterator = signal.makeAsyncIterator()
                guard await iterator.next() != nil else {
                    // A failure before the first piece must surface here instead of leaving the test waiting.
                    try await group.next()
                    Issue.record("The server returned no audio.")
                    return
                }
                let start = clock.now
                group.cancelAll()
                await #expect(throws: CancellationError.self) { try await group.next() }
                let client = clock.now - start
                _ = try await model.voices()
                let server = clock.now - start
                print("The stream ended after \(client). The server answered the next request after \(server).")
                #expect(client < .seconds(1))
                #expect(server < .seconds(3))
            }
        }
    }
#endif
