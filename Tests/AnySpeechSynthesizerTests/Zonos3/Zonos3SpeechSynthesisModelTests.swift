#if ZONOS3
    import Foundation
    import Synchronization
    import Testing

    @testable import AnySpeechSynthesizer

    /// A URL protocol answers every request in this process, without a network, port, or model.
    @Suite struct Zonos3SpeechSynthesisModelTests {
        private typealias Options = Zonos3SpeechSynthesisModel.CustomSynthesisOptions

        @Test func sendsTheRequestAndStreamsTheAudio() async throws {
            let tone = TestAudio.tone(frameCount: 10_000, sampleRate: 44_100)
            let audio = pcm(tone)
            // A record ends inside the first piece. Split a length and a sample across writes.
            let data = record(audio.prefix(2000)) + record(audio.dropFirst(2000)) + record(Data())
            let stub = StubServer { _ in .framed([data.prefix(2), data[2 ..< 7], data.dropFirst(7)]) }
            let text = "[soft, exasperated sigh]  [whispering conspiratorially] Hello…\n[pause:1.5] [laughs] Hi!"
            var options = SynthesisOptions(rate: 2)
            options[custom: Zonos3SpeechSynthesisModel.self] = .init(
                instructions: "A calm voice.",
                seed: 7,
                temperature: 0.8,
                maximumDuration: 4,
                referenceGuidance: 1,
                instructionGuidance: 2.25,
                tagGuidance: 5,
                topP: 0.7,
                pauses: false
            )

            let synthesizer = SpeechSynthesizer(model: stub.model)
            let pieces = try await TestAudio.collect(
                synthesizer.streamSynthesis(of: text, voice: .init(id: "reader"), options: options)
            )

            #expect(pieces.map(\.samples.frameCount) == [4410, 4410, 1180])
            #expect(pieces.allSatisfy { $0.samples.sampleRate == 44_100 && $0.samples.channelCount == 1 })
            let samples = pieces.flatMap { $0.samples.channels[0] }
            #expect(zip(samples, tone).allSatisfy { abs($0 - $1) < 0.0001 })
            let request = try #require(stub.requests.first)
            #expect(stub.requests.count == 1)
            #expect(request.method == "POST")
            #expect(request.path == "/v1/audio/speech")
            #expect(request.contentType == "application/json")
            let body = try JSONSerialization.jsonObject(with: request.body)
            #expect(
                body as? NSDictionary == [
                    "input": text, "voice": "reader", "instructions": "A calm voice.",
                    "seed": 7, "temperature": 0.8, "max_seconds": 4, "response_format": "framed_pcm",
                    "reference_cfg": 1, "instruction_cfg": 2.25, "tag_cfg": 5, "top_p": 0.7, "pauses": false,
                ]
            )
        }

        @Test func leavesUnsetOptionsToTheServer() async throws {
            let stub = StubServer { _ in .audio([pcm([0, 0.5])]) }
            let synthesizer = SpeechSynthesizer(model: stub.model)
            var options = SynthesisOptions()
            _ = try await synthesizer.synthesize("Hello.")
            options[custom: Zonos3SpeechSynthesisModel.self] = .init()
            _ = try await synthesizer.synthesize("Hello.", options: options)
            #expect(stub.requests.count == 2)
            for request in stub.requests {
                let body = try JSONSerialization.jsonObject(with: request.body)
                #expect(body as? NSDictionary == ["input": "Hello.", "voice": "none", "response_format": "framed_pcm"])
            }
        }

        @Test(arguments: [0.0, 1.0])
        func sendsSamplingLimits(topP: Double) async throws {
            let stub = StubServer { _ in .audio([pcm([0.5])]) }
            var options = SynthesisOptions()
            options[custom: Zonos3SpeechSynthesisModel.self] = .init(
                seed: .max,
                temperature: 0,
                maximumDuration: 600,
                topP: topP,
                pauses: true
            )
            _ = try await SpeechSynthesizer(model: stub.model).synthesize("Hello.", options: options)
            let body = try JSONSerialization.jsonObject(with: #require(stub.requests.first).body)
            #expect(
                body as? NSDictionary == [
                    "input": "Hello.", "voice": "none", "response_format": "framed_pcm", "seed": UInt32.max,
                    "temperature": 0, "max_seconds": 600, "top_p": topP, "pauses": true,
                ]
            )
        }

        @Test func listsTheVoicesOfTheSynthesisModel() async throws {
            let list = """
                {"object": "list", "data": [
                    {"id": "a", "speech": {"task": "recognition"}},
                    {"id": "b", "speech": {"task": "synthesis", "voices": [
                        {"name": "reader", "language": "", "gender": "", "description": ""},
                        {"name": "ono_anna", "language": "ja", "gender": "female"}
                    ]}}
                ]}
                """
            let stub = StubServer { _ in .json(200, list) }
            #expect(
                try await stub.model.voices() == [
                    .init(id: "reader"),
                    .init(id: "ono_anna", languages: [.init(identifier: "ja")], gender: .female),
                ]
            )
            let request = try #require(stub.requests.first)
            #expect(request.method == "GET")
            #expect(request.path == "/v1/models")
        }

        @Test(arguments: [
            (400, #"{"error": {"message": "No voice x.", "param": "voice"}}"#, SpeechSynthesisError.Kind.voiceNotFound),
            (400, #"{"error": {"message": "Bad.", "param": "seed"}}"#, .unsupportedConfiguration),
            (500, "not JSON", .backendFailure),
        ])
        func mapsTheErrorsOfTheServer(status: Int, body: String, kind: SpeechSynthesisError.Kind) async {
            let stub = StubServer { _ in .json(status, body) }
            let task = Task { try await SpeechSynthesizer(model: stub.model).synthesize("Hello.") }
            await TestAudio.expectError(kind, from: task)
        }

        @Test func reportsAServerThatDoesNotRun() async {
            let stub = StubServer { _ in .init(status: nil, ending: .failure) }
            await TestAudio.expectError(.backendFailure, from: Task { try await stub.model.voices() })
        }

        @Test func rejectsMalformedVoiceLists() async {
            let stub = StubServer { _ in .json(200, #"{"data": "broken"}"#) }
            await TestAudio.expectError(.backendFailure, from: Task { try await stub.model.voices() })
        }

        @Test(arguments: [nil, "missing", "nan", "inf", "0", "-1", "1e100", "16777217"] as [String?])
        func rejectsInvalidSampleRates(rate: String?) async throws {
            let stub = StubServer { _ in
                var response = StubServer.Response.audio([pcm([0.5])], ending: .never)
                response.headers["X-Sample-Rate"] = rate
                return response
            }
            await TestAudio.expectError(
                .invalidResult,
                from: Task { try await stub.model.makeExecutor(for: .init(text: SpeechText("Hello."))) }
            )
            try await TestAudio.wait { stub.stopCount == 1 }
        }

        @Test func rejectsNonPCMAudioAndEmptyAudio() async {
            let wrongType = StubServer { _ in
                var response = StubServer.Response.audio([Data("{}".utf8)])
                response.headers["Content-Type"] = "audio/pcm"
                return response
            }
            let empty = StubServer { _ in .audio([]) }
            for stub in [wrongType, empty] {
                await TestAudio.expectError(
                    .invalidResult,
                    from: Task { try await SpeechSynthesizer(model: stub.model).synthesize("Hello.") }
                )
            }
        }

        @Test func cancelsTheRequestForAnOddRecordLength() async throws {
            let stub = StubServer { _ in .framed([Data([3, 0, 0, 0])], ending: .never) }
            let executor = try await stub.model.makeExecutor(for: .init(text: SpeechText("Hello.")))
            await expectError(.invalidResult) { _ = try await executor.next() }
            try await TestAudio.wait { stub.stopCount == 1 }
            withExtendedLifetime(executor) {}
        }

        @Test(arguments: [
            Data(), Data([0]), Data([0, 0]), Data([0, 0, 0]),
            Data([4, 0, 0, 0]), Data([4, 0, 0, 0, 1]), Data([4, 0, 0, 0, 1, 2]),
            Data([254, 255, 255, 255, 1, 2]),
        ])
        func reportsATruncatedLengthOrPayload(tail: Data) async {
            let stub = StubServer { _ in .framed([record(pcm([0.5])) + tail]) }
            await expectError(.backendFailure) {
                _ = try await SpeechSynthesizer(model: stub.model).synthesize("Hello.")
            }
        }

        @Test func aMissingEndMarkerDoesNotReplaceTheDestinationFile() async throws {
            let scratch = try Scratch()
            defer { scratch.remove() }
            let url = scratch.file("speech.wav")
            let original = Data("old".utf8)
            try original.write(to: url)
            // Two complete pieces reach the writer before the connection ends.
            let stub = StubServer { _ in .framed([record(pcm(Array(repeating: 0.25, count: 8820)))]) }
            await expectError(.backendFailure) {
                try await SpeechSynthesizer(model: stub.model).synthesize("Hello.", to: url)
            }
            #expect(try Data(contentsOf: url) == original)
            #expect(try scratch.contents() == ["speech.wav"])
        }

        @Test func reportsATransportFailure() async {
            let broken = StubServer { _ in .audio([pcm([0.5])], ending: .failure) }
            await TestAudio.expectError(
                .backendFailure,
                from: Task { try await SpeechSynthesizer(model: broken.model).synthesize("Hello.") }
            )
        }

        @Test(arguments: [
            Options(temperature: .nan), .init(temperature: -0.01), .init(temperature: 2.01),
            .init(maximumDuration: 0), .init(maximumDuration: 601), .init(maximumDuration: .infinity),
            .init(referenceGuidance: 0.99), .init(referenceGuidance: 5.01), .init(referenceGuidance: .nan),
            .init(instructionGuidance: 0), .init(instructionGuidance: 6), .init(instructionGuidance: .infinity),
            .init(tagGuidance: 0), .init(tagGuidance: 6), .init(tagGuidance: -.infinity),
            .init(topP: -0.1), .init(topP: 1.1), .init(topP: .nan),
        ])
        private func refusesOptionsOutOfRange(custom: Options) async {
            let stub = StubServer { _ in .audio([pcm([0.5])]) }
            var options = SynthesisOptions()
            options[custom: Zonos3SpeechSynthesisModel.self] = custom
            await expectError(.unsupportedConfiguration) {
                _ = try await SpeechSynthesizer(model: stub.model).synthesize("Hello.", options: options)
            }
            #expect(stub.requests.isEmpty)
        }

        @Test func rejectsInvalidOptionsBeforeReadingTheText() async {
            let stub = StubServer { _ in .audio([]) }
            let text = CountingText(base: AsyncThrowingStream { $0.finish() })
            var options = SynthesisOptions()
            options[custom: Zonos3SpeechSynthesisModel.self] = .init(referenceGuidance: 0)
            await expectError(.unsupportedConfiguration) {
                let stream = SpeechSynthesizer(model: stub.model).streamSynthesis(of: text, options: options)
                _ = try await TestAudio.collect(stream)
            }
            #expect(text.requests.value == 0)
            #expect(stub.requests.isEmpty)
        }

        @Test func closesTheConnectionWhenTheReaderStops() async throws {
            let stub = StubServer { _ in .audio([pcm(Array(repeating: 0.1, count: 4410))], ending: .never) }
            for try await _ in SpeechSynthesizer(model: stub.model).streamSynthesis(of: "Hello.") { break }
            try await TestAudio.wait { stub.stopCount == 1 }
        }

        @Test(arguments: [false, true])
        func closesTheConnectionWhenTheTaskIsCancelled(afterFirstPiece: Bool) async throws {
            let stub = StubServer { _ in
                afterFirstPiece
                    ? .audio([pcm(Array(repeating: 0.1, count: 4410))], ending: .never)
                    : .init(status: nil, ending: .never)
            }
            let hasAudio = Shared(false)
            try await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask {
                    for try await _ in SpeechSynthesizer(model: stub.model).streamSynthesis(of: "Hello.") {
                        hasAudio.value = true
                    }
                }
                try await TestAudio.wait { afterFirstPiece ? hasAudio.value : !stub.requests.isEmpty }
                group.cancelAll()
                await #expect(throws: CancellationError.self) { try await group.next() }
            }
            try await TestAudio.wait { stub.stopCount == 1 }
        }
    }

    /// 16-bit little-endian samples.
    private func pcm(_ samples: [Float]) -> Data {
        samples.reduce(into: Data()) { data, sample in
            withUnsafeBytes(of: Int16((sample * 32767).rounded()).littleEndian) { data.append(contentsOf: $0) }
        }
    }

    private func record(_ payload: Data) -> Data {
        withUnsafeBytes(of: UInt32(payload.count).littleEndian) { Data($0) } + payload
    }

    /// A server in this process, which answers the requests of one model.
    private final class StubServer: Sendable {
        struct Request: Sendable {
            var method: String?
            var path: String
            var contentType: String?
            var body: Data
        }

        struct Response: Sendable {
            enum Ending { case success, failure, never }

            /// With no status, the connection fails or stalls before the server sends headers.
            var status: Int?
            var headers: [String: String] = [:]
            var chunks: [Data] = []
            var ending = Ending.success

            static func audio(_ records: [Data], ending: Ending = .success) -> Response {
                var chunks = records.map(record)
                if ending == .success { chunks.append(record(Data())) }
                return .framed(chunks, ending: ending)
            }

            static func framed(_ chunks: [Data], ending: Ending = .success) -> Response {
                let headers = ["Content-Type": "application/x-zonos3-pcm", "X-Sample-Rate": "44100"]
                return Response(status: 200, headers: headers, chunks: chunks, ending: ending)
            }

            static func json(_ status: Int, _ body: String) -> Response {
                Response(status: status, headers: ["Content-Type": "application/json"], chunks: [Data(body.utf8)])
            }
        }

        private struct State {
            var requests: [Request] = []
            var stopCount = 0
        }

        private static let servers = Mutex<[String: StubServer]>([:])

        private let host = "stub-\(UUID().uuidString.lowercased()).test"
        private let state = Mutex(State())
        let respond: @Sendable (Request) -> Response

        init(respond: @escaping @Sendable (Request) -> Response) {
            self.respond = respond
            Self.servers.withLock { $0[host] = self }
        }

        var model: Zonos3SpeechSynthesisModel {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [StubProtocol.self]
            return Zonos3SpeechSynthesisModel(baseURL: URL(string: "http://\(host)")!, configuration: configuration)
        }

        var requests: [Request] { state.withLock { $0.requests } }

        /// The number of requests that ended before the server's answer did.
        var stopCount: Int { state.withLock { $0.stopCount } }

        static func named(_ host: String?) -> StubServer? { servers.withLock { $0[host ?? ""] } }

        func receive(_ request: Request) -> Response {
            state.withLock { $0.requests.append(request) }
            return respond(request)
        }

        func stop() { state.withLock { $0.stopCount += 1 } }
    }

    private final class StubProtocol: URLProtocol {
        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            guard let client, let url = request.url, let server = StubServer.named(url.host()) else {
                client?.urlProtocol(self, didFailWithError: URLError(.cannotFindHost))
                return
            }
            var body = request.httpBody ?? Data()
            if let stream = request.httpBodyStream {
                stream.open()
                defer { stream.close() }
                var buffer = [UInt8](repeating: 0, count: 4096)
                while case let count = stream.read(&buffer, maxLength: buffer.count), count > 0 {
                    body.append(contentsOf: buffer[..<count])
                }
            }
            let response = server.receive(
                .init(
                    method: request.httpMethod,
                    path: url.path(),
                    contentType: request.value(forHTTPHeaderField: "Content-Type"),
                    body: body
                )
            )
            if let status = response.status {
                let head = HTTPURLResponse(
                    url: url,
                    statusCode: status,
                    httpVersion: "HTTP/1.1",
                    headerFields: response.headers
                )!
                client.urlProtocol(self, didReceive: head, cacheStoragePolicy: .notAllowed)
            }
            for chunk in response.chunks { client.urlProtocol(self, didLoad: chunk) }
            switch response.ending {
            case .success: client.urlProtocolDidFinishLoading(self)
            case .failure: client.urlProtocol(self, didFailWithError: URLError(.networkConnectionLost))
            case .never: break
            }
        }

        override func stopLoading() {
            StubServer.named(request.url?.host())?.stop()
        }
    }
#endif
