#if ZONOS3
    import Foundation

    /// A model that streams speech from a ZONOS3 server.
    ///
    /// Build the package with the `ZONOS3` trait and start a server,
    /// such as `scripts/zonos3_server.py` for the 3-bit version of ZONOS3-Small.
    /// The server loads the weights.
    /// Each request sends the text, the voice identifier, and any custom options to ``baseURL``.
    ///
    /// ```swift
    /// var options = SynthesisOptions()
    /// options[custom: Zonos3SpeechSynthesisModel.self] = .init(
    ///     instructions: "A warm, low-pitched woman, amused and close to the microphone.",
    ///     seed: 7
    /// )
    /// let synthesizer = SpeechSynthesizer(model: Zonos3SpeechSynthesisModel())
    /// let text = "[soft, exasperated sigh] [whispering conspiratorially] The kettle has opinions again."
    /// try await synthesizer.speak(text, options: options)
    /// ```
    ///
    /// Write cues such as `[laughs]` and `[pause:1.5]` in plain text.
    /// The model sends the text unchanged and lets the server interpret the cues.
    /// ZONOS3 infers the language from the text.
    /// It ignores ``SynthesisOptions/language``, ``SynthesisOptions/rate``, and ``SynthesisOptions/pitch``.
    ///
    /// Use ``voices()`` to list the reference recordings on the server.
    /// When text arrives in pieces, the synthesizer sends separate requests for successive sentences.
    /// It keeps cues of up to 80 characters between brackets in one request.
    /// Without a voice or seed, the speaker can change between sentences.
    public struct Zonos3SpeechSynthesisModel: SpeechSynthesisModel, WholeStringModel {
        var keepsBracketedCues: Bool { true }

        /// The model reports itself as available without contacting the server.
        public typealias UnavailableReason = Never

        /// Options for the voice, delivery, and sampling of ZONOS3.
        ///
        /// Every option defaults to `nil`, which leaves the field out of the request.
        /// The defaults below are those of `scripts/zonos3_server.py`.
        /// A number outside its range causes an error of the kind
        /// ``SpeechSynthesisError/Kind/unsupportedConfiguration`` before the request is sent.
        public struct CustomSynthesisOptions: AnySpeechSynthesizer.CustomSynthesisOptions {
            /// A description of the voice, delivery, or recording.
            public var instructions: String?

            /// The sampling seed, which the server chooses for each request by default.
            ///
            /// To repeat a reading, keep the seed, weights, and server settings the same.
            /// Even changing the server's `--slots` value can change the speech.
            public var seed: UInt32?

            /// The sampling temperature, from 0 through 2. The server uses 0.75 by default.
            public var temperature: Double?

            /// The limit on speech per request in seconds, greater than 0 and at most 600.
            /// By default, the server chooses a limit based on the length of the text.
            public var maximumDuration: Double?

            /// The guidance scale for the reference recording, from 1 through 5.
            /// A value of 1 disables this guidance. The server uses 1.4 by default.
            public var referenceGuidance: Double?

            /// The guidance scale for ``instructions``, from 1 through 5.
            /// A value of 1 disables this guidance. The server uses 2 by default.
            public var instructionGuidance: Double?

            /// The guidance scale for cues in brackets, from 1 through 5.
            /// A value of 1 disables this guidance. The server uses 1.5 by default.
            public var tagGuidance: Double?

            /// The cumulative probability threshold for nucleus sampling, from 0 through 1.
            /// The server uses 0.5 by default. A value of 0 selects the most likely token.
            public var topP: Double?

            /// Whether to restrict pauses of 0.35 seconds or longer to explicit pause tags.
            ///
            /// The server enables this mode by default.
            /// A tag for a pause of at least 0.35 seconds, such as `[pause:1.5]`,
            /// also enables the mode when this option is `false`.
            public var pauses: Bool?

            /// Creates custom options.
            ///
            /// - Parameters:
            ///   - instructions: A description of the voice, the delivery, or the recording.
            ///   - seed: The sampling seed.
            ///   - temperature: The sampling temperature.
            ///   - maximumDuration: The limit on speech per request, in seconds.
            ///   - referenceGuidance: The guidance scale for the reference recording.
            ///   - instructionGuidance: The guidance scale for the instructions.
            ///   - tagGuidance: The guidance scale for cues in brackets.
            ///   - topP: The cumulative probability threshold for nucleus sampling.
            ///   - pauses: Whether to restrict long pauses to explicit tags.
            public init(
                instructions: String? = nil,
                seed: UInt32? = nil,
                temperature: Double? = nil,
                maximumDuration: Double? = nil,
                referenceGuidance: Double? = nil,
                instructionGuidance: Double? = nil,
                tagGuidance: Double? = nil,
                topP: Double? = nil,
                pauses: Bool? = nil
            ) {
                self.instructions = instructions
                self.seed = seed
                self.temperature = temperature
                self.maximumDuration = maximumDuration
                self.referenceGuidance = referenceGuidance
                self.instructionGuidance = instructionGuidance
                self.tagGuidance = tagGuidance
                self.topP = topP
                self.pauses = pauses
            }

            /// Checks the ranges before the model sends a request or the command reads standard input.
            package func validate() throws {
                if let temperature, !(0 ... 2).contains(temperature) {
                    throw SpeechSynthesisError.unsupportedConfiguration("The temperature must be from 0 through 2.")
                }
                if let maximumDuration, !(maximumDuration > 0 && maximumDuration <= 600) {
                    throw SpeechSynthesisError.unsupportedConfiguration(
                        "The maximum duration must be greater than 0 and at most 600 seconds."
                    )
                }
                for (name, scale) in [
                    ("reference", referenceGuidance),
                    ("instruction", instructionGuidance),
                    ("tag", tagGuidance),
                ] {
                    if let scale, !(1 ... 5).contains(scale) {
                        throw SpeechSynthesisError.unsupportedConfiguration(
                            "The \(name) guidance scale must be from 1 through 5."
                        )
                    }
                }
                if let topP, !(0 ... 1).contains(topP) {
                    throw SpeechSynthesisError.unsupportedConfiguration("The value of topP must be from 0 through 1.")
                }
            }
        }

        /// The address of `scripts/zonos3_server.py` with its default port.
        public static let defaultBaseURL = URL(string: "http://127.0.0.1:8093")!

        /// The address of the server.
        public let baseURL: URL

        private let session: URLSession

        /// Creates a model without using the network.
        ///
        /// - Parameter baseURL: The address of the server.
        public init(baseURL: URL = defaultBaseURL) {
            self.init(baseURL: baseURL, configuration: .ephemeral)
        }

        /// Creates a model with a specific session configuration for tests.
        init(baseURL: URL, configuration: URLSessionConfiguration) {
            configuration.urlCache = nil
            // The first request after the server loads the weights can take minutes to return audio.
            configuration.timeoutIntervalForRequest = 600
            self.baseURL = baseURL
            session = URLSession(configuration: configuration)
        }

        /// The attribution and license of ZONOS3.
        public var attribution: String? {
            "ZONOS3. Copyright 2026 Zyphra, Inc. Licensed under the Apache License, Version 2.0."
        }

        /// Returns the reference voices registered with the server.
        ///
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/backendFailure``
        ///   when the server does not answer.
        public func voices() async throws -> [SpeechSynthesizer.Voice] {
            let request = URLRequest(url: baseURL.appending(path: "v1/models"))
            let (bytes, response) = try await send(request)
            guard response.statusCode == 200 else { throw await error(for: response, body: bytes) }
            let list: ModelList
            do {
                list = try JSONDecoder().decode(ModelList.self, from: await bytes.collect(upTo: 1 << 20))
            } catch {
                throw failure(error, at: "The server's list of models is not valid.")
            }
            return list.data.compactMap(\.speech)
                .filter { $0.task == "synthesis" }
                .flatMap { $0.voices ?? [] }
                .map { voice in
                    SpeechSynthesizer.Voice(
                        id: voice.name,
                        languages: voice.language.flatMap { $0.isEmpty ? nil : [Locale.Language(identifier: $0)] }
                            ?? [],
                        gender: voice.gender.flatMap(SpeechSynthesizer.Voice.Gender.init(rawValue:))
                    )
                }
        }

        /// Sends the request and returns an executor when the server has the first audio.
        ///
        /// - Throws: A ``SpeechSynthesisError`` of the kind
        ///   ``SpeechSynthesisError/Kind/unsupportedConfiguration`` for a custom option that is out of range
        ///   or a request that the server refuses,
        ///   ``SpeechSynthesisError/Kind/voiceNotFound`` for a voice that the server does not have,
        ///   ``SpeechSynthesisError/Kind/invalidResult`` for an invalid audio format,
        ///   or ``SpeechSynthesisError/Kind/backendFailure`` when the server does not answer.
        public func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
            try request.validate(for: capabilities)
            let options = request.options[custom: Self.self]
            try options?.validate()
            var message = URLRequest(url: baseURL.appending(path: "v1/audio/speech"))
            message.httpMethod = "POST"
            message.setValue("application/json", forHTTPHeaderField: "Content-Type")
            let encoder = JSONEncoder()
            encoder.outputFormatting = .sortedKeys
            message.httpBody = try encoder.encode(
                SpeechBody(
                    input: request.text.string,
                    voice: request.voice?.id ?? "none",
                    instructions: options?.instructions,
                    seed: options?.seed,
                    temperature: options?.temperature,
                    maximumDuration: options?.maximumDuration,
                    referenceGuidance: options?.referenceGuidance,
                    instructionGuidance: options?.instructionGuidance,
                    tagGuidance: options?.tagGuidance,
                    topP: options?.topP,
                    pauses: options?.pauses
                )
            )
            let (bytes, response) = try await send(message)
            guard response.statusCode == 200 else { throw await error(for: response, body: bytes) }
            guard response.mimeType == "application/x-zonos3-pcm" else {
                bytes.task.cancel()
                throw SpeechSynthesisError.invalidResult("The server did not return framed PCM audio.")
            }
            guard let rate = response.value(forHTTPHeaderField: "X-Sample-Rate").flatMap(Double.init),
                (1 ... PCM.maximumSampleRate).contains(rate)
            else {
                bytes.task.cancel()
                throw SpeechSynthesisError.invalidResult("The server did not return a valid sample rate.")
            }
            return Zonos3SpeechExecutor(bytes: bytes, sampleRate: rate)
        }

        private func send(_ request: URLRequest) async throws -> (URLSession.AsyncBytes, HTTPURLResponse) {
            do {
                let (bytes, response) = try await session.bytes(for: request)
                guard let response = response as? HTTPURLResponse else {
                    bytes.task.cancel()
                    throw URLError(.badServerResponse)
                }
                return (bytes, response)
            } catch {
                throw failure(error, at: "The ZONOS3 server did not respond.")
            }
        }

        /// Maps the server's HTTP status and error detail to a synthesis error.
        private func error(for response: HTTPURLResponse, body: URLSession.AsyncBytes) async -> any Error {
            let data: Data
            do {
                data = try await body.collect(upTo: 1 << 16)
            } catch {
                return failure(error, at: "The server's answer ended early.")
            }
            let detail = try? JSONDecoder().decode(ErrorBody.self, from: data).error
            let message = detail?.message ?? "The server returned HTTP status \(response.statusCode)."
            switch (response.statusCode, detail?.param) {
            case (400, "voice"): return SpeechSynthesisError.voiceNotFound(message)
            case (400, _): return SpeechSynthesisError.unsupportedConfiguration(message)
            default: return SpeechSynthesisError(kind: .backendFailure, message: message)
            }
        }
    }

    extension Zonos3SpeechSynthesisModel: SettingsCheckingModel {
        /// Rejects invalid options before waiting for text that arrives in pieces.
        func checkSettings(of request: SpeechSynthesisRequest) throws {
            try request.options[custom: Self.self]?.validate()
        }
    }

    /// Returns the samples of one response as they arrive.
    private actor Zonos3SpeechExecutor: SpeechSynthesisExecutor {
        private var iterator: URLSession.AsyncBytes.Iterator
        private let task: URLSessionDataTask
        private let sampleRate: Double
        private var remainingBytes: UInt32 = 0
        private var finished = false

        init(bytes: URLSession.AsyncBytes, sampleRate: Double) {
            iterator = bytes.makeAsyncIterator()
            task = bytes.task
            self.sampleRate = sampleRate
        }

        /// Closes the connection, which stops the server's work for a reader that leaves early.
        deinit {
            task.cancel()
        }

        /// Returns a tenth of a second of audio, or less at the end.
        func next() async throws -> AudioSamples? {
            guard !finished else { return nil }
            var iterator = iterator
            defer { self.iterator = iterator }
            let pieceLength = max(1, Int(sampleRate / 10))
            var samples: [Float] = []
            samples.reserveCapacity(pieceLength)
            do {
                try Task.checkCancellation()
                while samples.count < pieceLength {
                    if remainingBytes == 0 {
                        remainingBytes = try await recordLength(from: &iterator)
                        if remainingBytes == 0 {
                            finished = true
                            break
                        }
                    }
                    guard let low = try await iterator.next(isolation: #isolation),
                        let high = try await iterator.next(isolation: #isolation)
                    else {
                        throw URLError(.cannotDecodeContentData)
                    }
                    remainingBytes -= 2
                    samples.append(Float(Int16(bitPattern: UInt16(high) << 8 | UInt16(low))) / 32768)
                }
            } catch {
                task.cancel()
                if let error = error as? SpeechSynthesisError { throw error }
                throw failure(error, at: "The server's audio ended early.")
            }
            return samples.isEmpty ? nil : AudioSamples(samples, sampleRate: sampleRate)
        }

        /// The server sends a little-endian byte count before each record.
        /// Only a zero count marks success. A lost connection can look like a normal end of the HTTP body.
        private func recordLength(from iterator: inout URLSession.AsyncBytes.Iterator) async throws -> UInt32 {
            var length: UInt32 = 0
            for shift in stride(from: 0, to: 32, by: 8) {
                guard let byte = try await iterator.next(isolation: #isolation) else {
                    throw URLError(.cannotDecodeContentData)
                }
                length |= UInt32(byte) << shift
            }
            guard length.isMultiple(of: 2) else {
                throw SpeechSynthesisError.invalidResult("A PCM record has an odd number of bytes.")
            }
            return length
        }
    }

    /// Preserves cancellation when the URL session reports a transport error.
    private func failure(_ error: any Error, at message: String) -> any Error {
        if Task.isCancelled || error is CancellationError || (error as? URLError)?.code == .cancelled {
            return CancellationError()
        }
        return SpeechSynthesisError(kind: .backendFailure, message: message, underlyingError: error)
    }

    extension URLSession.AsyncBytes {
        fileprivate func collect(upTo limit: Int) async throws -> Data {
            var data = Data()
            for try await byte in self {
                guard data.count < limit else {
                    task.cancel()
                    throw URLError(.dataLengthExceedsMaximum)
                }
                data.append(byte)
            }
            return data
        }
    }

    private struct SpeechBody: Encodable {
        var input: String
        var voice: String
        var instructions: String?
        var seed: UInt32?
        var temperature: Double?
        var maximumDuration: Double?
        var referenceGuidance: Double?
        var instructionGuidance: Double?
        var tagGuidance: Double?
        var topP: Double?
        var pauses: Bool?
        var responseFormat = "framed_pcm"

        enum CodingKeys: String, CodingKey {
            case input, voice, instructions, seed, temperature, pauses
            case maximumDuration = "max_seconds"
            case referenceGuidance = "reference_cfg"
            case instructionGuidance = "instruction_cfg"
            case tagGuidance = "tag_cfg"
            case topP = "top_p"
            case responseFormat = "response_format"
        }
    }

    private struct ErrorBody: Decodable {
        struct Detail: Decodable {
            var message: String
            var param: String?
        }

        var error: Detail
    }

    private struct ModelList: Decodable {
        struct Model: Decodable {
            struct Speech: Decodable {
                struct Voice: Decodable {
                    var name: String
                    var language: String?
                    var gender: String?
                }

                var task: String
                var voices: [Voice]?
            }

            var speech: Speech?
        }

        var data: [Model]
    }
#endif
