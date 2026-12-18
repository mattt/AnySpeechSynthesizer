#if MLX
    import Foundation
    import Testing

    @testable import AnySpeechSynthesizer

    /// Whether the tests that compute on the GPU run. Set `ENABLE_MLX_TESTS=1` to run them.
    /// They need a Mac with Apple silicon, and they download nothing.
    let shouldRunMLXTests = ProcessInfo.processInfo.environment["ENABLE_MLX_TESTS"] == "1"

    /// Whether the tests that load Caramel-2's weights run. Set `ENABLE_CARAMEL_TESTS=1` to run them.
    /// They need the model's files in the Hugging Face cache, and they download nothing.
    let shouldRunCaramelTests = ProcessInfo.processInfo.environment["ENABLE_CARAMEL_TESTS"] == "1"

    /// The parent of the suites that compute on the GPU with random weights.
    ///
    /// The suites run one test at a time, because MLX's memory counters and its cache limit are for the process.
    /// Set `ENABLE_MLX_TESTS=1` to run them. They download nothing.
    @Suite(.serialized, .enabled(if: shouldRunMLXTests)) struct CaramelGPUTests {}

    /// The values that `scripts/caramel_reference.py fixtures` wrote from Caramel-2's Python code.
    enum CaramelFixture {
        static func url(_ name: String) throws -> URL {
            try #require(Bundle.module.url(forResource: name, withExtension: nil, subdirectory: "Fixtures"))
        }

        static func data(_ name: String) throws -> Data {
            try Data(contentsOf: url(name))
        }

        static func decode<Value: Decodable>(_ type: Value.Type, from name: String) throws -> Value {
            try JSONDecoder().decode(type, from: data(name))
        }

        /// A text and the tokens that Python's `CaramelTokenizer.encode` gives for it.
        struct TokenCase: Decodable {
            var text: String
            var ids: [Int32]
        }

        /// The directory of the model's files in the Hugging Face cache, whether or not the files are there.
        static var installedDirectory: URL {
            CaramelAssetStore.shared.directory(for: .caramel2)
        }

        /// Whether the model's files are installed and verified.
        static var isInstalled: Bool {
            CaramelAssetStore.shared.status(of: .caramel2) == .installed
        }

        /// The identities of the installed files, as the store verified them.
        static var installedIdentities: [String: CaramelAssetStore.FileIdentity] {
            get throws { try #require(CaramelAssetStore.shared.verifiedIdentities(of: .caramel2)) }
        }

        /// The runtime of the installed files.
        static func installedRuntime() async throws -> CaramelRuntime {
            try await CaramelRuntime.shared(contentsOf: installedDirectory, identities: installedIdentities)
        }
    }
#endif

#if MLX
    import CryptoKit
    import MLX
    import Synchronization

    extension CaramelRuntime {
        /// The samples of a plan's runs, in order, from the runtime's own functions.
        ///
        /// The vocoder decodes each run in one call, and not in pieces with a state as the executor does.
        /// So the samples show whether the executor returns its pieces whole and in order.
        func directSamples(of plan: CaramelPlan) throws -> [Float] {
            Array(try directRuns(of: plan).joined())
        }

        /// The samples of each of a plan's runs, as ``directSamples(of:)`` makes them.
        func directRuns(of plan: CaramelPlan) throws -> [[Float]] {
            var samples: [[Float]] = []
            for segment in plan.segments {
                let tokens = try tokens(for: segment, tone: plan.tone, readsPauseTags: plan.readsPauseTags)
                var generation = try makeGeneration(
                    tokens: tokens,
                    voice: plan.voice,
                    seed: plan.seed,
                    stepCount: plan.steps
                )
                var patches: [MLXArray] = []
                while let patch = nextPatch(of: &generation) { patches.append(patch) }
                var none: CaramelVocoder.StreamState?
                samples.append(vocoder.decode(concatenated(patches, axis: 1), state: &none))
            }
            return samples
        }

        /// The takes of a plan's first run as the executor makes them: the batch of the model,
        /// each take decoded in pieces of the executor's length.
        func directTakes(of plan: CaramelPlan) throws -> [CaramelTakeSelector.Take] {
            let tokens = try tokens(for: plan.segments[0], tone: plan.tone, readsPauseTags: plan.readsPauseTags)
            var takes = try makeTakes(
                tokens: tokens,
                voice: plan.voice,
                seed: plan.seed,
                stepCount: plan.steps,
                count: plan.takes
            )
            while !takes.isFinished { advance(&takes) }
            let framesPerPiece = CaramelSpeechExecutor.patchesPerDecodedPiece * configuration.patchSize
            return zip(takes.patches, takes.stopped).map { patches, stopped in
                let frames = concatenated(patches, axis: 1)
                return CaramelTakeSelector.Take(
                    latents: frames.asType(.float32).asArray(Float.self),
                    featureSize: configuration.featureSize,
                    samples: vocoder.decode(frames, framesPerPiece: framesPerPiece) { _ in },
                    stopped: stopped
                )
            }
        }

        /// The greatest difference of two signals, as a part of the greatest value of the second.
        nonisolated static func relativeDifference(_ value: [Float], _ reference: [Float]) -> Float {
            guard value.count == reference.count else { return .infinity }
            let peak = reference.reduce(0) { max($0, abs($1)) }
            let difference = zip(value, reference).reduce(0) { max($0, abs($1.0 - $1.1)) }
            return difference / max(peak, .leastNormalMagnitude)
        }
    }

    /// An in-memory Hugging Face host that `URLProtocol` reaches, with a host name of its own.
    ///
    /// Like the Hub, it answers `HEAD` with the commit and ETag headers that the cache uses,
    /// and it serves each file as an LFS file whose ETag is its SHA-256 digest.
    /// The type is the stub server of AnySoundIsolator's tests.
    final class StubModelServer: Sendable {
        struct Request: Sendable, Equatable {
            let method: String
            let path: String
        }

        private struct State {
            var files: [String: Data]
            var requests: [Request] = []
        }

        private static let servers = Mutex<[String: StubModelServer]>([:])
        let host = "stub-\(UUID().uuidString.lowercased()).test"
        private let state: Mutex<State>

        init(files: [String: Data]) {
            state = Mutex(State(files: files))
            Self.servers.withLock { $0[host] = self }
        }

        static func server(for host: String?) -> StubModelServer? {
            servers.withLock { servers in host.flatMap { servers[$0] } }
        }

        var requests: [Request] { state.withLock { $0.requests } }

        /// The number of `GET` requests for a file.
        func downloadCount(of path: String) -> Int {
            requests.count { $0.method == "GET" && $0.path == path }
        }

        func setFile(_ path: String, _ data: Data) { state.withLock { $0.files[path] = data } }

        /// Creates a store that downloads from this server into a cache under `root`.
        ///
        /// - Parameters:
        ///   - root: The directory for the cache and the markers.
        ///   - markers: The name of the marker directory. A store with another name sees no file as verified.
        func makeStore(root: URL, markers: String = "verified") -> CaramelAssetStore {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [StubModelProtocol.self]
            return CaramelAssetStore(
                cacheDirectory: root.appending(path: "hub"),
                markerDirectory: root.appending(path: markers),
                session: URLSession(configuration: configuration),
                host: URL(string: "https://\(host)")!
            )
        }

        fileprivate func handle(_ request: URLRequest, with stub: StubModelProtocol) {
            let method = request.httpMethod ?? "GET"
            // The path is /<owner>/<name>/resolve/<revision>/<path>.
            let components = request.url?.pathComponents.filter { $0 != "/" } ?? []
            guard let index = components.firstIndex(of: "resolve"), components.count > index + 2 else {
                stub.send(status: 404, headers: [:], body: Data())
                return
            }
            let path = components[(index + 2)...].joined(separator: "/")
            let data = state.withLock { state in
                state.requests.append(Request(method: method, path: path))
                return state.files[path]
            }
            guard let data else {
                stub.send(status: 404, headers: [:], body: Data())
                return
            }
            let headers = [
                "Content-Type": "application/octet-stream",
                "X-Repo-Commit": components[index + 1],
                "X-Linked-Etag": "\"\(CaramelTiny.sha256(data))\"",
                "X-Linked-Size": "\(data.count)",
            ]
            stub.send(status: 200, headers: headers, body: method == "HEAD" ? Data() : data)
        }
    }

    /// The `URLProtocol` subclass that sends each request to its stub server.
    ///
    /// `URLProtocol` is not `Sendable`, so the conformance is unchecked.
    /// The properties that the class reads from its superclass, `request` and `client`,
    /// do not change after the loading system creates it.
    /// Its one property of its own is in a mutex,
    /// because the class does not rely on `stopLoading()` and `send` running on one thread.
    final class StubModelProtocol: URLProtocol, @unchecked Sendable {
        private let stopped = Mutex(false)

        override class func canInit(with request: URLRequest) -> Bool {
            StubModelServer.server(for: request.url?.host()) != nil
        }

        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            guard let server = StubModelServer.server(for: request.url?.host()) else {
                client?.urlProtocol(self, didFailWithError: URLError(.cannotFindHost))
                return
            }
            server.handle(request, with: self)
        }

        override func stopLoading() { stopped.withLock { $0 = true } }

        fileprivate func send(status: Int, headers: [String: String], body: Data) {
            guard stopped.withLock({ !$0 }), let url = request.url,
                let response = HTTPURLResponse(
                    url: url,
                    statusCode: status,
                    httpVersion: "HTTP/1.1",
                    headerFields: headers
                )
            else { return }
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: body)
            client?.urlProtocolDidFinishLoading(self)
        }
    }

    /// A model with the structure of Caramel-2, small sizes, and random weights.
    ///
    /// The model makes noise, not speech. It tests the code's structure without a download.
    enum CaramelTiny {
        static let configurationJSON = """
            {"sample_rate": 48000, "patch_size": 4, "feat_dim": 8, "max_length": 128, "fsq_dim": 8, "fsq_scale": 9,
             "backbone": {"vocab_size": 512, "hidden_size": 32, "intermediate_size": 48, "num_layers": 2,
                          "num_heads": 4, "num_kv_heads": 2, "head_dim": 8, "rms_eps": 1e-6, "rope_theta": 10000.0,
                          "max_pos": 8192, "rope_orig_max_pos": 4096, "rope_short_factor": [1.0, 1.1, 1.2, 1.3],
                          "rope_long_factor": [1.0, 1.5, 2.0, 2.5], "residual_layers": 1, "residual_no_rope": true},
             "encoder": {"hidden_size": 16, "intermediate_size": 24, "num_layers": 1, "num_heads": 4, "head_dim": 8},
             "flow": {"hidden_size": 16, "intermediate_size": 24, "num_layers": 1, "num_heads": 4, "head_dim": 8},
             "vocoder_rates": [2, 3]}
            """

        /// The number of samples in a patch of the small model: 4 frames of 6 samples.
        static let samplesPerPatch = 24

        static func configuration(_ json: String = configurationJSON) throws -> CaramelConfiguration {
            let configuration = try JSONDecoder().decode(CaramelConfiguration.self, from: Data(json.utf8))
            try configuration.validate()
            return configuration
        }

        static func sha256(_ data: Data) -> String {
            SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        }

        /// Bytes that stand in for a model file. They are not a model.
        static func bytes(_ count: Int, seed: UInt8) -> Data {
            Data((0 ..< count).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ Int(seed)) })
        }

        /// A checkpoint record for files with the names of Caramel-2's files.
        static func checkpoint(for files: [String: Data]) -> CaramelCheckpoint {
            CaramelCheckpoint(
                repository: "example/caramel-test",
                revision: "0123456789abcdef0123456789abcdef01234567",
                files: files.keys.sorted().map { path in
                    CaramelCheckpoint.File(path: path, size: Int64(files[path]!.count), sha256: sha256(files[path]!))
                }
            )
        }

        /// Random values for a name, which are the same in each call.
        static func random(_ name: String, _ shape: [Int], scale: Float = 0.2) -> MLXArray {
            // FNV-1a, because the standard library's hash changes from one process to the next.
            var hash: UInt64 = 0xcbf2_9ce4_8422_2325
            for byte in name.utf8 { hash = (hash ^ UInt64(byte)) &* 0x100_0000_01b3 }
            return MLXRandom.normal(shape, key: MLXRandom.key(hash)) * scale
        }

        /// A reader that makes a random tensor for each name that a part asks for.
        static func weights() -> CaramelWeights {
            CaramelWeights(dtype: .float32) { name, shape in random(name, shape) }
        }

        /// The tensors of a small vocoder, with the names of `vocoder.safetensors`.
        static func vocoderArrays(rates: [Int], featureSize: Int) -> [String: MLXArray] {
            var arrays: [String: MLXArray] = [:]
            func weight(_ name: String, _ shape: [Int]) { arrays[name] = random(name, shape) }
            // The Snake activation divides by its alpha, so an alpha is not near zero.
            func alpha(_ name: String, _ channels: Int) { arrays[name] = abs(random(name, [1, 1, channels])) + 0.5 }
            var channels = 8
            weight("in0.w", [featureSize, 7, 1])
            weight("in0.b", [featureSize])
            weight("in1.w", [channels, 1, featureSize])
            weight("in1.b", [channels])
            for (index, stride) in rates.enumerated() {
                let name = "b\(index)"
                weight("\(name).sr_scale", [1, 1, channels])
                weight("\(name).sr_bias", [1, 1, channels])
                alpha("\(name).up_a", channels)
                weight("\(name).up_w", [channels / 2, 2 * stride, channels])
                channels /= 2
                weight("\(name).up_b", [channels])
                for unit in 0 ..< 3 {
                    let prefix = "\(name).r\(unit)"
                    alpha("\(prefix).a0", channels)
                    weight("\(prefix).w1", [channels, 7, 1])
                    weight("\(prefix).b1", [channels])
                    alpha("\(prefix).a2", channels)
                    weight("\(prefix).w3", [channels, 1, channels])
                    weight("\(prefix).b3", [channels])
                }
            }
            alpha("out.a", channels)
            weight("out.w", [1, 7, channels])
            weight("out.b", [1])
            return arrays
        }

        static func vocoder(_ configuration: CaramelConfiguration) throws -> CaramelVocoder {
            try CaramelVocoder(
                rates: configuration.vocoderRates,
                featureSize: configuration.featureSize,
                weights: CaramelWeights(
                    vocoderArrays(rates: configuration.vocoderRates, featureSize: configuration.featureSize),
                    dtype: .float32,
                    file: "the test"
                )
            )
        }

        /// A runtime with the small model, the small tokenizer of the fixtures, and two voices.
        ///
        /// - Parameter vocoderRates: The rates of the vocoder's two blocks. A frame has their product in samples,
        ///   so greater rates give a take enough samples for a score.
        @CaramelDevice static func runtime(
            compiles: Bool = true,
            vocoderRates: [Int] = [2, 3]
        ) throws -> CaramelRuntime {
            let configuration = try configuration(
                configurationJSON.replacingOccurrences(
                    of: "\"vocoder_rates\": [2, 3]",
                    with: "\"vocoder_rates\": \(vocoderRates)"
                )
            )
            let backbone = configuration.backbone
            var voiceArrays: [String: MLXArray] = [:]
            for (voice, length) in [("caramel-2-female", 5), ("caramel-2-male", 3)] {
                for (name, layers) in [
                    ("bk", backbone.layerCount), ("bv", backbone.layerCount),
                    ("rk", backbone.residualLayerCount), ("rv", backbone.residualLayerCount),
                ] {
                    let shape = [layers, 1, backbone.keyValueHeadCount, length, backbone.headSize]
                    voiceArrays["\(voice).\(name)"] = random("\(voice).\(name)", shape)
                }
                voiceArrays["\(voice).vec"] = random("\(voice).vec", [configuration.featureSize])
            }
            let voiceWeights = CaramelWeights(voiceArrays, dtype: .float32, file: "the test")
            var voices: [String: CaramelVoice] = [:]
            for voice in ["caramel-2-female", "caramel-2-male"] {
                voices[voice] = try CaramelVoice(voiceWeights, identifier: voice, configuration: configuration)
            }
            return CaramelRuntime(
                configuration: configuration,
                tokenizer: try CaramelTokenizer(contentsOf: CaramelFixture.url("small-tokenizer.json")),
                model: try CaramelAcousticModel(configuration: configuration, weights: weights()),
                vocoder: try vocoder(configuration),
                voices: voices,
                compiles: compiles
            )
        }

        /// The greatest difference of two arrays.
        static func difference(_ a: MLXArray, _ b: MLXArray) -> Float {
            abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
        }
    }

    /// Runs a test body with a directory that is removed afterward.
    func withTemporaryDirectory<T>(_ body: (URL) async throws -> T) async throws -> T {
        let scratch = try Scratch()
        defer { scratch.remove() }
        return try await body(scratch.directory)
    }

    /// Waits until a state is there, and throws when it does not come in time.
    nonisolated(nonsending) func waitUntil(
        _ description: String,
        limit: Duration = .seconds(10),
        _ condition: () async -> Bool
    ) async throws {
        let deadline = ContinuousClock.now + limit
        while await !condition() {
            guard ContinuousClock.now < deadline else { throw WaitTimedOut(description: description) }
            // The poll interval is not a stand-in for the state: the loop ends when the state is there.
            try await Task.sleep(for: .milliseconds(1))
        }
    }

    /// The error of a wait for a state that did not come.
    struct WaitTimedOut: Error, CustomStringConvertible {
        let description: String
    }
#endif
