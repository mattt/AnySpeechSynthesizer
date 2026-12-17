#if MLX
    import Foundation
    import MLX
    import Synchronization
    import Testing

    @testable import AnySpeechSynthesizer

    /// Tests of the executor with a small random model, which compute on the GPU and download nothing.
    extension CaramelGPUTests {
        @Suite struct CaramelExecutorTests {
            /// Seven sentences, which are three runs.
            static let text = "The cat sat. The hat sat. That mat. The cat sat on the mat. That hat. The mat. The cat."

            /// A plan with two sampling steps, so that the small model's runs are short.
            private func plan(_ text: String = text) throws -> CaramelPlan {
                var options = SynthesisOptions()
                options[custom: CaramelSpeechSynthesisModel.self] = .init(steps: 2)
                return try CaramelPlan(
                    request: SpeechSynthesisRequest(text: SpeechText(text), options: options),
                    capabilities: CaramelSpeechSynthesisModel().capabilities
                )
            }

            private func collect(_ executor: CaramelSpeechExecutor) async throws -> [AudioSamples] {
                var pieces: [AudioSamples] = []
                while let piece = try await executor.next() { pieces.append(piece) }
                return pieces
            }

            /// Each piece has two patches, but the last piece of a sentence can have one.
            @Test func executorReturnsPiecesOfTwoPatchesForEachSentence() async throws {
                let runtime = try await CaramelTiny.runtime()
                let plan = try plan()
                #expect(plan.segments.count == 3)
                let executor = CaramelSpeechExecutor(runtime: runtime, plan: plan)
                #expect(executor.takeWordMarkers() == nil)
                let pieces = try await collect(executor)
                let (patch, piece) = (CaramelTiny.samplesPerPatch, 2 * CaramelTiny.samplesPerPatch)
                #expect(!pieces.isEmpty)
                #expect(pieces.allSatisfy { $0.sampleRate == 48_000 && $0.channelCount == 1 })
                #expect(pieces.allSatisfy { $0.frameCount == piece || $0.frameCount == patch })
                // A sentence has more than three patches, so it has two pieces or more.
                #expect(pieces.count >= 2 * plan.segments.count)
                #expect(pieces.count { $0.frameCount == patch } <= plan.segments.count)
                // After the end, the executor returns `nil` again, and the next run is admitted.
                #expect(try await executor.next() == nil)
                #expect(runtime.admission.waitingCount == 0)

                // The same request gives the same samples.
                let again = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: plan))
                #expect(again.map(\.frameCount) == pieces.map(\.frameCount))
            }

            /// The pieces, one after the other, are the samples of the sentences' runs in order.
            ///
            /// Pieces in another order have the same length, spectrum, and level, so the test compares samples.
            @Test func executorReturnsThePiecesOfTheRunsInOrder() async throws {
                let runtime = try await CaramelTiny.runtime()
                let plan = try plan()
                let pieces = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: plan))
                    .map { $0.channels[0] }
                let direct = try await runtime.directSamples(of: plan)
                let difference = CaramelRuntime.relativeDifference(Array(pieces.joined()), direct)
                #expect(difference <= 1e-3)
                // The measure does see an exchange of two pieces.
                // The two pieces are of one length and of different samples.
                let index = try #require(
                    pieces.indices.dropLast().first { index in
                        CaramelRuntime.relativeDifference(pieces[index], pieces[index + 1]) > 0.2
                    }
                )
                var exchanged = pieces
                exchanged.swapAt(index, index + 1)
                #expect(CaramelRuntime.relativeDifference(Array(exchanged.joined()), direct) > 0.1)
            }

            /// A cancelled task gets `CancellationError` from `next()`.
            /// The synthesizer then releases the executor, and the next run can start.
            @Test func cancelledExecutorStopsAndLetsTheNextRunStart() async throws {
                let runtime = try await CaramelTiny.runtime()
                do {
                    let executor = CaramelSpeechExecutor(runtime: runtime, plan: try plan())
                    #expect(try await executor.next() != nil)
                    let task = Task {
                        withUnsafeCurrentTask { $0?.cancel() }
                        return try await executor.next()
                    }
                    await #expect(throws: CancellationError.self) { _ = try await task.value }
                }
                let pieces = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: try plan("The cat sat.")))
                #expect(!pieces.isEmpty)
            }

            /// A second executor waits for the first to end its run, and a waiting executor can be cancelled.
            @Test func runtimeAdmitsOneRunAtATime() async throws {
                let runtime = try await CaramelTiny.runtime()
                let first = CaramelSpeechExecutor(runtime: runtime, plan: try plan())
                #expect(try await first.next() != nil)

                let second = CaramelSpeechExecutor(runtime: runtime, plan: try plan("The cat sat."))
                let waiting = Task { try await collect(second) }
                try await waitUntil("the second run waits") { runtime.admission.waitingCount == 1 }

                let third = CaramelSpeechExecutor(runtime: runtime, plan: try plan("The hat sat."))
                let cancelled = Task { try await third.next() }
                try await waitUntil("the third run waits") { runtime.admission.waitingCount == 2 }
                cancelled.cancel()
                await #expect(throws: CancellationError.self) { _ = try await cancelled.value }
                #expect(runtime.admission.waitingCount == 1)

                _ = try await collect(first)
                #expect(try await !waiting.value.isEmpty)
                #expect(runtime.admission.waitingCount == 0)
            }

            /// An executor that is released in the middle of its run leaves the queue.
            @Test func releasedExecutorLetsTheNextRunStart() async throws {
                let runtime = try await CaramelTiny.runtime()
                do {
                    let abandoned = CaramelSpeechExecutor(runtime: runtime, plan: try plan())
                    #expect(try await abandoned.next() != nil)
                }
                let pieces = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: try plan("The cat sat.")))
                #expect(!pieces.isEmpty)
            }

            /// After the last runtime is released, MLX has neither its arrays nor a cache of their buffers.
            ///
            /// The runtime frees its arrays before it clears the cache.
            /// In the other order, the freed buffers go into the cache and stay there.
            @Test func releasedRuntimeLeavesNoMemoryBehind() async throws {
                // A released executor holds its runtime for a time, and it does so on another thread,
                // so the test ends the holds until no runtime exists.
                func waitForNoRuntime() async throws {
                    try await waitUntil("no runtime exists", limit: .seconds(10)) {
                        CaramelRuntime.endHolds()
                        return CaramelRuntime.count == 0
                    }
                }
                try await waitForNoRuntime()
                Memory.clearCache()
                let before = Memory.activeMemory
                do {
                    let runtime = try await CaramelTiny.runtime()
                    let pieces = try await collect(
                        CaramelSpeechExecutor(runtime: runtime, plan: try plan("The cat sat."))
                    )
                    #expect(!pieces.isEmpty)
                    #expect(Memory.activeMemory > before)
                }
                try await waitForNoRuntime()
                // The count is zero before the deinitializer returns, so give it the time to return.
                try await waitUntil("the runtime's memory is free", limit: .seconds(10)) {
                    Memory.activeMemory <= before && Memory.cacheMemory == 0
                }
            }

            /// A text with more tokens than the model's positions ends the stream with an error, not a crash.
            @Test func executorRefusesATextWithTooManyTokens() async throws {
                let runtime = try await CaramelTiny.runtime()
                let text = "The cat sat. a" + String(repeating: "\u{0301}", count: 200) + "."
                let executor = CaramelSpeechExecutor(runtime: runtime, plan: try plan(text))
                await #expect {
                    while try await executor.next() != nil {}
                } throws: { error in
                    (error as? SpeechSynthesisError)?.kind == .invalidText
                }
                // The executor left the queue, so another run starts.
                let pieces = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: try plan("The cat sat.")))
                #expect(!pieces.isEmpty)
            }

            /// Callers that ask for the same files at the same time share one load, and get one runtime.
            @Test func callersShareOneLoadOfADirectory() async throws {
                try await withTemporaryDirectory { root in
                    let identities = try Self.writeFiles(in: root)
                    let loads = LoadCount()
                    let load: @Sendable (URL) async throws -> CaramelRuntime = { _ in
                        loads.increment()
                        try await Task.sleep(for: .milliseconds(50))
                        return try await CaramelTiny.runtime()
                    }
                    async let a = CaramelRuntime.shared(contentsOf: root, identities: identities, load: load)
                    async let b = CaramelRuntime.shared(contentsOf: root, identities: identities, load: load)
                    let (first, second) = try await (a, b)
                    #expect(first === second)
                    #expect(loads.value == 1)
                    #expect(CaramelRuntime.isLoaded(contentsOf: root))
                    let third = try await CaramelRuntime.shared(contentsOf: root, identities: identities, load: load)
                    #expect(third === first)
                    #expect(loads.value == 1)
                }
            }

            /// A file that replaces a verified one before the load is not loaded.
            @Test(arguments: CaramelCheckpoint.caramel2.files.map(\.path))
            func fileReplacedBeforeTheLoadIsRefused(path: String) async throws {
                try await withTemporaryDirectory { root in
                    let identities = try Self.writeFiles(in: root)
                    try Self.replace(path, in: root)
                    let loads = LoadCount()
                    await #expect {
                        _ = try await CaramelRuntime.shared(contentsOf: root, identities: identities) { _ in
                            loads.increment()
                            return try await CaramelTiny.runtime()
                        }
                    } throws: { error in
                        (error as? SpeechSynthesisError)?.kind == .assetVerificationFailed
                    }
                    #expect(loads.value == 0)
                    #expect(!CaramelRuntime.isLoaded(contentsOf: root))
                }
            }

            /// A file that replaces a verified one while the files load, such as the file of the voices,
            /// does not reach a runtime: the load is refused, and no later caller gets its result.
            @Test(arguments: CaramelCheckpoint.caramel2.files.map(\.path))
            func fileReplacedDuringTheLoadIsRefused(path: String) async throws {
                try await withTemporaryDirectory { root in
                    let identities = try Self.writeFiles(in: root)
                    await #expect {
                        _ = try await CaramelRuntime.shared(contentsOf: root, identities: identities) { directory in
                            try Self.replace(path, in: directory)
                            return try await CaramelTiny.runtime()
                        }
                    } throws: { error in
                        (error as? SpeechSynthesisError)?.kind == .assetVerificationFailed
                    }
                    #expect(!CaramelRuntime.isLoaded(contentsOf: root))
                }
            }

            /// Files that replace the loaded ones at the same location get a runtime of their own.
            @Test func replacedFilesGetARuntimeOfTheirOwn() async throws {
                try await withTemporaryDirectory { root in
                    let load: @Sendable (URL) async throws -> CaramelRuntime = { _ in try await CaramelTiny.runtime() }
                    let first = try await CaramelRuntime.shared(
                        contentsOf: root,
                        identities: try Self.writeFiles(in: root),
                        load: load
                    )
                    try Self.replace(CaramelCheckpoint.Path.voices, in: root)
                    let second = try await CaramelRuntime.shared(
                        contentsOf: root,
                        identities: try Self.identities(in: root),
                        load: load
                    )
                    #expect(first !== second)
                }
            }

            /// Writes a small file for each file of the checkpoint, and returns the identities of the files.
            private static func writeFiles(in directory: URL) throws -> [String: CaramelAssetStore.FileIdentity] {
                for file in CaramelCheckpoint.caramel2.files {
                    try Data("first \(file.path)".utf8).write(to: directory.appending(path: file.path))
                }
                return try identities(in: directory)
            }

            private static func identities(in directory: URL) throws -> [String: CaramelAssetStore.FileIdentity] {
                var identities: [String: CaramelAssetStore.FileIdentity] = [:]
                for file in CaramelCheckpoint.caramel2.files {
                    identities[file.path] = try #require(
                        CaramelAssetStore.fileIdentity(directory.appending(path: file.path))
                    )
                }
                return identities
            }

            /// Puts another file of the same size at the location of a file, as a rename does.
            private static func replace(_ path: String, in directory: URL) throws {
                let location = directory.appending(path: path)
                let other = directory.appending(path: "\(path).new")
                try Data("other \(path)".utf8).write(to: other)
                _ = try FileManager.default.replaceItemAt(location, withItemAt: other)
            }
        }

    }

    final class LoadCount: Sendable {
        private let count = Mutex(0)
        var value: Int { count.withLock { $0 } }
        func increment() { count.withLock { $0 += 1 } }
    }
#endif
