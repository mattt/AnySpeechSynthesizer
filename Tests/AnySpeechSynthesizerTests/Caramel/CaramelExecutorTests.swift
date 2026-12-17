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

            /// A plan for a file or one value: each run is whole.
            private func wholePlan(
                _ text: String = text,
                takes: Int? = nil,
                seed: UInt64? = nil,
                masters: Bool? = nil
            ) throws -> CaramelPlan {
                var options = SynthesisOptions()
                options[custom: CaramelSpeechSynthesisModel.self] = .init(
                    seed: seed,
                    steps: 2,
                    takes: takes,
                    mastersLoudness: masters
                )
                return try CaramelPlan(
                    request: SpeechSynthesisRequest(text: SpeechText(text), options: options, delivery: .whole),
                    capabilities: CaramelSpeechSynthesisModel().capabilities
                )
            }

            /// Take `k` of a batch is the run with one take and the seed `seed + k`, up to the take's end.
            @Test @CaramelDevice func takesOfABatchAreTheRunsOfTheirSeeds() async throws {
                let runtime = try CaramelTiny.runtime()
                let tokens = try runtime.tokens(for: "The cat sat on the mat.", tone: "", readsPauseTags: false)
                let seed: UInt64 = 40
                var takes = try runtime.makeTakes(
                    tokens: tokens,
                    voice: "caramel-2-male",
                    seed: seed,
                    stepCount: 2,
                    count: 4
                )
                var rounds = 0
                while !takes.isFinished {
                    runtime.advance(&takes)
                    rounds += 1
                    #expect(rounds <= takes.generation.patchLimit)
                }
                #expect(takes.patches.count == 4)
                #expect(takes.patches.map(\.count).max() == rounds)
                for take in 0 ..< 4 {
                    var generation = try runtime.makeGeneration(
                        tokens: tokens,
                        voice: "caramel-2-male",
                        seed: seed + UInt64(take),
                        stepCount: 2
                    )
                    var single: [MLXArray] = []
                    while let patch = runtime.nextPatch(of: &generation) { single.append(patch) }
                    let count = takes.patches[take].count
                    #expect(count >= 4 && count <= single.count)
                    // A take that the model ended has the length of its own run. Another take was cut at a limit.
                    if takes.stopped[take] { #expect(count == single.count) }
                    let batch = concatenated(takes.patches[take], axis: 1).asArray(Float.self)
                    let alone = concatenated(Array(single[..<count]), axis: 1).asArray(Float.self)
                    #expect(CaramelRuntime.relativeDifference(batch, alone) < 1e-3, "take \(take)")
                }
            }

            /// The limit of patches after half of the takes have ended, as in `_patches_batch`.
            @Test func limitOfTakesFollowsTheMedianOfTheEndedTakes() {
                // Fewer than half of the takes: no new limit.
                #expect(CaramelTakes.limit(finishedLengths: [], count: 4, patchLimit: 100) == nil)
                #expect(CaramelTakes.limit(finishedLengths: [10], count: 4, patchLimit: 100) == nil)
                #expect(CaramelTakes.limit(finishedLengths: [10], count: 3, patchLimit: 100) == nil)
                // int(median * 1.35) + 4, and never more than the run's limit.
                #expect(CaramelTakes.limit(finishedLengths: [10, 12], count: 4, patchLimit: 100) == 18)
                #expect(CaramelTakes.limit(finishedLengths: [10, 12, 30], count: 4, patchLimit: 100) == 20)
                #expect(CaramelTakes.limit(finishedLengths: [10, 11], count: 3, patchLimit: 100) == 18)
                #expect(CaramelTakes.limit(finishedLengths: [10], count: 2, patchLimit: 100) == 17)
                #expect(CaramelTakes.limit(finishedLengths: [10], count: 1, patchLimit: 100) == 17)
                #expect(CaramelTakes.limit(finishedLengths: [90, 95], count: 4, patchLimit: 100) == 100)
            }

            /// For a file or one value, each run is one piece: the take that scores best, with its loudness mastered.
            @Test func wholeDeliveryReturnsTheMasteredBestTakeOfEachRun() async throws {
                let runtime = try await CaramelTiny.runtime()
                let plan = try wholePlan()
                #expect(plan.isWhole && plan.takes == 4 && plan.segments.count == 3)
                let pieces = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: plan))
                #expect(pieces.count == plan.segments.count)
                #expect(runtime.admission.waitingCount == 0)
                let expected = try await expectedWholeRuns(runtime: runtime, plan: plan)
                for (piece, expected) in zip(pieces, expected) {
                    #expect(piece.sampleRate == 48_000 && piece.channelCount == 1)
                    #expect(piece.frameCount.isMultiple(of: CaramelTiny.samplesPerPatch))
                    #expect(piece.channels[0] == expected.samples)
                    let ceiling = Float(CaramelMastering.ceiling)
                    #expect(piece.channels[0].allSatisfy { $0.isFinite && abs($0) <= ceiling + 1e-6 })
                }
                // The choice is among takes of different audio.
                #expect(expected.contains { $0.takeCount == 4 })
                // The same request gives the same samples.
                let again = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: plan))
                #expect(again == pieces)
            }

            /// One take for a file is the run of a stream, decoded in one call and mastered.
            @Test func wholeDeliveryWithOneTakeMastersTheRunOfAStream() async throws {
                let runtime = try await CaramelTiny.runtime()
                let whole = try wholePlan("The cat sat.", takes: 1)
                #expect(whole.takes == 1 && whole.isWhole)
                let pieces = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: whole))
                #expect(pieces.count == 1)
                let direct = try await runtime.directSamples(of: whole)
                #expect(pieces[0].channels[0] == CaramelMastering.master(direct, sampleRate: 48_000).samples)
                // The stream of the same text has the same number of samples, at the vocoder's own level.
                let stream = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: try plan("The cat sat.")))
                #expect(stream.map(\.frameCount).reduce(0, +) == direct.count)
            }

            /// Without mastering, a file has the samples of the chosen take as the vocoder gives them.
            @Test func wholeDeliveryWithoutMasteringReturnsTheTakeAtItsOwnLevel() async throws {
                let runtime = try await CaramelTiny.runtime()
                let whole = try wholePlan("The cat sat.", takes: 1, masters: false)
                let pieces = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: whole))
                #expect(pieces.count == 1)
                let direct = try await runtime.directSamples(of: whole)
                #expect(pieces[0].channels[0] == direct)
                #expect(direct != CaramelMastering.master(direct, sampleRate: 48_000).samples)

                // With four takes, the audio is one of the takes: the mastered audio of the same plan
                // is the mastering of it.
                let unmastered = try await collect(
                    CaramelSpeechExecutor(runtime: runtime, plan: try wholePlan("The cat sat.", masters: false))
                )
                let mastered = try await collect(
                    CaramelSpeechExecutor(runtime: runtime, plan: try wholePlan("The cat sat."))
                )
                #expect(unmastered.count == 1 && mastered.count == 1)
                #expect(
                    mastered[0].channels[0]
                        == CaramelMastering.master(unmastered[0].channels[0], sampleRate: 48_000).samples
                )
            }

            /// A cancelled task ends a whole run between two patches, and the next run can start.
            @Test func cancelledWholeRunStopsAndLetsTheNextRunStart() async throws {
                let runtime = try await CaramelTiny.runtime()
                do {
                    let executor = CaramelSpeechExecutor(runtime: runtime, plan: try wholePlan())
                    let task = Task { try await executor.next() }
                    task.cancel()
                    await #expect(throws: CancellationError.self) { _ = try await task.value }
                }
                let pieces = try await collect(
                    CaramelSpeechExecutor(runtime: runtime, plan: try wholePlan("The cat sat."))
                )
                #expect(pieces.count == 1)
            }

            /// The takes, the choice, and the mastering of each run of a plan, from the runtime's own functions.
            @CaramelDevice private func expectedWholeRuns(
                runtime: CaramelRuntime,
                plan: CaramelPlan
            ) throws -> [(samples: [Float], takeCount: Int)] {
                try plan.segments.map { segment in
                    let tokens = try runtime.tokens(for: segment, tone: plan.tone, readsPauseTags: false)
                    var takes = try runtime.makeTakes(
                        tokens: tokens,
                        voice: plan.voice,
                        seed: plan.seed,
                        stepCount: plan.steps,
                        count: plan.takes
                    )
                    while !takes.isFinished { runtime.advance(&takes) }
                    let candidates = zip(takes.patches, takes.stopped).map { patches, stopped in
                        let frames = concatenated(patches, axis: 1)
                        var none: CaramelVocoder.StreamState?
                        return CaramelTakeSelector.Take(
                            latents: frames.asArray(Float.self),
                            featureSize: runtime.configuration.featureSize,
                            samples: runtime.vocoder.decode(frames, state: &none),
                            stopped: stopped
                        )
                    }
                    let voice = try #require(runtime.voices[plan.voice])
                    let best = CaramelTakeSelector.best(of: candidates, reference: voice.vector, sampleRate: 48_000)
                    let different = Set(candidates.map(\.samples)).count
                    return (CaramelMastering.master(candidates[best].samples, sampleRate: 48_000).samples, different)
                }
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
                    let identity = CaramelAssetStore.fileIdentity(directory.appending(path: file.path))
                    identities[file.path] = try #require(identity)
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
