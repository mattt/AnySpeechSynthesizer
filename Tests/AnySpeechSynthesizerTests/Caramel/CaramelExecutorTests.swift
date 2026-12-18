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
            ///
            /// - Parameter masters: The value of `mastersLoudness`. With `false`, a stream has no gain.
            private func plan(_ text: String = text, masters: Bool? = nil) throws -> CaramelPlan {
                var options = SynthesisOptions()
                options[custom: CaramelSpeechSynthesisModel.self] = .init(steps: 2, mastersLoudness: masters)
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
            /// The stream has no gain, so the samples are the vocoder's.
            @Test func executorReturnsThePiecesOfTheRunsInOrder() async throws {
                let runtime = try await CaramelTiny.runtime()
                let plan = try plan(masters: false)
                #expect(!plan.appliesStreamGain)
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

            /// The samples of runs with the gain and the limiter of a stream.
            ///
            /// - Parameters:
            ///   - startsRuns: Whether the automatic gain starts anew with each run, as the executor makes it.
            private func leveled(
                _ runs: [[Float]],
                gain: Double = CaramelStreamLevel.gainInDecibels,
                isAutomatic: Bool = true,
                startsRuns: Bool = true
            ) -> [Float] {
                var level = CaramelStreamLevel(sampleRate: 48_000, gainInDecibels: gain, isAutomatic: isAutomatic)
                return Array(
                    runs.map { run in
                        if startsRuns { level.startRun() }
                        return level.apply(to: run)
                    }.joined()
                )
            }

            /// A stream has the automatic gain and the limiter. The gain starts anew with each run,
            /// and the limiter goes on from one run to the next.
            /// With `mastersLoudness` off, the stream has the vocoder's samples.
            ///
            /// The small model's runs are too short for the gain to move with its usual vocoder,
            /// so this runtime has a vocoder that makes 320 samples for each patch.
            @Test func streamHasTheAutomaticGainAndTheLimiterUnlessMasteringIsOff() async throws {
                let runtime = try await CaramelTiny.runtime(vocoderRates: [8, 10])
                let plan = try plan()
                #expect(plan.appliesStreamGain && plan.segments.count == 3)
                let runs = try await runtime.directRuns(of: plan)
                let direct = Array(runs.joined())
                func joined(_ pieces: [AudioSamples]) -> [Float] { Array(pieces.map { $0.channels[0] }.joined()) }

                // A starting gain that puts the peaks at four times the ceiling makes the limiter work in every run,
                // and makes the sound much louder than the target, so the automatic gain goes down in every run.
                let peak = Double(direct.reduce(0) { max($0, abs($1)) })
                let gain = 20 * log10(4 * Double(CaramelStreamLevel.ceiling) / peak)
                let expected = leveled(runs, gain: gain)
                let pieces = try await collect(
                    CaramelSpeechExecutor(runtime: runtime, plan: plan, streamGainInDecibels: gain)
                )
                let stream = joined(pieces)
                // The limiter turns a small difference of two samples into a small difference of its gain.
                let difference = CaramelRuntime.relativeDifference(stream, expected)
                #expect(difference <= 2e-3, "\(difference)")
                #expect(stream.allSatisfy { abs($0) <= CaramelStreamLevel.ceiling })
                // The comparison sees the automatic gain, and that it starts anew with each run.
                let fixed = CaramelRuntime.relativeDifference(leveled(runs, gain: gain, isAutomatic: false), expected)
                let carried = CaramelRuntime.relativeDifference(leveled(runs, gain: gain, startsRuns: false), expected)
                #expect(fixed > 10 * max(difference, 1e-3), "\(fixed)")
                #expect(carried > 10 * max(difference, 1e-3), "\(carried)")

                // With the package's starting gain, the stream is the same computation.
                let usual = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: plan))
                #expect(CaramelRuntime.relativeDifference(joined(usual), leveled(runs)) <= 2e-3)
                #expect(CaramelRuntime.relativeDifference(joined(usual), direct) > 1)
                // The gain adds no sample and holds none back: the pieces have the lengths of the vocoder's.
                #expect(usual.map(\.frameCount) == pieces.map(\.frameCount))

                let plain = try await collect(
                    CaramelSpeechExecutor(runtime: runtime, plan: try self.plan(masters: false))
                )
                #expect(plain.map(\.frameCount) == pieces.map(\.frameCount))
                #expect(CaramelRuntime.relativeDifference(joined(plain), direct) <= 1e-3)
            }

            /// Two executors of one stream, one after the other, give the audio of one pass of the limiter.
            ///
            /// The first executor ends with loud audio, which the limiter holds down.
            /// The limiter's gain goes on into the audio of the second executor, as in one executor.
            /// With a limiter of its own, the second executor would start with more gain.
            @Test func executorsOfOneStreamShareTheLimiter() async throws {
                let runtime = try await CaramelTiny.runtime(vocoderRates: [8, 10])
                let plans = [try plan("The cat sat on the mat. That hat sat."), try plan("The mat. The cat.")]
                #expect(plans.allSatisfy { $0.segments.count == 1 && $0.appliesStreamGain })
                var runs: [[Float]] = []
                for plan in plans { runs += try await runtime.directRuns(of: plan) }
                let peak = Double(runs.joined().reduce(0) { max($0, abs($1)) })
                let gain = 20 * log10(4 * Double(CaramelStreamLevel.ceiling) / peak)

                let state = CaramelStreamState()
                var stream: [Float] = []
                for plan in plans {
                    let executor = CaramelSpeechExecutor(
                        runtime: runtime,
                        plan: plan,
                        streamState: state,
                        streamGainInDecibels: gain
                    )
                    stream += try await collect(executor).flatMap { $0.channels[0] }
                }
                // One pass over both runs, against a pass for each run.
                let continuous = leveled(runs, gain: gain)
                let separate = runs.flatMap { leveled([$0], gain: gain) }
                let difference = CaramelRuntime.relativeDifference(stream, continuous)
                #expect(difference <= 2e-3, "\(difference)")
                // The two differ where the second run starts: there, the separate limiter has its full gain.
                let start = runs[0].count
                let atStart = zip(continuous[start...].prefix(480), separate[start...].prefix(480))
                    .reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
                #expect(atStart > 0.02, "\(atStart)")
                #expect(CaramelRuntime.relativeDifference(stream, separate) > 10 * max(difference, 1e-3))

                // Executors with states of their own are two streams.
                var apart: [Float] = []
                for plan in plans {
                    let executor = CaramelSpeechExecutor(runtime: runtime, plan: plan, streamGainInDecibels: gain)
                    apart += try await collect(executor).flatMap { $0.channels[0] }
                }
                #expect(CaramelRuntime.relativeDifference(apart, separate) <= 2e-3)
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

            /// One take for a file is the run of a stream, mastered.
            @Test func wholeDeliveryWithOneTakeMastersTheRunOfAStream() async throws {
                let runtime = try await CaramelTiny.runtime()
                let whole = try wholePlan("The cat sat.", takes: 1)
                #expect(whole.takes == 1 && whole.isWhole)
                let pieces = try await collect(CaramelSpeechExecutor(runtime: runtime, plan: whole))
                #expect(pieces.count == 1)
                let direct = try await runtime.directSamples(of: whole)
                // The executor decodes the take in pieces with a state, which rounds its sums in another order.
                let mastered = CaramelMastering.master(direct, sampleRate: 48_000).samples
                #expect(CaramelRuntime.relativeDifference(pieces[0].channels[0], mastered) <= 1e-4)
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
                #expect(CaramelRuntime.relativeDifference(pieces[0].channels[0], direct) <= 1e-4)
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

            /// The steps of a whole run that a test has seen.
            private final class StepLog: Sendable {
                private let steps = Mutex<[CaramelSpeechExecutor.WholeRunStep]>([])
                var values: [CaramelSpeechExecutor.WholeRunStep] { steps.withLock { $0 } }
                func append(_ step: CaramelSpeechExecutor.WholeRunStep) { steps.withLock { $0.append(step) } }
            }

            /// Makes an executor that records its steps, and cancels its task after one of them.
            @CaramelDevice private func executor(
                runtime: CaramelRuntime,
                plan: CaramelPlan,
                log: StepLog,
                cancelsAfter: @escaping @Sendable (CaramelSpeechExecutor.WholeRunStep) -> Bool = { _ in false }
            ) -> CaramelSpeechExecutor {
                let executor = CaramelSpeechExecutor(runtime: runtime, plan: plan)
                executor.afterWholeRunStep = { step in
                    log.append(step)
                    if cancelsAfter(step) { withUnsafeCurrentTask { $0?.cancel() } }
                }
                return executor
            }

            /// The executor returns the take that scores best, also when that take is not the first.
            ///
            /// The small model's takes are too short for a score with its usual vocoder,
            /// so this runtime has a vocoder that makes 320 samples for each patch.
            @Test func wholeDeliveryReturnsAWinningTakeThatIsNotTheFirst() async throws {
                let runtime = try await CaramelTiny.runtime(vocoderRates: [8, 10])
                let text = "The cat sat on the mat. That hat sat. The mat."
                /// The takes of a seed and the index of the best, when every take has a score.
                @CaramelDevice func scored(seed: UInt64) throws -> (takes: [CaramelTakeSelector.Take], best: Int)? {
                    let plan = try wholePlan(text, seed: seed, masters: false)
                    #expect(plan.segments.count == 1)
                    let takes = try runtime.directTakes(of: plan)
                    let reference = try #require(runtime.voices[plan.voice]).vector
                    let terms = CaramelTakeSelector.terms(of: takes, reference: reference, sampleRate: 48_000)
                    let scores = terms.compactMap { $0?.score }
                    guard scores.count == takes.count else { return nil }
                    let best = CaramelTakeSelector.best(of: takes, reference: reference, sampleRate: 48_000)
                    // The winner is clear, and it is not the first take or a copy of it.
                    guard best > 0, scores[best] - scores[0] > 0.05, takes[best].samples != takes[0].samples else {
                        return nil
                    }
                    return (takes, best)
                }
                var found: (seed: UInt64, takes: [CaramelTakeSelector.Take], best: Int)?
                for seed in UInt64(1) ... 40 {
                    if let result = try await scored(seed: seed) {
                        found = (seed, result.takes, result.best)
                        break
                    }
                }
                let (seed, takes, best) = try #require(found, "No seed gave a winner after the first take.")
                let winner = takes[best].samples
                #expect(winner.count >= 5_760)

                let plain = try await collect(
                    CaramelSpeechExecutor(runtime: runtime, plan: try wholePlan(text, seed: seed, masters: false))
                )
                #expect(plain.count == 1)
                #expect(plain[0].channels[0] == winner)
                #expect(plain[0].channels[0] != takes[0].samples)

                let mastered = try await collect(
                    CaramelSpeechExecutor(runtime: runtime, plan: try wholePlan(text, seed: seed))
                )
                #expect(mastered.count == 1)
                #expect(mastered[0].channels[0] == CaramelMastering.master(winner, sampleRate: 48_000).samples)
                #expect(
                    mastered[0].channels[0] != CaramelMastering.master(takes[0].samples, sampleRate: 48_000).samples
                )
            }

            /// A cancellation after a known patch ends the run there.
            /// The next run can start while the cancelled executor is kept.
            @Test func wholeRunCancelledAfterAPatchMakesNoMorePatches() async throws {
                let runtime = try await CaramelTiny.runtime()
                // The run has more than three patches, so the cancellation is in the middle of it.
                let whole = StepLog()
                _ = try await collect(await executor(runtime: runtime, plan: try wholePlan("The cat sat."), log: whole))
                #expect(whole.values.contains(.patches(5)))

                for takes in [1, 4] {
                    let log = StepLog()
                    let cancelled = await executor(
                        runtime: runtime,
                        plan: try wholePlan("The cat sat.", takes: takes),
                        log: log,
                        cancelsAfter: { $0 == .patches(3) }
                    )
                    let task = Task { try await cancelled.next() }
                    await #expect(throws: CancellationError.self) { _ = try await task.value }
                    #expect(log.values == [.patches(1), .patches(2), .patches(3)])
                    #expect(runtime.admission.waitingCount == 0)

                    // The cancelled executor still exists, and it does not hold the runtime.
                    let pieces = try await collect(
                        CaramelSpeechExecutor(runtime: runtime, plan: try wholePlan("The cat sat."))
                    )
                    #expect(pieces.count == 1)
                    #expect(try await cancelled.next() == nil)
                }
            }

            /// A cancellation ends the decoding of a take between two of its pieces.
            @Test func wholeRunCancelledInTheDecodingStopsBetweenTwoPieces() async throws {
                let runtime = try await CaramelTiny.runtime()
                let framesPerPiece = CaramelSpeechExecutor.patchesPerDecodedPiece * 4
                let text = "The cat sat on the mat. That hat sat. The mat."
                // A take of this run has more frames than one piece.
                let whole = StepLog()
                _ = try await collect(await executor(runtime: runtime, plan: try wholePlan(text, takes: 1), log: whole))
                let decoded = whole.values.filter { if case .decoded = $0 { true } else { false } }
                #expect(decoded.first == .decoded(take: 0, frames: framesPerPiece))
                #expect(decoded.count >= 2, "\(whole.values)")

                let log = StepLog()
                let cancelled = await executor(
                    runtime: runtime,
                    plan: try wholePlan(text, takes: 1),
                    log: log,
                    cancelsAfter: { $0 == .decoded(take: 0, frames: framesPerPiece) }
                )
                let task = Task { try await cancelled.next() }
                await #expect(throws: CancellationError.self) { _ = try await task.value }
                #expect(log.values.last == .decoded(take: 0, frames: framesPerPiece))
                #expect(log.values.count { if case .decoded = $0 { true } else { false } } == 1)
                #expect(runtime.admission.waitingCount == 0)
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
                    let framesPerPiece = CaramelSpeechExecutor.patchesPerDecodedPiece * runtime.configuration.patchSize
                    let candidates = zip(takes.patches, takes.stopped).map { patches, stopped in
                        let frames = concatenated(patches, axis: 1)
                        return CaramelTakeSelector.Take(
                            latents: frames.asArray(Float.self),
                            featureSize: runtime.configuration.featureSize,
                            samples: runtime.vocoder.decode(frames, framesPerPiece: framesPerPiece) { _ in },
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

            /// A call in a cancelled task throws, and an error ends the executor's turn.
            /// The next run can then start while the executor that failed still exists.
            @Test func cancelledReadEndsTheTurnOfAnExecutorThatIsKept() async throws {
                let runtime = try await CaramelTiny.runtime()
                let executor = CaramelSpeechExecutor(runtime: runtime, plan: try plan())
                #expect(try await executor.next() != nil)
                #expect(runtime.admission.isBusy)
                let cancelled = Task {
                    withUnsafeCurrentTask { $0?.cancel() }
                    return try await executor.next()
                }
                await #expect(throws: CancellationError.self) { _ = try await cancelled.value }
                #expect(!runtime.admission.isBusy)

                let second = CaramelSpeechExecutor(runtime: runtime, plan: try plan("The cat sat."))
                let pieces = try await TestAudio.result(of: Task { try await collect(second) }).get()
                #expect(!pieces.isEmpty)
                // The executor that failed has ended: it returns no more audio, and it takes no new turn.
                #expect(try await executor.next() == nil)
                #expect(!runtime.admission.isBusy)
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
                    identities[file.path] = identity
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
