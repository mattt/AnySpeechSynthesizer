#if MLX
    import Foundation
    import MLX
    import Synchronization
    import Testing

    @testable import AnySpeechSynthesizer

    /// Tests of the executor with a small random model, which compute on the GPU and download nothing.
    @Suite(.serialized, .enabled(if: shouldRunMLXTests))
    struct CaramelExecutorTests {
        static let text = "The cat sat. The hat sat. That mat."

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

        /// Callers that ask for the same files at the same time share one load, and get one runtime.
        @Test func callersShareOneLoadOfADirectory() async throws {
            try await withTemporaryDirectory { root in
                try Data("weights".utf8).write(to: root.appending(path: CaramelCheckpoint.Path.model))
                let loads = LoadCount()
                let load: @Sendable (URL) async throws -> CaramelRuntime = { _ in
                    loads.increment()
                    try await Task.sleep(for: .milliseconds(50))
                    return try await CaramelTiny.runtime()
                }
                async let a = CaramelRuntime.shared(contentsOf: root, load: load)
                async let b = CaramelRuntime.shared(contentsOf: root, load: load)
                let (first, second) = try await (a, b)
                #expect(first === second)
                #expect(loads.value == 1)
                #expect(CaramelRuntime.isLoaded(contentsOf: root))
                let third = try await CaramelRuntime.shared(contentsOf: root, load: load)
                #expect(third === first)
                #expect(loads.value == 1)
            }
        }
    }

    final class LoadCount: Sendable {
        private let count = Mutex(0)
        var value: Int { count.withLock { $0 } }
        func increment() { count.withLock { $0 += 1 } }
    }
#endif
