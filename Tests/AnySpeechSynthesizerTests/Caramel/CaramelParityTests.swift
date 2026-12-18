#if MLX
    import AVFAudio
    import Foundation
    import MLX
    import Testing

    @testable import AnySpeechSynthesizer

    /// A run that asks for the comparison fails when it cannot compare.
    ///
    /// The tests of the comparison are disabled without the files or the index, and a disabled test passes.
    /// This test is enabled by the request alone, so a malformed or empty index is a failure and not a skip.
    @Suite(.enabled(if: CaramelParity.isRequested))
    struct CaramelParityRequestTests {
        @Test func requestedComparisonHasItsFilesAndItsCases() throws {
            #expect(CaramelFixture.isInstalled, "The model's files are not installed. Run: mise run prepare:caramel")
            let index = try CaramelParity.readIndex()
            #expect(index.revision == CaramelCheckpoint.caramel2.revision)
            #expect(!index.cases.isEmpty)
            let directory = try #require(CaramelParity.directory)
            #expect(!index.take_cases.isEmpty)
            for item in index.take_cases {
                #expect(item.patch_counts.count == 4 && item.terms.count == 4 && item.stopped.count == 4)
                #expect(
                    FileManager.default.fileExists(atPath: directory.appending(path: "\(item.name).safetensors").path)
                )
            }
            for item in index.cases {
                #expect(!item.ids.isEmpty && item.patchCount > 0 && item.sampleCount > 0)
                #expect(
                    FileManager.default.fileExists(atPath: directory.appending(path: "\(item.name).safetensors").path)
                )
            }
        }
    }

    /// Compares the port with tensors that Caramel-2's Python code wrote for whole runs.
    ///
    /// The suite runs with `ENABLE_CARAMEL_TESTS=1`, when the model's files are installed
    /// and `CARAMEL_PARITY_DIR` names the directory that `scripts/caramel-reference.sh` wrote.
    /// `mise run test:parity` sets both. The suite downloads nothing.
    @Suite(.enabled(if: CaramelParity.isEnabled), .serialized)
    struct CaramelParityTests {
        /// The tokens, and the sizes of the run that follow from their count.
        @Test(arguments: CaramelParity.caseNames)
        @CaramelDevice func tokensAndSizesAreEqual(name: String) async throws {
            let (runtime, item, _) = try await CaramelParity.load(name)
            let tokens = try runtime.tokens(for: item.text, tone: item.toneDescription, readsPauseTags: true)
            #expect(tokens == item.ids)
            let voice = try #require(runtime.voices[item.voice])
            let plan = try CaramelAcousticModel.plan(
                tokenCount: tokens.count,
                voiceLength: voice.length,
                maximumLength: runtime.configuration.maximumLength
            )
            #expect(plan.prefixLength == item.prefixLength)
            #expect(plan.patchLimit == item.cap)
            #expect(plan.cacheLength == item.cacheLength)
            #expect(runtime.schedule(stepCount: item.steps).schedule.skippedSteps == item.zero)
        }

        /// The noise of a seed. With equal noise, an app can use a seed from the Python code.
        @Test(arguments: CaramelParity.caseNames)
        @CaramelDevice func noiseOfASeedIsEqual(name: String) async throws {
            let (runtime, item, tensors) = try await CaramelParity.load(name)
            let noise = runtime.noise(seed: UInt64(item.seed), patchCount: item.cap)
            let expected = try CaramelParity.tensor("noise", in: tensors)
            #expect(noise.shape == expected.shape)
            let difference = CaramelParity.maximumDifference(noise, expected)
            print("parity: \(name) noise: \(difference)")
            #expect(difference == 0)
        }

        /// The hidden states after the models read the voice and the text, and the time embeddings.
        @Test(arguments: CaramelParity.caseNames)
        @CaramelDevice func prefillIsClose(name: String) async throws {
            let (runtime, item, tensors) = try await CaramelParity.load(name)
            let voice = try #require(runtime.voices[item.voice])
            let prefill = try runtime.model.prefill(tokens: item.ids, voice: voice)
            let hidden = CaramelParity.compare(prefill.hidden, try CaramelParity.tensor("prefill.lm_h", in: tensors))
            let residual = CaramelParity.compare(
                prefill.residual,
                try CaramelParity.tensor("prefill.res_h", in: tensors)
            )
            let table = stacked(runtime.schedule(stepCount: item.steps).timeEmbeddings, axis: 0)
            let times = CaramelParity.compare(table, try CaramelParity.tensor("time_table", in: tensors))
            print("parity: \(name) prefill hidden: \(hidden), residual: \(residual), time table: \(times)")
            #expect(hidden.relative <= CaramelParity.Tolerance.oneStage)
            #expect(residual.relative <= CaramelParity.Tolerance.oneStage)
            #expect(times.relative <= CaramelParity.Tolerance.oneStage)
        }

        /// Each Euler step of the first patch, from Python's own state before the step.
        @Test(arguments: CaramelParity.caseNames)
        @CaramelDevice func eachFlowStepOfTheFirstPatchIsClose(name: String) async throws {
            let (runtime, item, tensors) = try await CaramelParity.load(name)
            let dtype = runtime.model.dtype
            let schedule = runtime.schedule(stepCount: item.steps)
            let conditions = try CaramelParity.tensor("first.mu", in: tensors).asType(dtype)
            let bothConditions = concatenated([conditions, MLXArray.zeros(like: conditions)], axis: 0)
            let previous = runtime.model.flowPrevious(
                MLXArray.zeros([1, runtime.configuration.patchSize, runtime.configuration.featureSize], dtype: dtype)
            )
            var state = try CaramelParity.tensor("noise", in: tensors)[0].asType(dtype)
            var worst = CaramelParity.Difference(absolute: 0, relative: 0)
            for step in item.zero ..< item.steps {
                let output = runtime.model.flowStep([
                    state, bothConditions, schedule.timeEmbeddings[step], previous, schedule.weights[step],
                    schedule.timeSteps[step],
                ])[0]
                let expected = try CaramelParity.tensor("first.flow.\(step)", in: tensors)
                let difference = CaramelParity.compare(output, expected)
                worst = CaramelParity.Difference(
                    absolute: max(worst.absolute, difference.absolute),
                    relative: max(worst.relative, difference.relative)
                )
                state = expected.asType(dtype)
            }
            print("parity: \(name) worst flow step of the first patch: \(worst)")
            #expect(worst.relative <= CaramelParity.Tolerance.oneStage)
        }

        /// A whole run from Python's noise: the patches, the stop, and the audio.
        @Test(arguments: CaramelParity.caseNames)
        @CaramelDevice func wholeRunFromPythonsNoise(name: String) async throws {
            let (runtime, item, tensors) = try await CaramelParity.load(name)
            let expected = try CaramelParity.tensor("patches", in: tensors)
            var generation = try runtime.makeGeneration(
                tokens: item.ids,
                voice: item.voice,
                seed: UInt64(item.seed),
                stepCount: item.steps,
                noise: try CaramelParity.tensor("noise", in: tensors).asType(runtime.model.dtype)
            )
            var patches: [MLXArray] = []
            var stops: [Int] = []
            var differences: [CaramelParity.Difference] = []
            while let patch = runtime.nextPatch(of: &generation) {
                if patches.count < item.patchCount {
                    differences.append(CaramelParity.compare(patch, expected[patches.count]))
                }
                patches.append(patch)
                stops.append(Int(generation.lastStopDecision))
            }
            let relative = differences.map(\.relative)
            print("parity: \(name) each patch: \(relative.map { String(format: "%.3f", $0) }.joined(separator: " "))")
            print(
                "parity: \(name) patches: \(patches.count) of \(item.patchCount); relative difference of patch 1: "
                    + "\(relative.first ?? .nan), median: \(relative.sorted()[relative.count / 2]), "
                    + "worst: \(relative.max() ?? .nan); stops equal: \(stops == item.stops)"
            )
            #expect(relative[0] <= CaramelParity.Tolerance.firstPatch)
            #expect(patches.count == item.patchCount)
            #expect(stops == item.stops)

            var state: CaramelVocoder.StreamState? = CaramelVocoder.StreamState()
            var audio: [Float] = []
            for start in stride(from: 0, to: patches.count, by: 2) {
                let piece = concatenated(Array(patches[start ..< min(start + 2, patches.count)]), axis: 1)
                audio += runtime.vocoder.decode(piece, state: &state)
            }
            let reference = try CaramelParity.tensor("audio.stream", in: tensors).asArray(Float.self)
            #expect(audio.count == reference.count)
            if audio.count == reference.count {
                let distance = CaramelParity.logSpectralDistance(audio, reference)
                let level = CaramelParity.levelDifference(audio, reference)
                print("parity: \(name) audio: log-spectral distance \(distance) dB, level difference \(level) dB")
                #expect(distance <= CaramelParity.Tolerance.logSpectralDistance)
                #expect(abs(level) <= CaramelParity.Tolerance.levelDifference)
            }
        }

        /// The vocoder alone, from Python's patches: in pieces with a state, and in one call.
        @Test(arguments: CaramelParity.caseNames)
        @CaramelDevice func vocoderIsCloseFromPythonsPatches(name: String) async throws {
            let (runtime, item, tensors) = try await CaramelParity.load(name)
            let patches = try CaramelParity.tensor("patches", in: tensors)
            var state: CaramelVocoder.StreamState? = CaramelVocoder.StreamState()
            var pieces: [Float] = []
            for start in stride(from: 0, to: item.patchCount, by: 2) {
                let piece = patches[start ..< min(start + 2, item.patchCount)]
                    .reshaped([1, -1, runtime.configuration.featureSize])
                pieces += runtime.vocoder.decode(piece, state: &state)
            }
            var none: CaramelVocoder.StreamState?
            let frames = patches.reshaped([1, -1, runtime.configuration.featureSize])
            let whole = runtime.vocoder.decode(frames, state: &none)
            let stream = CaramelParity.maximumDifference(
                pieces,
                try CaramelParity.tensor("audio.stream", in: tensors).asArray(Float.self)
            )
            let single = CaramelParity.maximumDifference(
                whole,
                try CaramelParity.tensor("audio.whole", in: tensors).asArray(Float.self)
            )
            // A whole take is decoded four patches at a time, as the executor does for a file.
            let taken = runtime.vocoder.decode(
                frames,
                framesPerPiece: CaramelSpeechExecutor.patchesPerDecodedPiece * runtime.configuration.patchSize
            ) { _ in }
            let take = CaramelParity.maximumDifference(
                taken,
                try CaramelParity.tensor("audio.whole", in: tensors).asArray(Float.self)
            )
            print(
                "parity: \(name) vocoder in pieces: \(stream), in one call: \(single), "
                    + "in pieces of \(CaramelSpeechExecutor.patchesPerDecodedPiece) patches: \(take)"
            )
            #expect(CaramelSpeechExecutor.patchesPerDecodedPiece == 4)
            #expect(pieces.count == item.sampleCount)
            #expect(taken.count == item.sampleCount)
            #expect(stream <= CaramelParity.Tolerance.vocoder)
            #expect(single <= CaramelParity.Tolerance.vocoder)
            #expect(take <= CaramelParity.Tolerance.vocoder)
        }

        /// The public interface, with the port's own noise: a stream has the number of samples of Python's run.
        ///
        /// Python's code makes one run for a whole text. The port makes one run for each sentence,
        /// so the lengths are equal only for a text of one sentence.
        /// For a text of more sentences, the test checks the form of the stream.
        ///
        /// Python's `stream` has the vocoder's samples, so the stream of this test has no gain:
        /// the comparison is before the gain of the package.
        @Test(arguments: CaramelParity.caseNames)
        func synthesizerGivesTheLengthOfPythonsRun(name: String) async throws {
            let item = try CaramelParity.item(name)
            var options = SynthesisOptions()
            options[custom: CaramelSpeechSynthesisModel.self] = .init(
                tone: CaramelSpeechSynthesisModel.Tone(named: item.tone),
                seed: UInt64(item.seed),
                steps: item.steps,
                mastersLoudness: false
            )
            let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
            let stream = synthesizer.streamSynthesis(
                of: .caramel(item.text),
                voice: SpeechSynthesizer.Voice(id: item.voice),
                options: options
            )
            var frameCount = 0
            var pieceCount = 0
            var samples: [Float] = []
            for try await audio in stream {
                #expect(audio.samples.sampleRate == 48_000)
                #expect(audio.samples.channelCount == 1)
                #expect(audio.wordMarkers == nil)
                #expect(audio.framePosition == AVAudioFramePosition(frameCount))
                frameCount += audio.samples.frameCount
                pieceCount += 1
                samples += audio.samples.channels[0]
            }
            // The pieces are the samples of the sentences' runs in order.
            // Pieces in another order have the same length, spectrum, and level, so this compares samples.
            let plan = try CaramelPlan(
                request: SpeechSynthesisRequest(
                    text: .caramel(item.text),
                    voice: SpeechSynthesizer.Voice(id: item.voice),
                    options: options,
                    delivery: .incremental
                ),
                capabilities: CaramelSpeechSynthesisModel().capabilities
            )
            #expect(plan.steps == item.steps && !plan.appliesStreamGain)
            let direct = try await CaramelFixture.installedRuntime().directSamples(of: plan)
            let order = CaramelRuntime.relativeDifference(samples, direct)
            print("parity: \(name) public stream against the runs in order: \(order)")
            #expect(order <= CaramelParity.Tolerance.sameRun)
            let segments = CaramelPlan.segments(of: item.text, keepingPauseTags: true)
            // A text of one run is Python's run. Its audio has the limits of a whole run from Python's noise,
            // because this run starts from the port's own noise of the same seed, which is equal.
            let reference = try await CaramelParity.streamAudio(name)
            if segments.count == 1, reference.count == samples.count {
                let distance = await CaramelParity.logSpectralDistance(samples, reference)
                let level = CaramelParity.levelDifference(samples, reference)
                print(
                    "parity: \(name) public stream without the gain against Python's stream: "
                        + "log-spectral distance \(distance) dB, level difference \(level) dB"
                )
                #expect(distance <= CaramelParity.Tolerance.logSpectralDistance)
                #expect(abs(level) <= CaramelParity.Tolerance.levelDifference)
            }
            print(
                "parity: \(name) public stream: \(frameCount) samples in \(pieceCount) pieces, \(segments.count) runs"
            )
            if segments.count == 1 {
                #expect(frameCount == item.sampleCount)
                #expect(pieceCount == (item.patchCount + 1) / 2)
            } else {
                #expect(frameCount > 0)
                #expect(frameCount.isMultiple(of: 7680))
            }
        }
    }

    /// Compares the takes, the choice among them, and the mastering with `generate` of the Python code.
    @Suite(.enabled(if: CaramelParity.isEnabled), .serialized)
    struct CaramelParityTakeTests {
        /// The scores, from Python's patches: the port's vocoder and the port's measures give Python's terms and choice.
        @Test(arguments: CaramelParity.takeCaseNames)
        @CaramelDevice func scoresOfPythonsTakesAreEqual(name: String) async throws {
            let (runtime, item, tensors) = try await CaramelParity.loadTakes(name)
            var takes: [CaramelTakeSelector.Take] = []
            for index in 0 ..< 4 {
                let frames = try CaramelParity.tensor("take.\(index).patches", in: tensors)
                var none: CaramelVocoder.StreamState?
                let samples = runtime.vocoder.decode(frames, state: &none)
                let reference = try CaramelParity.tensor("take.\(index).audio", in: tensors).asArray(Float.self)
                #expect(CaramelParity.maximumDifference(samples, reference) <= CaramelParity.Tolerance.vocoder)
                #expect(frames.dim(1) == item.patch_counts[index] * runtime.configuration.patchSize)
                takes.append(
                    CaramelTakeSelector.Take(
                        latents: frames.asArray(Float.self),
                        featureSize: runtime.configuration.featureSize,
                        samples: samples,
                        stopped: item.stopped[index]
                    )
                )
            }
            let voice = try #require(runtime.voices[item.voice])
            let terms = CaramelTakeSelector.terms(of: takes, reference: voice.vector, sampleRate: 48_000)
            for (index, expected) in item.terms.enumerated() {
                let term = try #require(terms[index])
                print("parity: \(name) take \(index): score \(term.score), Python \(expected.score)")
                #expect(abs(term.harmonicClarity - expected.hnr) < 1e-3)
                #expect(abs(term.fryFraction - expected.fry_frac) < 1e-9)
                #expect(abs(term.bleed - expected.bleed) < 1e-3)
                #expect(abs(term.similarity - expected.sim) < 1e-4)
                #expect(abs(term.durationDeviation - expected.dur_dev) < 1e-9)
                #expect(abs(term.score - expected.score) < 5e-3)
            }
            #expect(CaramelTakeSelector.best(of: takes, reference: voice.vector, sampleRate: 48_000) == item.best)
        }

        /// The mastering, from Python's chosen take: the samples of `_master_audio` without its Opus step.
        @Test(arguments: CaramelParity.takeCaseNames)
        @CaramelDevice func masteringOfPythonsTakeIsEqual(name: String) async throws {
            let (_, item, tensors) = try await CaramelParity.loadTakes(name)
            let take = try CaramelParity.tensor("take.\(item.best).audio", in: tensors).asArray(Float.self)
            let expected = try CaramelParity.tensor("mastered", in: tensors).asArray(Float.self)
            let result = CaramelMastering.master(take, sampleRate: 48_000)
            let difference = CaramelParity.maximumDifference(result.samples, expected)
            print("parity: \(name) mastering: \(difference), loudness before \(result.loudnessBefore ?? .nan)")
            #expect(difference <= CaramelParity.Tolerance.mastering)
            #expect(abs(try #require(result.loudnessBefore) - (try #require(item.loudness_before))) < 1e-4)
        }

        /// The port's own takes: the first patch of each take is Python's, and the takes have lengths like Python's.
        ///
        /// Each patch is an input of the next, so a rounding difference grows, and after some patches a take
        /// of the port differs from Python's as two takes of one text do. Such a take can end at another patch,
        /// and then the scores and the choice are those of other audio. So the test has limits on the first patch
        /// of each take, which shows that each take starts from Python's noise in a batch like Python's,
        /// and on the lengths. It compares the choice and the audio only when every take has Python's length.
        @Test(arguments: CaramelParity.takeCaseNames)
        @CaramelDevice func takesOfThePortAreThoseOfPython(name: String) async throws {
            let (runtime, item, tensors) = try await CaramelParity.loadTakes(name)
            let tokens = try runtime.tokens(for: item.text, tone: item.toneDescription, readsPauseTags: true)
            #expect(tokens == item.ids)
            var takes = try runtime.makeTakes(
                tokens: tokens,
                voice: item.voice,
                seed: UInt64(item.seed),
                stepCount: item.steps,
                count: 4
            )
            while !takes.isFinished { runtime.advance(&takes) }
            print(
                "parity: \(name) takes of \(takes.patches.map(\.count)) patches, Python \(item.patch_counts); "
                    + "stopped \(takes.stopped), Python \(item.stopped)"
            )
            let lengths = takes.patches.map { Double($0.count) }
            let median = CaramelSignal.median(item.patch_counts.map(Double.init))
            #expect(abs(CaramelSignal.median(lengths) - median) <= CaramelParity.Tolerance.takeLength * median)
            #expect(takes.stopped.count { $0 } >= item.stopped.count { $0 } - 1)
            var candidates: [CaramelTakeSelector.Take] = []
            for (index, patches) in takes.patches.enumerated() {
                let frames = concatenated(patches, axis: 1)
                let expected = try CaramelParity.tensor("take.\(index).patches", in: tensors)
                let size = runtime.configuration.patchSize
                let first = CaramelParity.compare(frames[0..., ..<size], expected[0..., ..<size])
                print("parity: \(name) take \(index) first patch: \(first)")
                let shared = min(patches.count, item.patch_counts[index])
                let each = (0 ..< shared).map { patch in
                    CaramelParity.compare(
                        frames[0..., (patch * size) ..< ((patch + 1) * size)],
                        expected[0..., (patch * size) ..< ((patch + 1) * size)]
                    ).relative
                }
                print(
                    "parity: \(name) take \(index) each patch: "
                        + each.map { String(format: "%.3f", $0) }.joined(separator: " ")
                )
                #expect(first.relative <= CaramelParity.Tolerance.firstPatch)
                var none: CaramelVocoder.StreamState?
                candidates.append(
                    CaramelTakeSelector.Take(
                        latents: frames.asType(.float32).asArray(Float.self),
                        featureSize: runtime.configuration.featureSize,
                        samples: runtime.vocoder.decode(frames, state: &none),
                        stopped: takes.stopped[index]
                    )
                )
            }
            let voice = try #require(runtime.voices[item.voice])
            let terms = CaramelTakeSelector.terms(of: candidates, reference: voice.vector, sampleRate: 48_000)
            let best = CaramelTakeSelector.best(of: candidates, reference: voice.vector, sampleRate: 48_000)
            print(
                "parity: \(name) scores \(terms.map { $0?.score ?? .nan }), Python \(item.terms.map(\.score)); "
                    + "best \(best), Python \(item.best), margin \(item.margin)"
            )
            let mastered = CaramelMastering.master(candidates[best].samples, sampleRate: 48_000).samples
            #expect(mastered.allSatisfy { abs(Double($0)) <= CaramelMastering.ceiling + 1e-6 })
            guard takes.patches.map(\.count) == item.patch_counts else { return }
            // Scores of two takes that are nearly equal can change places with the rounding of the patches.
            if item.margin > 0.1 { #expect(best == item.best) }
            guard best == item.best else { return }
            let expected = try CaramelParity.tensor("mastered", in: tensors).asArray(Float.self)
            let distance = CaramelParity.logSpectralDistance(mastered, expected)
            let level = CaramelParity.levelDifference(mastered, expected)
            print("parity: \(name) mastered audio: log-spectral distance \(distance) dB, level difference \(level) dB")
            #expect(distance <= CaramelParity.Tolerance.logSpectralDistance)
            #expect(abs(level) <= CaramelParity.Tolerance.levelDifference)
        }

        /// A text in pieces: the sentences that arrive while the model speaks the first sentence
        /// are one run, which has the samples of a stream of their text.
        @Test func textThatArrivesDuringARunIsOneRunOfTheModel() async throws {
            let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
            /// The samples of a text's stream at the vocoder's own level.
            func samples(of text: String) async throws -> [Float] {
                var options = SynthesisOptions()
                options[custom: CaramelSpeechSynthesisModel.self] = .init(mastersLoudness: false)
                var samples: [Float] = []
                for try await audio in synthesizer.streamSynthesis(of: SpeechText(text), options: options) {
                    samples += audio.samples.channels[0]
                }
                return samples
            }
            let first = "The birch canoe slid on the smooth planks, and the crew glued the sheet to the wall. "
            // The last sentence is complete only when the text ends.
            let rest = "It was cold. The sky was grey. Nobody spoke."
            #expect(CaramelPlan.segments(of: rest, keepingPauseTags: false) == [rest])

            let (base, continuation) = AsyncThrowingStream.makeStream(of: String.self)
            let text = CountingText(base: base)
            let events = Shared<[TextReadAhead.Event]>([])
            // The first sentence is complete with the first letter of the second.
            continuation.yield(first + "I")
            var pieces: [Float] = []
            var position: AVAudioFramePosition = 0
            var isFirst = true
            // The reader of the text is made in this task, so it reports its events here.
            try await TextReadAhead.$observer.withValue({ event in events.update { $0.append(event) } }) {
                for try await audio in synthesizer.streamSynthesis(of: text) {
                    #expect(audio.framePosition == position)
                    position += AVAudioFramePosition(audio.samples.frameCount)
                    pieces += audio.samples.channels[0]
                    guard isFirst else { continue }
                    isFirst = false
                    // The rest of the text arrives word by word while the model speaks the first sentence.
                    // A stream that read an element only when it had no sentence would speak "It was cold." alone.
                    let words = rest.dropFirst().split(separator: " ").map(String.init)
                    for (index, word) in words.enumerated() {
                        continuation.yield(index == words.count - 1 ? word : word + " ")
                    }
                    // The reader asks for the element after the last word, so it has all the words.
                    // Then the text ends, and the reader has the end before this task asks for more audio.
                    try await TestAudio.wait { text.requests.value == words.count + 2 }
                    continuation.finish()
                    try await TestAudio.wait { events.value.last == .ended }
                }
            }
            // The stream has one gain and one limiter for both runs: the gain starts anew with the second run,
            // and the limiter goes on. So the expected audio is one pass over the two runs without the gain.
            var level = CaramelStreamLevel(sampleRate: 48_000)
            var expected: [Float] = []
            for run in [try await samples(of: first), try await samples(of: rest)] {
                level.startRun()
                expected += level.apply(to: run)
            }
            #expect(pieces.count == expected.count)
            let difference = CaramelRuntime.relativeDifference(pieces, expected)
            print("parity: text in pieces against the two runs: \(pieces.count) samples, difference \(difference)")
            #expect(difference <= CaramelParity.Tolerance.sameRun)
        }

        /// The public interface: one value of a text is the chosen take of the port, mastered.
        @Test(arguments: CaramelParity.takeCaseNames)
        func synthesizerGivesTheMasteredTake(name: String) async throws {
            let item = try #require(CaramelParity.index?.take_cases.first { $0.name == name })
            var options = SynthesisOptions()
            options[custom: CaramelSpeechSynthesisModel.self] = .init(
                tone: CaramelSpeechSynthesisModel.Tone(named: item.tone),
                seed: UInt64(item.seed)
            )
            let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
            let audio = try await synthesizer.synthesize(
                .caramel(item.text),
                voice: SpeechSynthesizer.Voice(id: item.voice),
                options: options
            )
            let samples = audio.samples.channels[0]
            #expect(audio.samples.sampleRate == 48_000)
            // The length is that of a take: a whole number of patches, near the lengths of Python's takes.
            #expect(samples.count.isMultiple(of: 7680))
            let median = CaramelSignal.median(item.patch_counts.map(Double.init))
            #expect(abs(Double(samples.count / 7680) - median) <= 2 * CaramelParity.Tolerance.takeLength * median)
            let loudness = CaramelSignal.integratedLoudness(samples.map(Double.init), sampleRate: 48_000)
            let peak = samples.reduce(0) { max($0, abs($1)) }
            print("parity: \(name) public value: \(samples.count) samples, \(loudness) LUFS, peak \(peak)")
            // The gain aims for the target. The limiter takes a part of a decibel away, as in Python.
            #expect(loudness <= CaramelMastering.targetLoudness + 0.06)
            #expect(loudness >= CaramelMastering.targetLoudness - 0.5)
            #expect(Double(peak) <= CaramelMastering.ceiling + 1e-6)
        }
    }

    /// The reference values of the parity tests, and the measures that compare with them.
    enum CaramelParity {
        /// The limits of the comparisons. See the README's section on parity for the reasons.
        enum Tolerance {
            /// One stage from Python's own inputs: the greatest difference, as a part of the greatest value.
            static let oneStage: Float = 0.02
            /// The first patch of a run from Python's noise, after the prefill and every Euler step.
            static let firstPatch: Float = 0.05
            /// The vocoder in float32 from Python's patches: the greatest difference of a sample.
            static let vocoder: Float = 1e-4
            /// The audio of a whole run: the mean difference of the log-magnitude spectra, in decibels.
            static let logSpectralDistance: Float = 3
            /// The audio of a whole run: the difference of the levels, in decibels.
            static let levelDifference: Float = 2
            /// The takes of a whole run: the difference of the median length from Python's, as a part of it.
            static let takeLength = 0.25
            /// The mastering in float64 from Python's take: the greatest difference of a sample.
            static let mastering: Float = 1e-4
            /// The samples of the public stream and of the same runs made directly, as a part of the peak.
            static let sameRun: Float = 1e-3
        }

        struct Item: Decodable, Sendable {
            var name: String
            var text: String
            var voice: String
            var tone: String
            var steps: Int
            var seed: Int
            var ids: [Int32]
            var prefixLength: Int
            var cap: Int
            var cacheLength: Int
            var zero: Int
            var stops: [Int]
            var patchCount: Int
            var sampleCount: Int

            enum CodingKeys: String, CodingKey {
                case name, text, voice, tone, steps, seed, ids, cap, zero, stops
                case prefixLength = "prefix_length"
                case cacheLength = "cache_length"
                case patchCount = "patch_count"
                case sampleCount = "sample_count"
            }

            /// The description that the model reads for the tone's name.
            var toneDescription: String {
                CaramelSpeechSynthesisModel.Tone(named: tone)?.description ?? ""
            }
        }

        /// A run with four takes, as `generate` of the Python code makes it.
        struct TakeItem: Decodable, Sendable {
            struct Terms: Decodable, Sendable {
                var hnr: Double
                var fry_frac: Double
                var bleed: Double
                var sim: Double
                var dur_dev: Double
                var score: Double
            }

            var name: String
            var text: String
            var voice: String
            var tone: String
            var steps: Int
            var seed: Int
            var ids: [Int32]
            var patch_counts: [Int]
            var stopped: [Bool]
            var loudness_before: Double?
            var best: Int
            var terms: [Terms]

            var toneDescription: String {
                CaramelSpeechSynthesisModel.Tone(named: tone)?.description ?? ""
            }

            /// The difference of the best score and the next one. A choice with a small difference is not certain.
            var margin: Double {
                let scores = terms.map(\.score).sorted(by: >)
                return scores.count > 1 ? scores[0] - scores[1] : .infinity
            }
        }

        struct Index: Decodable, Sendable {
            var revision: String
            var mlx: String
            var cases: [Item]
            var take_cases: [TakeItem]
        }

        struct Difference: CustomStringConvertible {
            /// The greatest difference of two values.
            var absolute: Float
            /// The greatest difference, as a part of the greatest reference value.
            var relative: Float

            var description: String { "\(absolute) (\(relative * 100)% of the peak)" }
        }

        /// The directory of the reference tensors, or `nil` when the environment names none.
        static var directory: URL? {
            ProcessInfo.processInfo.environment["CARAMEL_PARITY_DIR"].map { URL(fileURLWithPath: $0) }
        }

        static let index: Index? = try? readIndex()

        /// Reads the index of the reference tensors.
        ///
        /// - Throws: An error when the environment names no directory, or the index is absent or malformed.
        static func readIndex() throws -> Index {
            let directory = try #require(directory)
            return try JSONDecoder().decode(Index.self, from: Data(contentsOf: directory.appending(path: "cases.json")))
        }

        /// Whether the environment asks for the comparison: it enables the tests and names the reference tensors.
        static var isRequested: Bool { shouldRunCaramelTests && directory != nil }

        static var isEnabled: Bool {
            shouldRunCaramelTests && CaramelFixture.isInstalled && index != nil
        }

        static var caseNames: [String] { index?.cases.map(\.name) ?? [] }

        static var takeCaseNames: [String] { index?.take_cases.map(\.name) ?? [] }

        /// The loaded model, a case with takes, and the case's tensors.
        @CaramelDevice static func loadTakes(_ name: String) async throws -> (
            CaramelRuntime, TakeItem, [String: MLXArray]
        ) {
            let item = try #require(index?.take_cases.first { $0.name == name })
            let directory = try #require(directory)
            let runtime = try await CaramelFixture.installedRuntime()
            CaramelRuntime.hold(runtime)
            let tensors = try loadArrays(url: directory.appending(path: "\(name).safetensors"))
            return (runtime, item, tensors)
        }

        static func item(_ name: String) throws -> Item {
            try #require(index?.cases.first { $0.name == name })
        }

        /// The loaded model, a case, and the case's tensors.
        @CaramelDevice static func load(_ name: String) async throws -> (CaramelRuntime, Item, [String: MLXArray]) {
            let item = try item(name)
            let directory = try #require(directory)
            let runtime = try await CaramelFixture.installedRuntime()
            // The tests of a run follow each other, so the hold keeps one copy of the weights for all of them.
            CaramelRuntime.hold(runtime)
            let tensors = try loadArrays(url: directory.appending(path: "\(name).safetensors"))
            return (runtime, item, tensors)
        }

        /// The audio of Python's `stream` for a case, which has no gain.
        @CaramelDevice static func streamAudio(_ name: String) async throws -> [Float] {
            let (_, _, tensors) = try await load(name)
            return try tensor("audio.stream", in: tensors).asArray(Float.self)
        }

        @CaramelDevice static func tensor(_ name: String, in tensors: [String: MLXArray]) throws -> MLXArray {
            try #require(tensors[name], "The reference has no tensor with the name \(name).")
        }

        @CaramelDevice static func maximumDifference(_ value: MLXArray, _ reference: MLXArray) -> Float {
            abs(value.asType(.float32) - reference.asType(.float32)).max().item(Float.self)
        }

        @CaramelDevice static func compare(_ value: MLXArray, _ reference: MLXArray) -> Difference {
            let absolute = maximumDifference(value.reshaped(reference.shape), reference)
            let peak = abs(reference.asType(.float32)).max().item(Float.self)
            return Difference(absolute: absolute, relative: absolute / max(peak, .leastNormalMagnitude))
        }

        static func maximumDifference(_ value: [Float], _ reference: [Float]) -> Float {
            guard value.count == reference.count else { return .infinity }
            return zip(value, reference).reduce(0) { max($0, abs($1.0 - $1.1)) }
        }

        /// The mean absolute difference of the log-magnitude spectra of two signals, in decibels.
        ///
        /// The spectra are of frames of 1,024 samples with a Hann window, with a floor 60 dB below the reference's peak.
        @CaramelDevice static func logSpectralDistance(_ value: [Float], _ reference: [Float]) -> Float {
            let size = 1_024
            let frames = min(value.count, reference.count) / size
            guard frames > 0 else { return .infinity }
            let window = MLXArray((0 ..< size).map { 0.5 - 0.5 * cos(2 * Float.pi * Float($0) / Float(size)) })
            func spectrum(_ samples: [Float]) -> MLXArray {
                let framed = MLXArray(Array(samples[..<(frames * size)]), [frames, size]) * window
                return abs(MLXFFT.rfft(framed, axis: -1))
            }
            let (first, second) = (spectrum(value), spectrum(reference))
            let floor = second.max() * Float(1e-3)
            let decibels = 20 * (log10(maximum(first, floor)) - log10(maximum(second, floor)))
            return mean(abs(decibels)).item(Float.self)
        }

        /// The level of one signal over the level of another, in decibels.
        static func levelDifference(_ value: [Float], _ reference: [Float]) -> Float {
            20 * log10(TestAudio.level(value) / max(TestAudio.level(reference), .leastNormalMagnitude))
        }
    }
#endif
