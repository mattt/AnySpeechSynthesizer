#if MLX
    import Foundation
    import MLX
    import Testing

    @testable import AnySpeechSynthesizer

    /// Tests of the arithmetic that the port does in Swift, against values from Caramel-2's Python code.
    ///
    /// The tests compute nothing with MLX, so they run in every build with the MLX trait.
    @Suite struct CaramelArithmeticTests {
        struct ScheduleCase: Decodable {
            var steps: Int
            var times: [Float]
            var weights: [Float]
            var zero: Int
        }

        /// The times, the guidance weights, and the skipped steps of each schedule.
        ///
        /// The times can differ from NumPy's by one unit in the last place,
        /// because NumPy's cosine of a float32 array is not the C library's `cosf`.
        @Test func schedulesAreThoseOfPython() throws {
            let cases = try CaramelFixture.decode([ScheduleCase].self, from: "schedules.json")
            #expect(cases.map(\.steps) == [2, 7, 10, 16, 64])
            for item in cases {
                let schedule = CaramelSchedule(stepCount: item.steps)
                #expect(schedule.skippedSteps == item.zero)
                #expect(schedule.weights == item.weights)
                #expect(schedule.times.count == item.times.count)
                for (time, expected) in zip(schedule.times, item.times) {
                    #expect(abs(time - expected) <= expected.ulp, "\(item.steps) steps: \(time) and \(expected)")
                }
                #expect(schedule.timeSteps.count == item.steps)
                #expect(schedule.times.first == 1)
                #expect(schedule.times.last == 0)
            }
        }

        struct RotaryCase: Decodable {
            var positions: [Int]
            var cos: [[Float]]
            var sin: [[Float]]
        }

        /// The rows of the rotation table for six positions, with the configuration of Caramel-2.
        @Test func rotationTableIsThatOfPython() throws {
            let configuration = try CaramelFixture.decode(CaramelConfiguration.self, from: "config.json")
            let backbone = configuration.backbone
            let item = try CaramelFixture.decode(RotaryCase.self, from: "rotary-table.json")
            var worst: Float = 0
            for (index, position) in item.positions.enumerated() {
                let row = CaramelRotaryTable.row(
                    position: position,
                    headSize: backbone.headSize,
                    base: backbone.rotaryBase,
                    maximumPosition: backbone.maximumPosition,
                    originalMaximumPosition: backbone.originalMaximumPosition,
                    shortFactors: backbone.shortFactors,
                    longFactors: backbone.longFactors
                )
                #expect(row.cos.count == backbone.headSize)
                for (value, expected) in zip(row.cos + row.sin, item.cos[index] + item.sin[index]) {
                    worst = max(worst, abs(value - expected))
                }
            }
            // The angles reach 8,191 radians in float32, where one unit in the last place of the angle is 0.001.
            // NumPy and the C library can round the power and the product differently by that unit.
            #expect(worst <= 2e-3, "The greatest difference is \(worst).")
        }

        struct TimeCase: Decodable {
            var time: Float
            var values: [Float]
        }

        /// The sines and the cosines of a time, before the estimator's layers.
        @Test func timeEmbeddingIsThatOfPython() throws {
            let cases = try CaramelFixture.decode([TimeCase].self, from: "time-embeddings.json")
            var worst: Float = 0
            for item in cases {
                let values = CaramelFlowEstimator.sinusoidalEmbedding(of: item.time, size: item.values.count)
                #expect(values.count == item.values.count)
                for (value, expected) in zip(values, item.values) { worst = max(worst, abs(value - expected)) }
            }
            // The angles reach 1,000 radians in float32, where one unit in the last place is 0.00006.
            #expect(worst <= 2e-4, "The greatest difference is \(worst).")
        }

        /// The sizes of a run, as `_prepare_prefix` computes them.
        @Test func runSizesFollowTheTokenCount() throws {
            var plan = try CaramelAcousticModel.plan(tokenCount: 20, voiceLength: 61, maximumLength: 8192)
            #expect(plan.prefixLength == 81)
            #expect(plan.patchLimit == 124)
            #expect(plan.cacheLength == 512)
            // A long text doubles the cache until the run fits.
            plan = try CaramelAcousticModel.plan(tokenCount: 200, voiceLength: 61, maximumLength: 8192)
            #expect(plan.patchLimit == 1204)
            #expect(plan.cacheLength == 2048)
            // The cache does not grow past the model's limit, and the run ends before the cache is full.
            plan = try CaramelAcousticModel.plan(tokenCount: 2000, voiceLength: 61, maximumLength: 8192)
            #expect(plan.cacheLength == 8192)
            #expect(plan.patchLimit == 4096)
            plan = try CaramelAcousticModel.plan(tokenCount: 30, voiceLength: 5, maximumLength: 128)
            #expect(plan.cacheLength == 128)
            #expect(plan.patchLimit == 92)
        }

        /// The voice, the tokens with the audio token, and one patch must fit the model's positions.
        @Test func runThatDoesNotFitTheModelIsRefused() throws {
            // Caramel-2: 61 positions of the voice, 8,130 tokens, and 1 patch are 8,192 positions.
            let plan = try CaramelAcousticModel.plan(tokenCount: 8130, voiceLength: 61, maximumLength: 8192)
            #expect(plan.prefixLength == 8191)
            #expect(plan.patchLimit == 1)
            #expect(plan.cacheLength == 8192)
            for tokenCount in [8131, 8192, 9003] {
                #expect {
                    _ = try CaramelAcousticModel.plan(tokenCount: tokenCount, voiceLength: 61, maximumLength: 8192)
                } throws: { error in
                    (error as? SpeechSynthesisError)?.kind == .invalidText
                }
            }
            _ = try CaramelAcousticModel.plan(tokenCount: 122, voiceLength: 5, maximumLength: 128)
            #expect(throws: SpeechSynthesisError.self) {
                _ = try CaramelAcousticModel.plan(tokenCount: 123, voiceLength: 5, maximumLength: 128)
            }
        }

        @Test func configurationWithAValueThatTheCodeCannotUseIsRefused() throws {
            _ = try CaramelTiny.configuration()
            for (old, new) in [
                ("\"head_dim\": 8, \"rms_eps\"", "\"head_dim\": 7, \"rms_eps\""),
                ("\"patch_size\": 4", "\"patch_size\": 0"),
                ("\"vocoder_rates\": [2, 3]", "\"vocoder_rates\": []"),
                ("\"num_kv_heads\": 2", "\"num_kv_heads\": 3"),
                ("\"rope_short_factor\": [1.0, 1.1, 1.2, 1.3]", "\"rope_short_factor\": [1.0]"),
            ] {
                let json = CaramelTiny.configurationJSON.replacing(old, with: new)
                #expect(json != CaramelTiny.configurationJSON)
                #expect(throws: SpeechSynthesisError.self) { try CaramelTiny.configuration(json) }
            }
        }
    }

    /// Tests of the model's structure with random weights, which compute on the GPU and download nothing.
    extension CaramelGPUTests {
        @Suite struct CaramelModelTests {
            struct Tensor: Decodable, Equatable {
                var dtype: String
                var shape: [Int]
            }

            /// The model asks for each tensor of `model.safetensors`, with its shape, and for no other.
            ///
            /// The reader of this test makes arrays that MLX never computes, so the test needs no memory for them.
            @Test func modelTakesEveryTensorOfTheWeightFile() throws {
                let files = try CaramelFixture.decode([String: [String: Tensor]].self, from: "weight-shapes.json")
                let expected = try #require(files["model"]).mapValues(\.shape)
                let configuration = try CaramelFixture.decode(CaramelConfiguration.self, from: "config.json")
                try configuration.validate()
                let weights = CaramelWeights(dtype: .bfloat16) { _, shape in MLXArray.zeros(shape, dtype: .bfloat16) }
                _ = try CaramelAcousticModel(configuration: configuration, weights: weights)
                #expect(weights.made.count == expected.count)
                #expect(Set(weights.made.keys) == Set(expected.keys))
                for (name, shape) in expected where weights.made[name] != shape {
                    Issue.record(
                        "\(name) has the shape \(shape) in the file; the model asks for \(weights.made[name] ?? [])."
                    )
                }
            }

            /// A reader of a file refuses a missing tensor, another shape, and a tensor that no part takes.
            @Test func readerRefusesAFileThatDoesNotFit() throws {
                let arrays = ["a": MLXArray.zeros([2, 3]), "b": MLXArray.zeros([4, 3]), "c": MLXArray.zeros([1])]
                var weights = CaramelWeights(arrays, dtype: .float32, file: "test.safetensors")
                #expect(throws: SpeechSynthesisError.self) { try weights.array("missing") }
                #expect(throws: SpeechSynthesisError.self) { try weights.array("a", shape: [3, 2]) }
                #expect(try weights.joined(["a", "b"], outputs: [2, 4], input: 3).shape == [6, 3])
                // The tensor "c" is not taken.
                #expect(throws: SpeechSynthesisError.self) { try weights.finish() }
                try weights.finish { $0 == "c" }

                weights = CaramelWeights(arrays, dtype: .float32, file: "test.safetensors")
                #expect(throws: SpeechSynthesisError.self) {
                    try weights.joined(["a", "b"], outputs: [2, 5], input: 3)
                }
            }

            /// The joined projection gives the outputs of the separate layers, one after the other.
            @Test func joinedProjectionEqualsItsParts() throws {
                let arrays = [
                    "q.weight": CaramelTiny.random("q", [6, 5]), "k.weight": CaramelTiny.random("k", [2, 5]),
                ]
                let weights = CaramelWeights(arrays, dtype: .float32, file: "test.safetensors")
                let joined = try CaramelLinear(weights, joining: ["q", "k"], input: 5, outputs: [6, 2])
                let x = CaramelTiny.random("x", [1, 3, 5], scale: 1)
                let parts = split(joined(x), indices: [6], axis: -1)
                #expect(CaramelTiny.difference(parts[0], matmul(x, arrays["q.weight"]!.T)) <= 1e-5)
                #expect(CaramelTiny.difference(parts[1], matmul(x, arrays["k.weight"]!.T)) <= 1e-5)
            }

            /// A step with a cache of fixed size gives the output of a causal pass over the whole sequence.
            ///
            /// The run of the model reads the voice and the text in one pass and then makes one position for each step.
            @Test(arguments: [true, false])
            func stepWithACacheEqualsAWholePass(rotates: Bool) throws {
                let configuration = try CaramelTiny.configuration()
                let backbone = configuration.backbone
                let stack = try CaramelTransformerStack(
                    CaramelTiny.weights(),
                    "stack",
                    hiddenSize: backbone.hiddenSize,
                    intermediateSize: backbone.intermediateSize,
                    layerCount: backbone.layerCount,
                    headCount: backbone.headCount,
                    keyValueHeadCount: backbone.keyValueHeadCount,
                    headSize: backbone.headSize,
                    epsilon: backbone.normEpsilon,
                    rotation: rotates
                        ? CaramelRotaryTable(backbone: backbone, headSize: backbone.headSize, length: 32) : nil
                )
                let (length, prefix, cacheLength) = (9, 4, 16)
                let x = CaramelTiny.random("input", [1, length, backbone.hiddenSize], scale: 1)
                let (whole, _) = stack(x, isCausal: true)

                let (head, caches) = stack(x[0..., ..<prefix], isCausal: true)
                #expect(CaramelTiny.difference(head, whole[0..., ..<prefix]) <= 1e-4)
                let padding: [IntOrPair] = [0, 0, [0, cacheLength - prefix], 0]
                var keys = caches.map { padded($0.keys, widths: padding) }
                var values = caches.map { padded($0.values, widths: padding) }
                for position in prefix ..< length {
                    let index = MLXArray(Int32(position))
                    let mask = which(
                        MLXArray.arange(cacheLength, dtype: .int32) .<= index,
                        MLXArray(Float(0)),
                        MLXArray(Float(-1e9))
                    ).reshaped([1, 1, 1, -1])
                    let output: MLXArray
                    (output, keys, values) = stack.step(
                        x[0..., position ..< position + 1],
                        keyCaches: keys,
                        valueCaches: values,
                        position: index,
                        mask: mask
                    )
                    let difference = CaramelTiny.difference(output, whole[0..., position ..< position + 1])
                    #expect(difference <= 1e-4, "Position \(position) differs by \(difference).")
                }
            }

            /// The vocoder gives the same samples for latent frames in pieces with a state and in one call.
            @Test func vocoderInPiecesEqualsOneCall() throws {
                let configuration = try CaramelTiny.configuration()
                let vocoder = try CaramelTiny.vocoder(configuration)
                #expect(vocoder.samplesPerFrame == 6)
                let latents = CaramelTiny.random("latents", [1, 11, configuration.featureSize], scale: 1)
                var none: CaramelVocoder.StreamState?
                let whole = vocoder.decode(latents, state: &none)
                #expect(whole.count == 11 * 6)
                let isFinite = whole.allSatisfy { $0.isFinite }
                let hasSound = whole.contains { $0 != 0 }
                #expect(isFinite && hasSound)

                var state: CaramelVocoder.StreamState? = CaramelVocoder.StreamState()
                var pieces: [Float] = []
                for range in [0 ..< 4, 4 ..< 5, 5 ..< 9, 9 ..< 11] {
                    pieces += vocoder.decode(latents[0..., range], state: &state)
                }
                #expect(pieces.count == whole.count)
                let worst = zip(pieces, whole).map { abs($0 - $1) }.max() ?? 0
                #expect(worst <= 1e-5, "The greatest difference is \(worst).")
            }

            /// A whole take is decoded in pieces of a number of frames, with a state of its own,
            /// and a failure after a piece stops the decoding.
            @Test func vocoderDecodesATakeInPiecesOfALimitedLength() throws {
                let configuration = try CaramelTiny.configuration()
                let vocoder = try CaramelTiny.vocoder(configuration)
                let latents = CaramelTiny.random("take", [1, 11, configuration.featureSize], scale: 1)
                var none: CaramelVocoder.StreamState?
                let whole = vocoder.decode(latents, state: &none)

                var pieces: [Int] = []
                let samples = vocoder.decode(latents, framesPerPiece: 4) { pieces.append($0) }
                // Eleven frames are pieces of four, four, and three frames.
                #expect(pieces == [4, 8, 11])
                #expect(samples.count == whole.count)
                let worst = zip(samples, whole).map { abs($0 - $1) }.max() ?? 0
                #expect(worst <= 1e-5, "The greatest difference is \(worst).")
                // A take that is no longer than one piece is one call, which gives the same samples again.
                #expect(
                    vocoder.decode(latents, framesPerPiece: 11) { _ in }
                        == vocoder.decode(latents, framesPerPiece: 64) { _ in }
                )

                struct Stop: Error {}
                var count = 0
                #expect(throws: Stop.self) {
                    _ = try vocoder.decode(latents, framesPerPiece: 4) { _ in
                        count += 1
                        throw Stop()
                    }
                }
                #expect(count == 1)
            }

            /// A vocoder file with a tensor of another form is refused.
            @Test func vocoderRefusesTensorsThatDoNotFit() throws {
                let configuration = try CaramelTiny.configuration()
                func make(_ change: (inout [String: MLXArray]) -> Void) throws -> CaramelVocoder {
                    var arrays = CaramelTiny.vocoderArrays(rates: [2, 3], featureSize: configuration.featureSize)
                    change(&arrays)
                    return try CaramelVocoder(
                        rates: [2, 3],
                        featureSize: configuration.featureSize,
                        weights: CaramelWeights(arrays, dtype: .float32, file: "test.safetensors")
                    )
                }
                _ = try make { _ in }
                #expect(throws: SpeechSynthesisError.self) { try make { $0["b1.up_b"] = nil } }
                #expect(throws: SpeechSynthesisError.self) { try make { $0["b1.up_w"] = MLXArray.zeros([2, 4, 4]) } }
                #expect(throws: SpeechSynthesisError.self) { try make { $0["other"] = MLXArray.zeros([1]) } }
            }

            /// A whole run of the small model: the compiled steps give the patches of the steps without compilation,
            /// the same seed gives the same patches, and the run ends at its limit or earlier.
            @CaramelDevice @Test func compiledRunEqualsARunWithoutCompilation() throws {
                func patches(compiles: Bool, seed: UInt64) throws -> [MLXArray] {
                    let runtime = try CaramelTiny.runtime(compiles: compiles)
                    let tokens = try runtime.tokens(for: "the cat sat on the mat", tone: "", readsPauseTags: false)
                    #expect(tokens.last == CaramelTokenizer.audioStart)
                    var generation = try runtime.makeGeneration(
                        tokens: tokens,
                        voice: "caramel-2-female",
                        seed: seed,
                        stepCount: 4
                    )
                    #expect(generation.prefixLength == 5 + tokens.count)
                    #expect(
                        generation.patchLimit == min(6 * (tokens.count - 1) + 10, 128 - generation.prefixLength - 1)
                    )
                    var patches: [MLXArray] = []
                    while let patch = runtime.nextPatch(of: &generation) {
                        #expect(patch.shape == [1, 4, 8])
                        patches.append(patch)
                    }
                    #expect(generation.isFinished)
                    #expect(patches.count == generation.patchCount)
                    #expect(patches.count > 3 && patches.count <= generation.patchLimit)
                    #expect(runtime.nextPatch(of: &generation) == nil)
                    return patches
                }
                let compiled = try patches(compiles: true, seed: 3)
                let plain = try patches(compiles: false, seed: 3)
                let again = try patches(compiles: true, seed: 3)
                let other = try patches(compiles: true, seed: 4)
                #expect(compiled.count == plain.count)
                #expect(compiled.count == again.count)
                for (index, patch) in compiled.enumerated() where index < plain.count && index < again.count {
                    let isFinite = patch.asArray(Float.self).allSatisfy { $0.isFinite }
                    #expect(isFinite)
                    #expect(CaramelTiny.difference(patch, again[index]) == 0)
                    // The first patches are equal to the rounding of float32. Later ones can move apart,
                    // because each patch is an input of the next.
                    if index < 2 { #expect(CaramelTiny.difference(patch, plain[index]) <= 1e-3) }
                }
                #expect(CaramelTiny.difference(compiled[0], other[0]) > 1e-3)
            }

            /// A text with more tokens than the model's positions is an error, on both sides of the limit.
            ///
            /// The small model has 128 positions and a voice of 5, so a run has at most 122 tokens.
            /// A combining mark is 2 tokens of the small tokenizer, and the splitter counts it as no character,
            /// so the plan of the request does not cut the text under the splitter's limit of 2,400 code units.
            @CaramelDevice @Test func runWithTooManyTokensIsRefused() throws {
                let runtime = try CaramelTiny.runtime()
                func tokens(marks: Int) throws -> [Int32] {
                    let text = "a" + String(repeating: "\u{0301}", count: marks)
                    #expect(CaramelPlan.segments(of: text, keepingPauseTags: true) == [text])
                    return try runtime.tokens(for: text, tone: "", readsPauseTags: true)
                }
                var fitting = try tokens(marks: 1)
                let perMark = try tokens(marks: 2).count - fitting.count
                #expect(perMark == 2)
                let most = (122 - fitting.count) / perMark + 1
                fitting = try tokens(marks: most)
                #expect(fitting.count == 121 || fitting.count == 122)
                var generation = try runtime.makeGeneration(
                    tokens: fitting,
                    voice: "caramel-2-female",
                    seed: 1,
                    stepCount: 2
                )
                #expect(runtime.nextPatch(of: &generation) != nil)

                for marks in [most + 1, 200, 2_000] {
                    let long = try tokens(marks: marks)
                    #expect(long.count > 122)
                    #expect {
                        _ = try runtime.makeGeneration(tokens: long, voice: "caramel-2-female", seed: 1, stepCount: 2)
                    } throws: { error in
                        (error as? SpeechSynthesisError)?.kind == .invalidText
                    }
                }
            }

            /// A voice that the file of the voices does not have is an error of the kind `voiceNotFound`.
            @CaramelDevice @Test func runWithAnUnknownVoiceIsRefused() throws {
                let runtime = try CaramelTiny.runtime()
                let tokens = try runtime.tokens(for: "the cat", tone: "", readsPauseTags: false)
                #expect {
                    _ = try runtime.makeGeneration(tokens: tokens, voice: "other", seed: 1, stepCount: 4)
                } throws: { error in
                    (error as? SpeechSynthesisError)?.kind == .voiceNotFound
                }
            }

            /// The model reads the tone in parentheses before the text, with the white space of the text collapsed.
            @CaramelDevice @Test func promptPutsTheToneInParentheses() {
                #expect(CaramelRuntime.prompt(for: "  Hello \n there. ", tone: "") == "Hello there.")
                #expect(
                    CaramelRuntime.prompt(for: "Hello.", tone: "warm, smiling, cheerful tone")
                        == "(warm, smiling, cheerful tone)Hello."
                )
            }
        }
    }
#endif
