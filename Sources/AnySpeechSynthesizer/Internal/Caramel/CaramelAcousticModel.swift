// This file is adapted from Caramel-2 (https://huggingface.co/naklecha/caramel-2,
// revision c9d3330b16626cbbf49339387c67386326aed792),
// Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), licensed under the Apache License, Version 2.0.
// It ports `BottleneckQuantizer`, `PatchEncoder`, `TimeMLP`, `FlowEstimator`, and `CaramelAcousticModel`
// in `caramel.py`, and the functions that `CaramelEngine._get_flow_step`, `_get_ar_step`, and
// `_prepare_prefix` build from them.
// This file was changed from the original:
// the code is rewritten in Swift for MLX Swift; the parts take their tensors from a reader by the names
// of the weight file; the size of a cache comes from the cache's shape;
// and the steps take and return arrays of tensors, for MLX Swift's `compile`.
// See the NOTICE file.

#if MLX
    import Foundation
    import MLX

    /// The bottleneck between the two language models: a projection, `tanh`, and rounding to a few steps.
    struct CaramelBottleneck {
        let scale: Float
        let inputProjection: CaramelLinear
        let outputProjection: CaramelLinear

        init(_ weights: CaramelWeights, _ name: String, size: Int, latentSize: Int, scale: Int) throws {
            self.scale = Float(scale)
            inputProjection = try CaramelLinear(weights, "\(name).in_proj", input: size, output: latentSize, bias: true)
            outputProjection = try CaramelLinear(
                weights,
                "\(name).out_proj",
                input: latentSize,
                output: size,
                bias: true
            )
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let hidden = tanh(inputProjection(x))
            return outputProjection(round(hidden * scale) / scale)
        }
    }

    /// Turns the frames of one patch into one vector for the language model.
    struct CaramelPatchEncoder {
        /// A learned token before the frames, whose output is the patch's vector.
        let specialToken: MLXArray
        let inputProjection: CaramelLinear
        let encoder: CaramelTransformerStack

        init(
            _ weights: CaramelWeights,
            _ name: String,
            configuration: CaramelConfiguration,
            rotation: CaramelRotaryTable
        ) throws {
            let stack = configuration.encoder
            specialToken = try weights.array("\(name).special_token", shape: [1, 1, 1, stack.hiddenSize])
            inputProjection = try CaramelLinear(
                weights,
                "\(name).in_proj",
                input: configuration.featureSize,
                output: stack.hiddenSize,
                bias: true
            )
            encoder = try CaramelTransformerStack(
                weights,
                "\(name).encoder",
                hiddenSize: stack.hiddenSize,
                intermediateSize: stack.intermediateSize,
                layerCount: stack.layerCount,
                headCount: stack.headCount,
                keyValueHeadCount: configuration.backbone.keyValueHeadCount,
                headSize: stack.headSize,
                epsilon: configuration.backbone.normEpsilon,
                rotation: rotation
            )
        }

        /// - Parameter x: Patches, with the shape `[batch, patches, patchSize, featureSize]`.
        /// - Returns: One vector for each patch, with the shape `[batch, patches, hiddenSize]`.
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let (batch, patches, frames) = (x.dim(0), x.dim(1), x.dim(2))
            let hidden = inputProjection(x)
            let size = hidden.dim(-1)
            let token = broadcast(specialToken.asType(hidden.dtype), to: [batch, patches, 1, size])
            let sequence = concatenated([token, hidden], axis: 2).reshaped([batch * patches, frames + 1, size])
            let (output, _) = encoder(sequence, isCausal: false)
            return output[0..., 0, 0...].reshaped([batch, patches, -1])
        }
    }

    /// Two linear layers with SiLU between them, for the embedding of a time.
    struct CaramelTimeLayers {
        let first: CaramelLinear
        let second: CaramelLinear

        init(_ weights: CaramelWeights, _ name: String, size: Int) throws {
            first = try CaramelLinear(weights, "\(name).linear_1", input: size, output: size, bias: true)
            second = try CaramelLinear(weights, "\(name).linear_2", input: size, output: size, bias: true)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            second(caramelSiLU(first(x)))
        }
    }

    /// The transformer that estimates the velocity of the flow from noise to a patch.
    struct CaramelFlowEstimator {
        let hiddenSize: Int
        let inputProjection: CaramelLinear
        let conditionProjection: CaramelLinear
        let outputProjection: CaramelLinear
        let timeLayers: CaramelTimeLayers
        let deltaTimeLayers: CaramelTimeLayers
        let decoder: CaramelTransformerStack

        init(
            _ weights: CaramelWeights,
            _ name: String,
            configuration: CaramelConfiguration,
            rotation: CaramelRotaryTable
        ) throws {
            let stack = configuration.flow
            hiddenSize = stack.hiddenSize
            inputProjection = try CaramelLinear(
                weights,
                "\(name).in_proj",
                input: configuration.featureSize,
                output: stack.hiddenSize,
                bias: true
            )
            conditionProjection = try CaramelLinear(
                weights,
                "\(name).cond_proj",
                input: configuration.featureSize,
                output: stack.hiddenSize,
                bias: true
            )
            outputProjection = try CaramelLinear(
                weights,
                "\(name).out_proj",
                input: stack.hiddenSize,
                output: configuration.featureSize,
                bias: true
            )
            timeLayers = try CaramelTimeLayers(weights, "\(name).time_mlp", size: stack.hiddenSize)
            deltaTimeLayers = try CaramelTimeLayers(weights, "\(name).delta_time_mlp", size: stack.hiddenSize)
            decoder = try CaramelTransformerStack(
                weights,
                "\(name).decoder",
                hiddenSize: stack.hiddenSize,
                intermediateSize: stack.intermediateSize,
                layerCount: stack.layerCount,
                headCount: stack.headCount,
                keyValueHeadCount: configuration.backbone.keyValueHeadCount,
                headSize: stack.headSize,
                epsilon: configuration.backbone.normEpsilon,
                rotation: rotation
            )
        }

        /// The sines and cosines of a time at a range of frequencies, in float32 arithmetic as NumPy computes them.
        static func sinusoidalEmbedding(of time: Float, size: Int) -> [Float] {
            let half = size / 2
            let step = Float(-(log(10000.0) / Double(half - 1)))
            let scaled = Float(1000.0 * Double(time))
            var sines = [Float](repeating: 0, count: half)
            var cosines = [Float](repeating: 0, count: half)
            for index in 0 ..< half {
                let angle = scaled * expf(Float(index) * step)
                sines[index] = sinf(angle)
                cosines[index] = cosf(angle)
            }
            return sines + cosines
        }

        private func embedding(of time: Float, dtype: DType) -> MLXArray {
            MLXArray(Self.sinusoidalEmbedding(of: time, size: hiddenSize), [1, hiddenSize]).asType(dtype)
        }

        /// The embedding of each time of a schedule except the last, with the shape `[steps, 1, 1, hiddenSize]`.
        func timeTable(_ times: [Float]) -> MLXArray {
            let dtype = inputProjection.weight.dtype
            let delta = deltaTimeLayers(embedding(of: 0, dtype: dtype))
            let rows = times.dropLast().map { timeLayers(embedding(of: $0, dtype: dtype)) + delta }
            return stacked(rows, axis: 0).expandedDimensions(axis: 2)
        }

        /// Estimates the velocity with and without the condition, in one batch.
        ///
        /// - Parameters:
        ///   - x: The noisy patch, with the shape `[batch, patchSize, featureSize]`.
        ///   - conditions: The two condition tokens, and zeros in their place for the second half of the batch,
        ///     with the shape `[2 * batch, 2, hiddenSize]`.
        ///   - timeEmbedding: One row of ``timeTable(_:)``.
        ///   - previous: The projection of the patch before this one, twice, with the shape
        ///     `[2 * batch, patchSize, hiddenSize]`.
        /// - Returns: The velocities, with the shape `[2 * batch, patchSize, featureSize]`.
        func velocity(
            _ x: MLXArray,
            conditions: MLXArray,
            timeEmbedding: MLXArray,
            previous: MLXArray
        ) -> MLXArray {
            let projected = inputProjection(x)
            let sequence = concatenated(
                [
                    conditions,
                    broadcast(timeEmbedding, to: [conditions.dim(0), 1, hiddenSize]),
                    previous,
                    concatenated([projected, projected], axis: 0),
                ],
                axis: 1
            )
            let (hidden, _) = decoder(sequence, isCausal: false)
            return outputProjection(hidden[0..., (previous.dim(1) + conditions.dim(1) + 1)..., 0...])
        }
    }

    /// Caramel-2's acoustic model: two language models over patches of audio latents,
    /// a patch encoder, and a flow estimator that draws each patch.
    struct CaramelAcousticModel {
        let configuration: CaramelConfiguration
        let baseModel: CaramelTransformerStack
        let residualModel: CaramelTransformerStack
        let patchEncoder: CaramelPatchEncoder
        let estimator: CaramelFlowEstimator
        let bottleneck: CaramelBottleneck
        let encoderToModel: CaramelLinear
        let modelToFlow: CaramelLinear
        let residualToFlow: CaramelLinear
        let fusion: CaramelLinear
        let stopProjection: CaramelLinear
        let stopHead: CaramelLinear

        /// The data type of the model's arithmetic, which is that of its weights.
        var dtype: DType { stopHead.weight.dtype }

        /// Builds the model from the tensors of `model.safetensors`.
        ///
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/unsupportedConfiguration``
        ///   when a tensor is missing or has another shape, or when the file has a tensor that the model does not use.
        init(configuration: CaramelConfiguration, weights: CaramelWeights) throws {
            self.configuration = configuration
            let backbone = configuration.backbone
            let modelRotation = CaramelRotaryTable(
                backbone: backbone,
                headSize: backbone.headSize,
                length: configuration.maximumLength
            )
            let localRotation = CaramelRotaryTable(
                backbone: backbone,
                headSize: configuration.flow.headSize,
                length: 64
            )
            baseModel = try CaramelTransformerStack(
                weights,
                "base_lm",
                hiddenSize: backbone.hiddenSize,
                intermediateSize: backbone.intermediateSize,
                layerCount: backbone.layerCount,
                headCount: backbone.headCount,
                keyValueHeadCount: backbone.keyValueHeadCount,
                headSize: backbone.headSize,
                epsilon: backbone.normEpsilon,
                vocabularySize: backbone.vocabularySize,
                rotation: modelRotation
            )
            residualModel = try CaramelTransformerStack(
                weights,
                "residual_lm",
                hiddenSize: backbone.hiddenSize,
                intermediateSize: backbone.intermediateSize,
                layerCount: backbone.residualLayerCount,
                headCount: backbone.headCount,
                keyValueHeadCount: backbone.keyValueHeadCount,
                headSize: backbone.headSize,
                epsilon: backbone.normEpsilon,
                rotation: backbone.residualHasNoRotation ? nil : modelRotation
            )
            patchEncoder = try CaramelPatchEncoder(
                weights,
                "feat_encoder",
                configuration: configuration,
                rotation: localRotation
            )
            // The file names the estimator below `feat_decoder`.
            estimator = try CaramelFlowEstimator(
                weights,
                "feat_decoder.estimator",
                configuration: configuration,
                rotation: localRotation
            )
            bottleneck = try CaramelBottleneck(
                weights,
                "fsq_layer",
                size: backbone.hiddenSize,
                latentSize: configuration.quantizerSize,
                scale: configuration.quantizerScale
            )
            let (hidden, flow) = (backbone.hiddenSize, configuration.flow.hiddenSize)
            encoderToModel = try CaramelLinear(
                weights,
                "enc_to_lm_proj",
                input: configuration.encoder.hiddenSize,
                output: hidden,
                bias: true
            )
            modelToFlow = try CaramelLinear(weights, "lm_to_dit_proj", input: hidden, output: flow, bias: true)
            residualToFlow = try CaramelLinear(weights, "res_to_dit_proj", input: hidden, output: flow, bias: true)
            fusion = try CaramelLinear(weights, "fusion_concat_proj", input: 2 * hidden, output: hidden, bias: true)
            stopProjection = try CaramelLinear(weights, "stop_proj", input: hidden, output: hidden, bias: true)
            stopHead = try CaramelLinear(weights, "stop_head", input: hidden, output: 2, bias: false)
            try weights.finish()
        }

        /// The state of the two language models after they have read the voice and the text.
        struct Prefill {
            /// The last hidden state of the base model, with the shape `[1, hiddenSize]`.
            var hidden: MLXArray
            /// The last hidden state of the residual model, with the shape `[1, hiddenSize]`.
            var residual: MLXArray
            /// The key caches of the base model's layers, the value caches of those layers,
            /// and then the same for the residual model. Each has ``cacheLength`` positions.
            var caches: [MLXArray]
            /// The number of positions that the voice and the text fill.
            var prefixLength: Int
            /// The most patches of the run.
            var patchLimit: Int
            var cacheLength: Int
        }

        /// The sizes of a run with a number of text tokens after a voice prefix, as in `_prepare_prefix`.
        ///
        /// The original does not check that the text fits the model. A longer text would index past the
        /// rotation table, so this function refuses it.
        ///
        /// - Returns: The positions that the prefix fills, the most patches, and the size of each cache.
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/invalidText``
        ///   when the voice, the tokens, and one patch do not fit the model's positions.
        static func plan(
            tokenCount: Int,
            voiceLength: Int,
            maximumLength: Int
        ) throws -> (prefixLength: Int, patchLimit: Int, cacheLength: Int) {
            let prefixLength = voiceLength + tokenCount
            guard prefixLength + 1 <= maximumLength else {
                throw SpeechSynthesisError.invalidText(
                    "A run of the text has \(tokenCount) tokens. With the voice, the model reads at most "
                        + "\(maximumLength - voiceLength - 1) tokens in one run."
                )
            }
            var patchLimit = min(4096, 6 * (tokenCount - 1) + 10)
            var cacheLength = 512
            while cacheLength < prefixLength + patchLimit + 4 { cacheLength *= 2 }
            cacheLength = min(cacheLength, maximumLength)
            patchLimit = min(patchLimit, max(1, cacheLength - prefixLength - 1))
            return (prefixLength, patchLimit, cacheLength)
        }

        /// Runs the text tokens through both language models, after the stored caches of a voice.
        ///
        /// - Parameters:
        ///   - tokens: The tokens of the text, with the token that starts the audio at the end.
        ///   - voice: The caches of the voice's prefix.
        func prefill(tokens: [Int32], voice: CaramelVoice) throws -> Prefill {
            let (prefixLength, patchLimit, cacheLength) = try Self.plan(
                tokenCount: tokens.count,
                voiceLength: voice.length,
                maximumLength: configuration.maximumLength
            )
            let embedded = take(baseModel.embedding!, MLXArray(tokens, [1, tokens.count]), axis: 0)
            let (encoded, baseCaches) = baseModel(
                embedded,
                isCausal: true,
                past: (voice.baseKeys, voice.baseValues),
                offset: voice.length
            )
            let residualInput = fusion(concatenated([encoded, MLXArray.zeros(like: encoded)], axis: -1))
            let (residual, residualCaches) = residualModel(
                residualInput,
                isCausal: true,
                past: (voice.residualKeys, voice.residualValues),
                offset: voice.length
            )
            let padding: [IntOrPair] = [0, 0, [0, max(0, cacheLength - prefixLength)], 0]
            func fill(_ array: MLXArray) -> MLXArray { padded(array, widths: padding) }
            let caches =
                baseCaches.map { fill($0.keys) } + baseCaches.map { fill($0.values) }
                + residualCaches.map { fill($0.keys) } + residualCaches.map { fill($0.values) }
            return Prefill(
                hidden: encoded[0..., -1, 0...],
                residual: residual[0..., -1, 0...],
                caches: caches,
                prefixLength: prefixLength,
                patchLimit: patchLimit,
                cacheLength: cacheLength
            )
        }

        /// The condition tokens of the flow for one patch: the two hidden states, and zeros for the unconditional half.
        func flowConditions(hidden: MLXArray, residual: MLXArray) -> MLXArray {
            let batch = hidden.dim(0)
            let conditions = concatenated([modelToFlow(hidden), residualToFlow(residual)], axis: -1)
                .reshaped([batch, 2, -1])
            return concatenated([conditions, MLXArray.zeros(like: conditions)], axis: 0)
        }

        /// The projection of the patch before the current one, for both halves of the flow's batch.
        func flowPrevious(_ patch: MLXArray) -> MLXArray {
            let projected = estimator.conditionProjection(patch)
            return concatenated([projected, projected], axis: 0)
        }

        /// One Euler step of the flow, with guidance.
        ///
        /// The guidance projects the conditional velocity onto the unconditional one in float32,
        /// as the original does.
        ///
        /// - Parameter inputs: The noisy patch, the conditions, a row of the time table, the previous patch's
        ///   projection, the guidance weight, and the step of time. The last two are float32 scalars.
        /// - Returns: The patch after the step, in an array of one element.
        func flowStep(_ inputs: [MLXArray]) -> [MLXArray] {
            let (x, conditions, timeEmbedding, previous) = (inputs[0], inputs[1], inputs[2], inputs[3])
            let (weight, timeStep) = (inputs[4], inputs[5])
            let batch = x.dim(0)
            let velocity = estimator.velocity(
                x,
                conditions: conditions,
                timeEmbedding: timeEmbedding,
                previous: previous
            )
            let conditional = velocity[..<batch]
            let unconditional = velocity[batch...]
            let flatConditional = conditional.asType(.float32).reshaped([batch, -1])
            let flatUnconditional = unconditional.asType(.float32).reshaped([batch, -1])
            let ratio =
                sum(flatConditional * flatUnconditional, axis: 1, keepDims: true)
                / (sum(flatUnconditional * flatUnconditional, axis: 1, keepDims: true) + Float(1e-8))
            let base = unconditional * ratio.reshaped([batch, 1, 1]).asType(conditional.dtype)
            let guided = base + (weight * (conditional - base).asType(.float32)).asType(conditional.dtype)
            return [x - timeStep.asType(x.dtype) * guided]
        }

        /// One step of the language models: the stop decision for the patch, and the states after it.
        ///
        /// - Parameter inputs: The base model's hidden state, the new patch, the position as an integer array,
        ///   and the caches in the order of ``Prefill/caches``.
        /// - Returns: The stop decision, the two new hidden states, and the caches.
        func autoregressiveStep(_ inputs: [MLXArray]) -> [MLXArray] {
            let (hidden, patch, position) = (inputs[0], inputs[1], inputs[2])
            let caches = Array(inputs[3...])
            let (baseCount, residualCount) = (baseModel.layers.count, residualModel.layers.count)
            let baseKeys = Array(caches[..<baseCount])
            let baseValues = Array(caches[baseCount ..< 2 * baseCount])
            let residualKeys = Array(caches[2 * baseCount ..< 2 * baseCount + residualCount])
            let residualValues = Array(caches[(2 * baseCount + residualCount)...])

            let stop = argMax(stopHead(caramelSiLU(stopProjection(hidden))), axis: -1)
            let embedded = encoderToModel(patchEncoder(patch.expandedDimensions(axis: 1)))
            let cacheLength = baseKeys[0].dim(2)
            let dtype = hidden.dtype
            let mask = which(
                MLXArray.arange(cacheLength, dtype: .int32) .<= position,
                MLXArray(Float(0)).asType(dtype),
                MLXArray(Float(-1e9)).asType(dtype)
            ).reshaped([1, 1, 1, -1])
            let (next, newBaseKeys, newBaseValues) = baseModel.step(
                embedded,
                keyCaches: baseKeys,
                valueCaches: baseValues,
                position: position,
                mask: mask
            )
            let quantized = bottleneck(next)
            let residualInput = fusion(concatenated([quantized, embedded], axis: -1))
            let (residual, newResidualKeys, newResidualValues) = residualModel.step(
                residualInput,
                keyCaches: residualKeys,
                valueCaches: residualValues,
                position: position,
                mask: mask
            )
            return [stop, quantized[0..., 0, 0...], residual[0..., 0, 0...]]
                + newBaseKeys + newBaseValues + newResidualKeys + newResidualValues
        }
    }

    /// A voice of Caramel-2: the keys and values that both language models computed for the voice's prefix.
    struct CaramelVoice {
        /// The keys of the base model, with the shape `[layers, 1, heads, length, headSize]`.
        let baseKeys: MLXArray
        let baseValues: MLXArray
        let residualKeys: MLXArray
        let residualValues: MLXArray
        /// A mean latent frame of the voice, which scores the takes of a run.
        let vector: [Float]

        /// The number of positions of the prefix.
        var length: Int { baseKeys.dim(3) }

        /// Takes a voice's tensors from `voices.safetensors`.
        ///
        /// The file also has a vector for each voice, `vec`, which scores takes.
        init(_ weights: CaramelWeights, identifier: String, configuration: CaramelConfiguration) throws {
            let backbone = configuration.backbone
            func cache(_ name: String, layers: Int) throws -> MLXArray {
                let array = try weights.array("\(identifier).\(name)")
                let shape = array.shape
                guard shape.count == 5, shape[0] == layers, shape[1] == 1, shape[2] == backbone.keyValueHeadCount,
                    shape[3] > 0, shape[4] == backbone.headSize
                else {
                    throw SpeechSynthesisError.unsupportedConfiguration(
                        "The tensor \(identifier).\(name) of the voices has the shape \(shape), "
                            + "which does not fit the model."
                    )
                }
                return array
            }
            baseKeys = try cache("bk", layers: backbone.layerCount)
            baseValues = try cache("bv", layers: backbone.layerCount)
            residualKeys = try cache("rk", layers: backbone.residualLayerCount)
            residualValues = try cache("rv", layers: backbone.residualLayerCount)
            vector = try weights.values("\(identifier).vec", shape: [configuration.featureSize])
            let length = baseKeys.dim(3)
            guard baseValues.dim(3) == length, residualKeys.dim(3) == length, residualValues.dim(3) == length else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The tensors of the voice \(identifier) have different lengths."
                )
            }
        }
    }
#endif
