// This file is adapted from Caramel-2 (https://huggingface.co/naklecha/caramel-2,
// revision c9d3330b16626cbbf49339387c67386326aed792),
// Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), licensed under the Apache License, Version 2.0.
// It ports `RotaryTable`, `Attention`, `SwiGLU`, `TransformerBlock`, and `TransformerStack` in `caramel.py`.
// This file was changed from the original:
// the code is rewritten in Swift for MLX Swift; the layers are values that take their tensors from a reader,
// in place of `mlx.nn` modules; and a step of the language models writes into a key and value cache of fixed size.
// See the NOTICE file.

#if MLX
    import Foundation
    import MLX

    /// A linear layer, with the arithmetic of `mlx.nn.Linear`.
    struct CaramelLinear {
        let weight: MLXArray
        let bias: MLXArray?

        init(_ weights: CaramelWeights, _ name: String, input: Int, output: Int, bias: Bool) throws {
            weight = try weights.array("\(name).weight", shape: [output, input])
            self.bias = bias ? try weights.array("\(name).bias", shape: [output]) : nil
        }

        /// A layer without a bias that gives the outputs of several layers of the file, one after the other.
        init(_ weights: CaramelWeights, joining names: [String], input: Int, outputs: [Int]) throws {
            weight = try weights.joined(names.map { "\($0).weight" }, outputs: outputs, input: input)
            bias = nil
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            if let bias {
                addMM(bias, x, weight.T)
            } else {
                matmul(x, weight.T)
            }
        }
    }

    /// Root mean square normalization with a learned scale, as `mlx.nn.RMSNorm`.
    struct CaramelNorm {
        let weight: MLXArray
        let epsilon: Float

        init(_ weights: CaramelWeights, _ name: String, size: Int, epsilon: Float) throws {
            weight = try weights.array("\(name).weight", shape: [size])
            self.epsilon = epsilon
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            MLXFast.rmsNorm(x, weight: weight, eps: epsilon)
        }
    }

    /// `x * sigmoid(x)`, as `mlx.nn.silu`.
    func caramelSiLU(_ x: MLXArray) -> MLXArray {
        x * sigmoid(x)
    }

    /// The cosines and sines that rotate queries and keys by their positions, with a scale for each frequency.
    ///
    /// The table is float32. The rotation is computed in float32 and its result converted back,
    /// as in the original, so that the port rounds at the same places.
    struct CaramelRotaryTable {
        /// The cosine of each angle, with the shape `[positions, headSize]`.
        let cos: MLXArray
        /// The sine of each angle, with the shape `[positions, headSize]`.
        let sin: MLXArray

        /// The values of the table for one position, in float32 arithmetic as NumPy computes them.
        static func row(
            position: Int,
            headSize: Int,
            base: Double,
            maximumPosition: Int,
            originalMaximumPosition: Int,
            shortFactors: [Double],
            longFactors: [Double]
        ) -> (cos: [Float], sin: [Float]) {
            let scale = Double(maximumPosition) / Double(originalMaximumPosition)
            let factor = Float((1.0 + log(scale) / log(Double(originalMaximumPosition))).squareRoot())
            let factors = maximumPosition > originalMaximumPosition ? longFactors : shortFactors
            var cosines = [Float](repeating: 0, count: headSize)
            var sines = [Float](repeating: 0, count: headSize)
            for index in 0 ..< headSize / 2 {
                let exponent = Float(2 * index) / Float(headSize)
                let inverseFrequency = 1 / powf(Float(base), exponent)
                let angle = Float(position) * (1 / Float(factors[index])) * inverseFrequency
                let (cosine, sine) = (cosf(angle) * factor, sinf(angle) * factor)
                (cosines[index], cosines[index + headSize / 2]) = (cosine, cosine)
                (sines[index], sines[index + headSize / 2]) = (sine, sine)
            }
            return (cosines, sines)
        }

        init(backbone: CaramelConfiguration.Backbone, headSize: Int, length: Int) {
            var cosines: [Float] = []
            var sines: [Float] = []
            cosines.reserveCapacity(length * headSize)
            sines.reserveCapacity(length * headSize)
            for position in 0 ..< length {
                let row = Self.row(
                    position: position,
                    headSize: headSize,
                    base: backbone.rotaryBase,
                    maximumPosition: backbone.maximumPosition,
                    originalMaximumPosition: backbone.originalMaximumPosition,
                    shortFactors: backbone.shortFactors,
                    longFactors: backbone.longFactors
                )
                cosines += row.cos
                sines += row.sin
            }
            cos = MLXArray(cosines, [length, headSize])
            sin = MLXArray(sines, [length, headSize])
        }

        /// The rows for a run of positions, which broadcast over `[batch, heads, length, headSize]`.
        func slice(length: Int, offset: Int) -> (cos: MLXArray, sin: MLXArray) {
            (cos[offset ..< offset + length], sin[offset ..< offset + length])
        }

        /// The row for one position that is an array, so that a compiled function can take the position as input.
        func at(_ position: MLXArray) -> (cos: MLXArray, sin: MLXArray) {
            (
                take(cos, position, axis: 0).reshaped([1, 1, 1, -1]),
                take(sin, position, axis: 0).reshaped([1, 1, 1, -1])
            )
        }

        /// Rotates queries and keys in float32, and returns them in their own data type.
        static func rotate(
            _ queries: MLXArray,
            _ keys: MLXArray,
            by table: (cos: MLXArray, sin: MLXArray)
        ) -> (MLXArray, MLXArray) {
            func rotated(_ x: MLXArray) -> MLXArray {
                let dtype = x.dtype
                let x = x.asType(.float32)
                let halves = split(x, parts: 2, axis: -1)
                let turned = concatenated([-halves[1], halves[0]], axis: -1)
                return ((x * table.cos) + (turned * table.sin)).asType(dtype)
            }
            return (rotated(queries), rotated(keys))
        }
    }

    /// Grouped-query attention: more query heads than key and value heads.
    ///
    /// The width of the attention is `headCount * headSize`, which the configuration states.
    /// It is not derived from the hidden size.
    struct CaramelAttention {
        let headCount: Int
        let keyValueHeadCount: Int
        let headSize: Int
        let scale: Float
        /// The query, key, and value projections of the weight file, as one layer.
        let projection: CaramelLinear
        let outputProjection: CaramelLinear

        init(
            _ weights: CaramelWeights,
            _ name: String,
            hiddenSize: Int,
            headCount: Int,
            keyValueHeadCount: Int,
            headSize: Int
        ) throws {
            self.headCount = headCount
            self.keyValueHeadCount = keyValueHeadCount
            self.headSize = headSize
            scale = 1 / Float(headSize).squareRoot()
            let queryWidth = headCount * headSize
            let keyValueWidth = keyValueHeadCount * headSize
            projection = try CaramelLinear(
                weights,
                joining: ["\(name).q_proj", "\(name).k_proj", "\(name).v_proj"],
                input: hiddenSize,
                outputs: [queryWidth, keyValueWidth, keyValueWidth]
            )
            outputProjection = try CaramelLinear(
                weights,
                "\(name).o_proj",
                input: queryWidth,
                output: hiddenSize,
                bias: false
            )
        }

        /// The queries, keys, and values of an input, each with the shape `[batch, heads, length, headSize]`.
        private func project(
            _ x: MLXArray,
            rotation: (cos: MLXArray, sin: MLXArray)?
        ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
            let (batch, length) = (x.dim(0), x.dim(1))
            let (queryWidth, keyValueWidth) = (headCount * headSize, keyValueHeadCount * headSize)
            let parts = split(projection(x), indices: [queryWidth, queryWidth + keyValueWidth], axis: -1)
            var queries = parts[0].reshaped([batch, length, headCount, headSize]).transposed(0, 2, 1, 3)
            var keys = parts[1].reshaped([batch, length, keyValueHeadCount, headSize])
                .transposed(0, 2, 1, 3)
            let values = parts[2].reshaped([batch, length, keyValueHeadCount, headSize])
                .transposed(0, 2, 1, 3)
            if let rotation {
                (queries, keys) = CaramelRotaryTable.rotate(queries, keys, by: rotation)
            }
            return (queries, keys, values)
        }

        private func output(_ attended: MLXArray, batch: Int, length: Int) -> MLXArray {
            outputProjection(attended.transposed(0, 2, 1, 3).reshaped([batch, length, headCount * headSize]))
        }

        /// Attends over a whole sequence, after the keys and values of an earlier one if there is one.
        ///
        /// - Returns: The output, and the keys and values of the earlier sequence and this one.
        func callAsFunction(
            _ x: MLXArray,
            rotation: (cos: MLXArray, sin: MLXArray)?,
            isCausal: Bool,
            past: (keys: MLXArray, values: MLXArray)?
        ) -> (MLXArray, (keys: MLXArray, values: MLXArray)) {
            let (batch, length) = (x.dim(0), x.dim(1))
            var (queries, keys, values) = project(x, rotation: rotation)
            if let past {
                keys = concatenated([past.keys, keys], axis: 2)
                values = concatenated([past.values, values], axis: 2)
            }
            let mask: MLXFast.ScaledDotProductAttentionMaskMode =
                isCausal && (length > 1 || past != nil) ? .causal : .none
            let attended = MLXFast.scaledDotProductAttention(
                queries: queries,
                keys: keys,
                values: values,
                scale: scale,
                mask: mask
            )
            return (output(attended, batch: batch, length: length), (keys, values))
        }

        /// Attends from one new position over a cache of fixed size, and writes the position into the cache.
        ///
        /// The cache keeps its shape, so that MLX traces a compiled step once for each cache size.
        ///
        /// - Parameters:
        ///   - x: The input of the new position, with the shape `[batch, 1, hiddenSize]`.
        ///   - keyCache: The keys of every position, with the shape `[batch, heads, positions, headSize]`.
        ///   - valueCache: The values of every position.
        ///   - position: The new position, as an array with one integer.
        ///   - mask: Zero for the positions up to the new one, and a large negative number for the others.
        func step(
            _ x: MLXArray,
            rotation: (cos: MLXArray, sin: MLXArray)?,
            keyCache: MLXArray,
            valueCache: MLXArray,
            position: MLXArray,
            mask: MLXArray
        ) -> (MLXArray, keyCache: MLXArray, valueCache: MLXArray) {
            let batch = x.dim(0)
            let (queries, keys, values) = project(x, rotation: rotation)
            let isNew = MLXArray.arange(keyCache.dim(2), dtype: .int32).reshaped([1, 1, -1, 1]) .== position
            let keyCache = which(isNew, keys, keyCache)
            let valueCache = which(isNew, values, valueCache)
            let attended = MLXFast.scaledDotProductAttention(
                queries: queries,
                keys: keyCache,
                values: valueCache,
                scale: scale,
                mask: .array(mask)
            )
            return (output(attended, batch: batch, length: 1), keyCache, valueCache)
        }
    }

    /// The feed-forward layer: a gate with SiLU, times a second projection.
    struct CaramelFeedForward {
        /// The gate and up projections of the weight file, as one layer.
        let projection: CaramelLinear
        let downProjection: CaramelLinear

        init(_ weights: CaramelWeights, _ name: String, hiddenSize: Int, intermediateSize: Int) throws {
            projection = try CaramelLinear(
                weights,
                joining: ["\(name).gate_proj", "\(name).up_proj"],
                input: hiddenSize,
                outputs: [intermediateSize, intermediateSize]
            )
            downProjection = try CaramelLinear(
                weights,
                "\(name).down_proj",
                input: intermediateSize,
                output: hiddenSize,
                bias: false
            )
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let parts = split(projection(x), parts: 2, axis: -1)
            return downProjection(caramelSiLU(parts[0]) * parts[1])
        }
    }

    /// One layer: attention and a feed-forward layer, each after a normalization and with a residual connection.
    struct CaramelTransformerBlock {
        let attention: CaramelAttention
        let feedForward: CaramelFeedForward
        let inputNorm: CaramelNorm
        let postAttentionNorm: CaramelNorm

        init(
            _ weights: CaramelWeights,
            _ name: String,
            hiddenSize: Int,
            intermediateSize: Int,
            headCount: Int,
            keyValueHeadCount: Int,
            headSize: Int,
            epsilon: Float
        ) throws {
            attention = try CaramelAttention(
                weights,
                "\(name).self_attn",
                hiddenSize: hiddenSize,
                headCount: headCount,
                keyValueHeadCount: keyValueHeadCount,
                headSize: headSize
            )
            feedForward = try CaramelFeedForward(
                weights,
                "\(name).mlp",
                hiddenSize: hiddenSize,
                intermediateSize: intermediateSize
            )
            inputNorm = try CaramelNorm(weights, "\(name).input_layernorm", size: hiddenSize, epsilon: epsilon)
            postAttentionNorm = try CaramelNorm(
                weights,
                "\(name).post_attention_layernorm",
                size: hiddenSize,
                epsilon: epsilon
            )
        }

        func callAsFunction(
            _ x: MLXArray,
            rotation: (cos: MLXArray, sin: MLXArray)?,
            isCausal: Bool,
            past: (keys: MLXArray, values: MLXArray)?
        ) -> (MLXArray, (keys: MLXArray, values: MLXArray)) {
            let (attended, cache) = attention(inputNorm(x), rotation: rotation, isCausal: isCausal, past: past)
            let x = x + attended
            return (x + feedForward(postAttentionNorm(x)), cache)
        }

        func step(
            _ x: MLXArray,
            rotation: (cos: MLXArray, sin: MLXArray)?,
            keyCache: MLXArray,
            valueCache: MLXArray,
            position: MLXArray,
            mask: MLXArray
        ) -> (MLXArray, keyCache: MLXArray, valueCache: MLXArray) {
            let (attended, keyCache, valueCache) = attention.step(
                inputNorm(x),
                rotation: rotation,
                keyCache: keyCache,
                valueCache: valueCache,
                position: position,
                mask: mask
            )
            let x = x + attended
            return (x + feedForward(postAttentionNorm(x)), keyCache, valueCache)
        }
    }

    /// A stack of layers with a last normalization, and a token embedding when it reads tokens.
    struct CaramelTransformerStack {
        /// The embedding of each token, with the shape `[vocabulary, hiddenSize]`, or `nil` for a stack without tokens.
        let embedding: MLXArray?
        let layers: [CaramelTransformerBlock]
        let norm: CaramelNorm
        let rotation: CaramelRotaryTable?

        init(
            _ weights: CaramelWeights,
            _ name: String,
            hiddenSize: Int,
            intermediateSize: Int,
            layerCount: Int,
            headCount: Int,
            keyValueHeadCount: Int,
            headSize: Int,
            epsilon: Float,
            vocabularySize: Int = 0,
            rotation: CaramelRotaryTable?
        ) throws {
            embedding =
                vocabularySize > 0
                ? try weights.array("\(name).embed_tokens.weight", shape: [vocabularySize, hiddenSize]) : nil
            layers = try (0 ..< layerCount).map { index in
                try CaramelTransformerBlock(
                    weights,
                    "\(name).layers.\(index)",
                    hiddenSize: hiddenSize,
                    intermediateSize: intermediateSize,
                    headCount: headCount,
                    keyValueHeadCount: keyValueHeadCount,
                    headSize: headSize,
                    epsilon: epsilon
                )
            }
            norm = try CaramelNorm(weights, "\(name).norm", size: hiddenSize, epsilon: epsilon)
            self.rotation = rotation
        }

        /// Runs a whole sequence through the layers.
        ///
        /// - Parameters:
        ///   - x: The input, with the shape `[batch, length, hiddenSize]`.
        ///   - isCausal: Whether a position attends only to itself and the positions before it.
        ///   - past: The keys and the values of an earlier sequence, each with a first axis of layers.
        ///   - offset: The position of the first element of `x`.
        /// - Returns: The output, and the keys and values of each layer.
        func callAsFunction(
            _ x: MLXArray,
            isCausal: Bool,
            past: (keys: MLXArray, values: MLXArray)? = nil,
            offset: Int = 0
        ) -> (MLXArray, [(keys: MLXArray, values: MLXArray)]) {
            let rotation = rotation?.slice(length: x.dim(1), offset: offset)
            var x = x
            var caches: [(keys: MLXArray, values: MLXArray)] = []
            for (index, layer) in layers.enumerated() {
                let cache: (keys: MLXArray, values: MLXArray)
                (x, cache) = layer(
                    x,
                    rotation: rotation,
                    isCausal: isCausal,
                    past: past.map { ($0.keys[index], $0.values[index]) }
                )
                caches.append(cache)
            }
            return (norm(x), caches)
        }

        /// Runs one new position through the layers, with a cache of fixed size for each layer.
        func step(
            _ x: MLXArray,
            keyCaches: [MLXArray],
            valueCaches: [MLXArray],
            position: MLXArray,
            mask: MLXArray
        ) -> (MLXArray, keyCaches: [MLXArray], valueCaches: [MLXArray]) {
            let rotation = rotation?.at(position)
            var x = x
            var keys: [MLXArray] = []
            var values: [MLXArray] = []
            for (index, layer) in layers.enumerated() {
                let (keyCache, valueCache): (MLXArray, MLXArray)
                (x, keyCache, valueCache) = layer.step(
                    x,
                    rotation: rotation,
                    keyCache: keyCaches[index],
                    valueCache: valueCaches[index],
                    position: position,
                    mask: mask
                )
                keys.append(keyCache)
                values.append(valueCache)
            }
            return (norm(x), keys, values)
        }
    }
#endif
