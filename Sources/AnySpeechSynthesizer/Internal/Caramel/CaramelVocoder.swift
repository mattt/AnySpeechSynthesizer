// This file is adapted from Caramel-2 (https://huggingface.co/naklecha/caramel-2,
// revision c9d3330b16626cbbf49339387c67386326aed792),
// Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), licensed under the Apache License, Version 2.0.
// It ports `_snake`, `_cconv`, and `CaramelVocoder` in `caramel.py`.
// This file was changed from the original:
// the code is rewritten in Swift for MLX Swift; the tensors are taken from a reader that checks their shapes;
// and the state of a stream is a type with named parts, where the original has a dictionary.
// See the NOTICE file.

#if MLX
    import Foundation
    import MLX

    /// Caramel-2's vocoder: a causal convolutional decoder from latent frames to audio samples.
    ///
    /// Every convolution pads on the left only, so the decoder can work on a stream:
    /// a state keeps what each layer needs from the frames before a piece,
    /// and the pieces join into the samples that one call gives for all the frames.
    struct CaramelVocoder {
        /// A residual unit: a depthwise convolution with a dilation, and a pointwise convolution.
        private struct ResidualUnit {
            let firstAlpha: MLXArray
            let depthwiseWeight: MLXArray
            let depthwiseBias: MLXArray
            let groups: Int
            let dilation: Int
            let padding: Int
            let secondAlpha: MLXArray
            let pointwiseWeight: MLXArray
            let pointwiseBias: MLXArray
        }

        /// A block that raises the sample rate by its stride.
        private struct Block {
            let scale: MLXArray
            let bias: MLXArray
            let alpha: MLXArray
            let upsampleWeight: MLXArray
            let upsampleBias: MLXArray
            let stride: Int
            /// The number of samples at the end of the transposed convolution's output that overlap the next piece.
            let trim: Int
            let units: [ResidualUnit]
        }

        /// What the decoder keeps between two pieces of a stream.
        struct StreamState {
            /// The last inputs of each causal convolution, which the next piece puts before its own.
            fileprivate var history: [String: MLXArray] = [:]
            /// The end of each block's transposed convolution, which overlaps the start of the next piece.
            fileprivate var tails: [Int: MLXArray] = [:]

            init() {}

            fileprivate var arrays: [MLXArray] { Array(history.values) + Array(tails.values) }
        }

        private let inputDepthwiseWeight: MLXArray
        private let inputDepthwiseBias: MLXArray
        private let inputGroups: Int
        private let inputPointwiseWeight: MLXArray
        private let inputPointwiseBias: MLXArray
        private let blocks: [Block]
        private let outputAlpha: MLXArray
        private let outputWeight: MLXArray
        private let outputBias: MLXArray

        /// The number of values in a latent frame.
        let featureSize: Int
        /// The number of samples that the decoder makes for one latent frame.
        let samplesPerFrame: Int

        /// Builds the vocoder from the tensors of `vocoder.safetensors`.
        ///
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/unsupportedConfiguration``
        ///   when a tensor is missing or does not fit, or when the file has a tensor that the vocoder does not use.
        init(rates: [Int], featureSize: Int, weights: CaramelWeights) throws {
            self.featureSize = featureSize
            samplesPerFrame = rates.reduce(1, *)
            func mismatch(_ name: String) -> SpeechSynthesisError {
                .unsupportedConfiguration("The tensor \(name) of the vocoder does not fit the model.")
            }
            // A convolution weight has the layout of MLX: output channels, kernel, input channels of a group.
            func weight(_ name: String, kernel: Int) throws -> MLXArray {
                let array = try weights.array(name)
                guard array.ndim == 3, array.dim(1) == kernel else { throw mismatch(name) }
                return array
            }
            inputDepthwiseWeight = try weight("in0.w", kernel: 7)
            inputDepthwiseBias = try weights.array("in0.b")
            inputGroups = inputDepthwiseWeight.dim(0)
            guard inputGroups == featureSize, inputDepthwiseWeight.dim(2) == 1 else { throw mismatch("in0.w") }
            inputPointwiseWeight = try weight("in1.w", kernel: 1)
            inputPointwiseBias = try weights.array("in1.b")
            guard inputPointwiseWeight.dim(2) == featureSize else { throw mismatch("in1.w") }
            var channels = inputPointwiseWeight.dim(0)
            var blocks: [Block] = []
            for (index, stride) in rates.enumerated() {
                let name = "b\(index)"
                let padding = (stride + 1) / 2
                let upsampleWeight = try weight("\(name).up_w", kernel: 2 * stride)
                guard upsampleWeight.dim(2) == channels else { throw mismatch("\(name).up_w") }
                channels = upsampleWeight.dim(0)
                var units: [ResidualUnit] = []
                for (unit, dilation) in [1, 3, 9].enumerated() {
                    let prefix = "\(name).r\(unit)"
                    let depthwise = try weight("\(prefix).w1", kernel: 7)
                    let pointwise = try weight("\(prefix).w3", kernel: 1)
                    guard depthwise.dim(0) == channels, depthwise.dim(2) == 1, pointwise.dim(0) == channels,
                        pointwise.dim(2) == channels
                    else { throw mismatch(prefix) }
                    units.append(
                        ResidualUnit(
                            firstAlpha: try weights.array("\(prefix).a0"),
                            depthwiseWeight: depthwise,
                            depthwiseBias: try weights.array("\(prefix).b1"),
                            groups: channels,
                            dilation: dilation,
                            padding: 6 * dilation,
                            secondAlpha: try weights.array("\(prefix).a2"),
                            pointwiseWeight: pointwise,
                            pointwiseBias: try weights.array("\(prefix).b3")
                        )
                    )
                }
                blocks.append(
                    Block(
                        scale: try weights.array("\(name).sr_scale"),
                        bias: try weights.array("\(name).sr_bias"),
                        alpha: try weights.array("\(name).up_a"),
                        upsampleWeight: upsampleWeight,
                        upsampleBias: try weights.array("\(name).up_b"),
                        stride: stride,
                        trim: padding * 2 - (stride % 2),
                        units: units
                    )
                )
            }
            self.blocks = blocks
            outputAlpha = try weights.array("out.a")
            outputWeight = try weight("out.w", kernel: 7)
            outputBias = try weights.array("out.b")
            guard outputWeight.dim(0) == 1, outputWeight.dim(2) == channels else { throw mismatch("out.w") }
            try weights.finish()
        }

        /// The Snake activation: `x + sin²(αx) / α`.
        private static func snake(_ x: MLXArray, _ alpha: MLXArray) -> MLXArray {
            let sine = sin(alpha * x)
            return x + (1.0 / (alpha + Float(1e-9))) * (sine * sine)
        }

        /// A convolution with a stride of 1 that pads on the left only.
        private static func convolution(
            _ x: MLXArray,
            _ weight: MLXArray,
            _ bias: MLXArray,
            padding: Int,
            dilation: Int = 1,
            groups: Int = 1
        ) -> MLXArray {
            let x = padding > 0 ? padded(x, widths: [0, [padding, 0], 0]) : x
            return conv1d(x, weight, stride: 1, padding: 0, dilation: dilation, groups: groups) + bias
        }

        /// Decodes the latent frames of a whole take to samples, a limited number of frames in each call.
        ///
        /// The memory of one call grows with its frames: a transposed convolution makes a matrix
        /// with a row for each of its output samples. So a take is decoded in pieces, as a stream is,
        /// with a state that starts with the take. The samples are those of one call for all frames,
        /// to the rounding of the sums.
        ///
        /// - Parameters:
        ///   - latents: Latent frames, with the shape `[1, frames, featureSize]`.
        ///   - framesPerPiece: The most frames of one call.
        ///   - afterPiece: A function that the decoder calls after each piece, with the number of frames
        ///     that are decoded. An error that it throws stops the decoding.
        /// - Returns: `frames * samplesPerFrame` samples.
        func decode(
            _ latents: MLXArray,
            framesPerPiece: Int,
            afterPiece: (Int) throws -> Void
        ) rethrows -> [Float] {
            let frameCount = latents.dim(1)
            var state: StreamState? = StreamState()
            var samples: [Float] = []
            samples.reserveCapacity(frameCount * samplesPerFrame)
            var start = 0
            while start < frameCount {
                let end = min(start + max(framesPerPiece, 1), frameCount)
                samples += decode(latents[0..., start ..< end, 0...], state: &state)
                try afterPiece(end)
                start = end
            }
            return samples
        }

        /// Decodes latent frames to samples.
        ///
        /// - Parameters:
        ///   - latents: Latent frames, with the shape `[1, frames, featureSize]`.
        ///   - state: The state of a stream, which the call reads and updates,
        ///     or `nil` to decode a whole utterance in one call.
        /// - Returns: `frames * samplesPerFrame` samples.
        func decode(_ latents: MLXArray, state: inout StreamState?) -> [Float] {
            var stream = state
            // In a stream, a causal convolution takes the inputs that its padding would cover from the piece before.
            func causal(
                _ key: String,
                _ x: MLXArray,
                _ weight: MLXArray,
                _ bias: MLXArray,
                padding: Int,
                groups: Int = 1,
                dilation: Int = 1
            ) -> MLXArray {
                guard stream != nil else {
                    return Self.convolution(x, weight, bias, padding: padding, dilation: dilation, groups: groups)
                }
                let joined =
                    if let history = stream?.history[key] {
                        concatenated([history, x], axis: 1)
                    } else {
                        padded(x, widths: [0, [padding, 0], 0])
                    }
                stream?.history[key] = joined[0..., (joined.dim(1) - padding)..., 0...]
                return Self.convolution(joined, weight, bias, padding: 0, dilation: dilation, groups: groups)
            }

            var x = causal(
                "in",
                latents.asType(.float32),
                inputDepthwiseWeight,
                inputDepthwiseBias,
                padding: 6,
                groups: inputGroups
            )
            x = Self.convolution(x, inputPointwiseWeight, inputPointwiseBias, padding: 0)
            for (index, block) in blocks.enumerated() {
                x = Self.snake(x * block.scale + block.bias, block.alpha)
                x = convTransposed1d(x, block.upsampleWeight, stride: block.stride, padding: 0)
                let length = x.dim(1)
                let trim = block.trim
                if stream != nil, trim > 0 {
                    // The output of a transposed convolution overlaps the next piece by one stride.
                    // The tail is added there, before the bias and the residual units.
                    let tail = x[0..., (length - trim)..., 0...]
                    x = x[0..., ..<(length - trim), 0...]
                    if let earlier = stream?.tails[index] {
                        x = concatenated([x[0..., ..<trim, 0...] + earlier, x[0..., trim..., 0...]], axis: 1)
                    }
                    stream?.tails[index] = tail
                } else if trim > 0 {
                    x = x[0..., ..<(length - trim), 0...]
                }
                x = x + block.upsampleBias
                for (unit, residual) in block.units.enumerated() {
                    let y = causal(
                        "\(index).\(unit)",
                        Self.snake(x, residual.firstAlpha),
                        residual.depthwiseWeight,
                        residual.depthwiseBias,
                        padding: residual.padding,
                        groups: residual.groups,
                        dilation: residual.dilation
                    )
                    x =
                        x
                        + Self.convolution(
                            Self.snake(y, residual.secondAlpha),
                            residual.pointwiseWeight,
                            residual.pointwiseBias,
                            padding: 0
                        )
                }
                // A whole utterance is large in the last blocks, so each block is computed before the next.
                if stream == nil { eval(x) }
            }
            x = tanh(causal("out", Self.snake(x, outputAlpha), outputWeight, outputBias, padding: 6))
            eval([x] + (stream?.arrays ?? []))
            state = stream
            return x[0, 0..., 0].asArray(Float.self)
        }
    }
#endif
