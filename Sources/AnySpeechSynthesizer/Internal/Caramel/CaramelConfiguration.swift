// This file is adapted from Caramel-2 (https://huggingface.co/naklecha/caramel-2,
// revision c9d3330b16626cbbf49339387c67386326aed792),
// Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), licensed under the Apache License, Version 2.0.
// It describes the keys of `config.json` that `caramel.py` reads.
// This file was changed from the original: the keys are properties of Swift types, and the values are checked.
// See the NOTICE file.

#if MLX
    import Foundation

    /// The sizes of Caramel-2, as its `config.json` file states them.
    struct CaramelConfiguration: Sendable, Equatable, Decodable {
        /// The sizes of the two language models, and the rotation of positions.
        struct Backbone: Sendable, Equatable, Decodable {
            var vocabularySize: Int
            var hiddenSize: Int
            var intermediateSize: Int
            var layerCount: Int
            var headCount: Int
            var keyValueHeadCount: Int
            var headSize: Int
            var normEpsilon: Float
            var rotaryBase: Double
            var maximumPosition: Int
            var originalMaximumPosition: Int
            var shortFactors: [Double]
            var longFactors: [Double]
            var residualLayerCount: Int
            var residualHasNoRotation: Bool

            enum CodingKeys: String, CodingKey {
                case vocabularySize = "vocab_size"
                case hiddenSize = "hidden_size"
                case intermediateSize = "intermediate_size"
                case layerCount = "num_layers"
                case headCount = "num_heads"
                case keyValueHeadCount = "num_kv_heads"
                case headSize = "head_dim"
                case normEpsilon = "rms_eps"
                case rotaryBase = "rope_theta"
                case maximumPosition = "max_pos"
                case originalMaximumPosition = "rope_orig_max_pos"
                case shortFactors = "rope_short_factor"
                case longFactors = "rope_long_factor"
                case residualLayerCount = "residual_layers"
                case residualHasNoRotation = "residual_no_rope"
            }
        }

        /// The sizes of the patch encoder or of the flow estimator.
        ///
        /// The width of the attention is `headCount * headSize`, which is not the hidden size:
        /// in Caramel-2 it is twice the hidden size.
        struct Stack: Sendable, Equatable, Decodable {
            var hiddenSize: Int
            var intermediateSize: Int
            var layerCount: Int
            var headCount: Int
            var headSize: Int

            enum CodingKeys: String, CodingKey {
                case hiddenSize = "hidden_size"
                case intermediateSize = "intermediate_size"
                case layerCount = "num_layers"
                case headCount = "num_heads"
                case headSize = "head_dim"
            }
        }

        /// The sample rate of the audio, in hertz.
        var sampleRate: Int
        /// The number of latent frames in a patch.
        var patchSize: Int
        /// The number of values in a latent frame.
        var featureSize: Int
        /// The most positions of a key-value cache.
        var maximumLength: Int
        /// The size of the bottleneck between the two language models.
        var quantizerSize: Int
        /// The number of steps of the bottleneck's rounding on each side of zero.
        var quantizerScale: Int
        var backbone: Backbone
        var encoder: Stack
        var flow: Stack
        /// The stride of each block of the vocoder. Their product is the number of samples in a latent frame.
        var vocoderRates: [Int]

        enum CodingKeys: String, CodingKey {
            case sampleRate = "sample_rate"
            case patchSize = "patch_size"
            case featureSize = "feat_dim"
            case maximumLength = "max_length"
            case quantizerSize = "fsq_dim"
            case quantizerScale = "fsq_scale"
            case backbone, encoder, flow
            case vocoderRates = "vocoder_rates"
        }

        /// The number of samples that the vocoder makes for one latent frame.
        var samplesPerFrame: Int { vocoderRates.reduce(1, *) }

        /// Reads a `config.json` file.
        ///
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/unsupportedConfiguration``
        ///   when the file cannot be read or has a value that the port cannot use.
        init(contentsOf url: URL) throws {
            do {
                self = try JSONDecoder().decode(CaramelConfiguration.self, from: Data(contentsOf: url))
            } catch {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The configuration in \(url.lastPathComponent) cannot be read: \(error.localizedDescription)"
                )
            }
            try validate()
        }

        /// Checks the values that the code divides by, indexes with, or allocates from.
        func validate() throws {
            let positive = [
                sampleRate, patchSize, featureSize, maximumLength, quantizerSize, quantizerScale,
                backbone.vocabularySize, backbone.hiddenSize, backbone.intermediateSize, backbone.layerCount,
                backbone.headCount, backbone.keyValueHeadCount, backbone.headSize, backbone.residualLayerCount,
                backbone.maximumPosition, backbone.originalMaximumPosition,
                encoder.hiddenSize, encoder.intermediateSize, encoder.layerCount, encoder.headCount, encoder.headSize,
                flow.hiddenSize, flow.intermediateSize, flow.layerCount, flow.headCount, flow.headSize,
            ]
            let halves = backbone.headSize / 2
            guard positive.allSatisfy({ $0 > 0 }), !vocoderRates.isEmpty, vocoderRates.allSatisfy({ $0 > 0 }),
                backbone.headSize.isMultiple(of: 2), flow.headSize == backbone.headSize,
                encoder.headSize == backbone.headSize, flow.hiddenSize.isMultiple(of: 2), flow.hiddenSize >= 4,
                backbone.headCount.isMultiple(of: backbone.keyValueHeadCount),
                backbone.shortFactors.count == halves, backbone.longFactors.count == halves,
                backbone.originalMaximumPosition > 1, backbone.normEpsilon > 0, backbone.rotaryBase > 0
            else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The configuration of the model has a value that the package cannot use."
                )
            }
        }
    }
#endif
