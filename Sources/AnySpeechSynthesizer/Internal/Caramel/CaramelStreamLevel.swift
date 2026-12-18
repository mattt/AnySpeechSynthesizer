#if MLX
    import Foundation

    /// The level of a stream or playback: one gain for every sample, and a limiter for the peaks.
    ///
    /// The vocoder's audio is quiet, and the mastering of a file needs the whole run to measure its loudness.
    /// A stream cannot wait for the run, so it gets a fixed gain, which brings the median stream
    /// near the loudness of a mastered file, ``CaramelMastering/targetLoudness``.
    /// The gain does not make streams equal: a quiet run of the model stays quieter than a loud one.
    /// The limiter lowers its gain at the sample that would pass the ceiling and lets it rise again slowly.
    /// It reads no sample ahead, so it adds no delay: each sample in gives one sample out.
    ///
    /// The value holds the limiter's gain between two pieces,
    /// so the audio of pieces is the audio of the same samples in one call.
    struct CaramelStreamLevel: Sendable {
        /// The fixed gain, in decibels.
        ///
        /// The value comes from `CaramelMeasurementTests.streamLevels`, on 2026-12-17:
        /// 72 streams with 7 steps, of 6 texts with both voices and the six tones.
        /// At the vocoder's level, their loudness was from -37.9 to -18.7 LUFS, with a median of -24.4.
        /// With this gain and the limiter, the median was -16.3 LUFS, and the median level -17.0 dBFS RMS,
        /// against -16.8 dBFS RMS for the same audio after the mastering of a file.
        static let gainInDecibels = 9.0

        /// The greatest sample after the limiter, which is that of the mastering: -1.35 dB.
        static let ceiling = Float(CaramelMastering.ceiling)

        /// The time in which the limiter's gain recovers 63% of its reduction, in seconds.
        ///
        /// The vocoder's peaks are about 20 dB over its level, so the limiter works in most streams.
        /// A longer time holds the speech after a peak down for longer: in the 72 streams, the limiter lowered
        /// 12% of the samples by more than 1 dB with this time, and 18% with 100 ms.
        /// A shorter time lets the gain follow single periods of a voice, which changes their shape:
        /// 0.06% of the samples were at the ceiling with this time, and 0.07% with 30 ms.
        /// The mastering of a file lowers about 55 ms around a peak.
        static let releaseTime = 0.05

        /// The fixed gain, as a factor.
        let gain: Float
        /// The part of the limiter's reduction that recovers with each sample.
        private let recovery: Double
        /// The limiter's gain, from 0 through 1. It is 1 before the first peak.
        ///
        /// The value is in double precision: a single-precision value near 1 is too coarse
        /// for the small steps of the recovery, and would stop a little under 1.
        private(set) var limiterGain = 1.0

        /// Creates the level of one stream.
        ///
        /// - Parameters:
        ///   - sampleRate: The sample rate of the audio, in hertz.
        ///   - gainInDecibels: The fixed gain. Measurements pass other values.
        ///   - releaseTime: The time of the limiter's recovery, in seconds. Measurements pass other values.
        init(
            sampleRate: Double,
            gainInDecibels: Double = Self.gainInDecibels,
            releaseTime: Double = Self.releaseTime
        ) {
            gain = Float(pow(10, gainInDecibels / 20))
            recovery = 1 - exp(-1 / (releaseTime * sampleRate))
        }

        /// Returns the next samples of the stream with the gain and the limiter.
        ///
        /// - Parameter samples: The samples that follow those of the call before.
        /// - Returns: The same number of samples, none greater than ``ceiling``.
        mutating func apply(to samples: [Float]) -> [Float] {
            let ceiling = Double(Self.ceiling)
            var limiterGain = limiterGain
            var output = samples
            for index in output.indices {
                let sample = output[index] * gain
                let magnitude = Double(abs(sample))
                limiterGain += (1 - limiterGain) * recovery
                if magnitude * limiterGain > ceiling { limiterGain = ceiling / magnitude }
                // The product can pass the ceiling by one rounding step.
                output[index] = min(Self.ceiling, max(-Self.ceiling, Float(Double(sample) * limiterGain)))
            }
            self.limiterGain = limiterGain
            return output
        }
    }
#endif
