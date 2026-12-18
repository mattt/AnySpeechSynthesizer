#if MLX
    import Foundation
    import Synchronization

    /// The level of a stream or playback: a gain that follows the loudness of each run slowly,
    /// and a limiter for the peaks.
    ///
    /// The vocoder's audio is quiet, and its level differs from one run to the next.
    /// The mastering of a file needs the whole run to measure its loudness, and a stream cannot wait for the run.
    /// So a stream starts each run with a fixed gain, ``gainInDecibels``,
    /// and ``CaramelAutomaticGain`` then moves the gain slowly toward the loudness of a mastered file.
    /// The limiter lowers its gain at the sample that would pass the ceiling and lets it rise again.
    /// Neither part reads a sample ahead, so they add no delay: each sample in gives one sample out,
    /// and the first sample of a run has the fixed gain.
    ///
    /// The value holds its state between two pieces,
    /// so the audio of pieces is the audio of the same samples in one call.
    struct CaramelStreamLevel: Sendable {
        /// The gain at the start of each run, in decibels.
        ///
        /// The value comes from `CaramelMeasurementTests.streamLevels`:
        /// 72 streams with 7 steps, of 6 texts with both voices and the six tones.
        /// On 2026-12-18, at the vocoder's level, their loudness was from -37.6 to -19.0 LUFS,
        /// with a median of -23.9. With this gain alone and the limiter, the median was -16.2 LUFS.
        static let gainInDecibels = 9.0

        /// The greatest sample after the limiter, which is that of the mastering: -1.35 dB.
        static let ceiling = Float(CaramelMastering.ceiling)

        /// The time in which the limiter's gain recovers 63% of its reduction, in seconds.
        ///
        /// The vocoder's peaks are about 20 dB over its level, so the limiter works in most streams.
        /// A longer time holds the speech after a peak down for longer: with the fixed gain alone,
        /// on 2026-12-17, the limiter lowered 12% of the samples of the 72 streams by more than 1 dB
        /// with this time, and 18% with 100 ms.
        /// A shorter time lets the gain follow single periods of a voice, which changes their shape:
        /// 0.06% of the samples were at the ceiling with this time, and 0.07% with 30 ms.
        /// The mastering of a file lowers about 55 ms around a peak.
        static let releaseTime = 0.05

        /// The gain at the start of a run, as a factor. It is the gain of every sample without the automatic gain.
        let gain: Float
        /// The gain that follows the loudness of a run, or `nil` for the fixed gain alone.
        private(set) var automaticGain: CaramelAutomaticGain?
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
        ///   - gainInDecibels: The gain at the start of a run. Measurements pass other values.
        ///   - isAutomatic: Whether the gain follows the loudness of each run. With `false`, the gain is fixed.
        ///   - releaseTime: The time of the limiter's recovery, in seconds. Measurements pass other values.
        init(
            sampleRate: Double,
            gainInDecibels: Double = Self.gainInDecibels,
            isAutomatic: Bool = true,
            releaseTime: Double = Self.releaseTime
        ) {
            gain = Float(pow(10, gainInDecibels / 20))
            automaticGain =
                isAutomatic ? CaramelAutomaticGain(sampleRate: sampleRate, startingGain: gainInDecibels) : nil
            recovery = 1 - exp(-1 / (releaseTime * sampleRate))
        }

        /// The gain before the limiter of the next sample, in decibels.
        var currentGainInDecibels: Double {
            automaticGain?.gainInDecibels ?? 20 * log10(Double(gain))
        }

        /// Starts a run: the automatic gain forgets the run before and goes back to the fixed gain.
        ///
        /// The level of one run says little about the level of the next, so each run starts the same way.
        /// The limiter keeps its gain, which recovers in a time much shorter than a run.
        mutating func startRun() {
            automaticGain?.startRun()
        }

        /// Returns the next samples of the stream with the gain and the limiter.
        ///
        /// - Parameter samples: The samples that follow those of the call before.
        /// - Returns: The same number of samples, none greater than ``ceiling``.
        mutating func apply(to samples: [Float]) -> [Float] {
            let ceiling = Double(Self.ceiling)
            var limiterGain = limiterGain
            var automaticGain = automaticGain
            var output = samples
            for index in output.indices {
                let factor = automaticGain?.next(output[index]) ?? gain
                let sample = output[index] * factor
                let magnitude = Double(abs(sample))
                limiterGain += (1 - limiterGain) * recovery
                if magnitude * limiterGain > ceiling { limiterGain = ceiling / magnitude }
                // The product can pass the ceiling by one rounding step.
                output[index] = min(Self.ceiling, max(-Self.ceiling, Float(Double(sample) * limiterGain)))
            }
            self.limiterGain = limiterGain
            self.automaticGain = automaticGain
            return output
        }
    }

    /// A gain that follows the loudness of a run slowly, toward the loudness of a mastered file.
    ///
    /// The gain estimates the loudness of the run so far in the way of the loudness meter of the mastering:
    /// the mean square of the K-weighted samples, without the quiet parts.
    /// The estimate is not that meter's value. The meter reads blocks of 400 ms of a whole run,
    /// and the gain reads blocks of 5 ms, with a level over ``momentaryTime`` that decides which blocks count.
    /// That level falls slowly, so about the first 0.46 s of a pause is in the estimate, and lowers it.
    /// The gain of a block comes from the blocks before it only,
    /// so the gain reads no sample ahead and delays none.
    ///
    /// A pause does not stop the gain. In a pause, the gain goes on toward the value that the measure asks for,
    /// which the speech before the pause decided, and then rests.
    ///
    /// At the start of a run, the gain is the starting gain, and the measure is a guess:
    /// the loudness at which the starting gain is right, with the weight of ``priorDuration`` of speech.
    /// Each block of speech then moves the measure toward the mean of the run,
    /// so the measure moves less and less as the run goes on, and the gain comes to rest.
    /// The gain follows the measure with a smoothing of ``smoothingTime``,
    /// and never faster than ``maximumRate``, so that a listener does not hear the level move.
    struct CaramelAutomaticGain: Sendable {
        /// The loudness that the gain aims for before the limiter, in LUFS.
        ///
        /// The limiter then takes loudness away. In the 72 measured streams,
        /// this value gave a median of -16.4 LUFS after the limiter, near the loudness of a mastered file.
        static let targetLoudness = -14.5

        /// The least and the greatest gain, in decibels.
        ///
        /// The 72 measured streams needed from 3.0 to 21.6 dB to reach -16 LUFS.
        static let gainRange = 3.0 ... 21.0

        /// The greatest change of the gain in one second, in decibels, up or down.
        ///
        /// The value is on the slow side, because nobody has listened for the fastest rate that is not heard.
        /// With it, the loudness of the 72 streams had a standard deviation of 2.0 dB and a range of 11.4 dB,
        /// against 3.1 and 15.9 dB with the fixed gain. A run of a few seconds ends before the gain arrives:
        /// a rate of 6 dB in a second gave a narrower spread in a test, and more movement of the level.
        static let maximumRate = 3.0

        /// The time in which the gain covers 63% of its distance to the gain that the measure asks for, in seconds.
        static let smoothingTime = 0.3

        /// The weight of the guess at the start of a run, as seconds of speech.
        ///
        /// After this time of speech, the measure is half the guess and half the run.
        static let priorDuration = 0.5

        /// The time of the level that decides whether a block is speech, in seconds.
        static let momentaryTime = 0.2

        /// A block counts as speech when its level is no more than this under the mean level of the run so far,
        /// in decibels, as in the loudness meter, and over ``absoluteGate``.
        /// The level is that of ``momentaryTime``, so the blocks of a pause count until the level has fallen
        /// this far: about 0.46 s after speech at the mean level of the run.
        /// The rest of a pause does not change the measure.
        ///
        /// The mean level of the run is that of all its blocks over the absolute gate, without the guess,
        /// so a run that is much quieter than the guess still counts as speech.
        static let relativeGate = 10.0

        /// The level under which no block counts as speech, in LUFS, as in the loudness meter.
        static let absoluteGate = -70.0

        /// The length of a block, in seconds.
        static let blockDuration = 0.005

        private let sections: [CaramelSignal.Section]
        private let blockLength: Int
        private let startingGain: Double
        /// The mean square of K-weighted samples at which the starting gain is right.
        private let priorPower: Double
        private let momentaryCoefficient: Double
        private let smoothingCoefficient: Double

        /// The state of each filter section.
        private var filterState: [(first: Double, second: Double)]
        /// The sum of the squares of the block's samples so far, and their number.
        private var blockSum = 0.0
        private var blockCount = 0
        /// The measure: a sum of mean squares weighted by time, and the time, in seconds.
        private var powerSum: Double
        private var duration: Double
        /// The same sum and time for the blocks of the run over the absolute gate, which set the relative gate.
        private var runPowerSum = 0.0
        private var runDuration = 0.0
        /// The level that decides whether a block is speech, as a mean square. It is zero before the first sound.
        private var momentaryPower: Double
        /// The gain at the start of the current block, in decibels.
        private(set) var gainInDecibels: Double
        /// The change of the gain over the current block, in decibels.
        private var blockChange = 0.0
        /// The gain of the next sample, as a factor, and the factor that changes it from one sample to the next.
        private var factor: Double
        private var ratio = 1.0

        /// Creates the gain of one stream, at the start of a run.
        ///
        /// - Parameters:
        ///   - sampleRate: The sample rate of the audio, in hertz.
        ///   - startingGain: The gain at the start of each run, in decibels.
        init(sampleRate: Double, startingGain: Double) {
            sections = CaramelSignal.kWeighting(sampleRate: sampleRate)
            blockLength = max(1, Int((Self.blockDuration * sampleRate).rounded()))
            self.startingGain = startingGain
            priorPower = pow(10, (Self.targetLoudness - startingGain + 0.691) / 10)
            momentaryCoefficient = 1 - exp(-Self.blockDuration / Self.momentaryTime)
            smoothingCoefficient = 1 - exp(-Self.blockDuration / Self.smoothingTime)
            filterState = [(Double, Double)](repeating: (0, 0), count: sections.count)
            powerSum = priorPower * Self.priorDuration
            duration = Self.priorDuration
            momentaryPower = 0
            gainInDecibels = startingGain
            factor = pow(10, startingGain / 20)
        }

        /// Forgets the run so far: the next sample has the starting gain.
        mutating func startRun() {
            for index in filterState.indices { filterState[index] = (0, 0) }
            (blockSum, blockCount) = (0, 0)
            powerSum = priorPower * Self.priorDuration
            duration = Self.priorDuration
            (runPowerSum, runDuration) = (0, 0)
            momentaryPower = 0
            gainInDecibels = startingGain
            blockChange = 0
            factor = pow(10, startingGain / 20)
            ratio = 1
        }

        /// Returns the gain of the next sample, as a factor, and then reads the sample.
        ///
        /// - Parameter sample: The sample before any gain.
        mutating func next(_ sample: Float) -> Float {
            let gain = Float(factor)
            var value = Double(sample)
            for index in sections.indices {
                let section = sections[index]
                let output = section.b0 * value + filterState[index].first
                filterState[index].first = section.b1 * value - section.a1 * output + filterState[index].second
                filterState[index].second = section.b2 * value - section.a2 * output
                value = output
            }
            blockSum += value * value
            blockCount += 1
            factor *= ratio
            if blockCount == blockLength { endBlock() }
            return gain
        }

        /// Adds the block that ended to the measure, and sets the change of the gain over the next block.
        private mutating func endBlock() {
            let power = blockSum / Double(blockLength)
            (blockSum, blockCount) = (0, 0)
            momentaryPower += (power - momentaryPower) * momentaryCoefficient
            var gate = pow(10, (Self.absoluteGate + 0.691) / 10)
            if momentaryPower > gate {
                runPowerSum += power * Self.blockDuration
                runDuration += Self.blockDuration
            }
            if runDuration > 0 { gate = max(gate, runPowerSum / runDuration * pow(10, -Self.relativeGate / 10)) }
            if momentaryPower > gate {
                powerSum += power * Self.blockDuration
                duration += Self.blockDuration
            }
            let loudness = CaramelSignal.loudness(ofMeanSquare: powerSum / duration)
            let wanted = min(Self.gainRange.upperBound, max(Self.gainRange.lowerBound, Self.targetLoudness - loudness))
            // The block that ended had the change that the block before it set.
            gainInDecibels += blockChange
            let limit = Self.maximumRate * Self.blockDuration
            blockChange = min(limit, max(-limit, (wanted - gainInDecibels) * smoothingCoefficient))
            // The factor is computed again for each block, so that the products of a block do not add up.
            factor = pow(10, gainInDecibels / 20)
            ratio = pow(10, blockChange / (20 * Double(blockLength)))
        }
    }

    /// The gain and the limiter of one stream, which the executors of the stream use one after the other.
    ///
    /// A text that arrives in pieces has a new executor for each run of sentences, and their audio is one stream.
    /// The limiter's gain recovers over the samples of the stream, so it must go from one executor to the next:
    /// with a limiter of its own, an executor that follows a loud end would start louder than the stream allows.
    final class CaramelStreamState: Sendable {
        private let level = Mutex<CaramelStreamLevel?>(nil)

        /// Makes the level of the stream, unless an executor before made it.
        func makeLevel(sampleRate: Double, gainInDecibels: Double) {
            level.withLock { level in
                if level == nil { level = CaramelStreamLevel(sampleRate: sampleRate, gainInDecibels: gainInDecibels) }
            }
        }

        /// Reads and changes the level of the stream.
        ///
        /// - Returns: The result of the function, or `nil` when the stream has no level.
        func withLevel<Result>(_ body: (inout CaramelStreamLevel) -> Result) -> Result? {
            level.withLock { level in
                guard level != nil else { return nil }
                return body(&level!)
            }
        }
    }
#endif
