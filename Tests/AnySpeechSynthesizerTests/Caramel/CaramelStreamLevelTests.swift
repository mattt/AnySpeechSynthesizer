#if MLX
    import Foundation
    import Testing

    @testable import AnySpeechSynthesizer

    /// Tests of the gain and the limiter of a stream, which compute on the CPU.
    @Suite struct CaramelStreamLevelTests {
        static let sampleRate = 48_000.0

        /// A tone of 220 Hz with a peak value.
        private func tone(peak: Float, count: Int) -> [Float] {
            (0 ..< count).map { peak * Float(sin(2 * Double.pi * 220 * Double($0) / Self.sampleRate)) }
        }

        /// Audio that stays under the ceiling after the gain has the gain only, sample for sample.
        @Test func quietAudioHasTheFixedGainOnly() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate)
            #expect(abs(20 * log10(Double(level.gain)) - CaramelStreamLevel.gainInDecibels) < 1e-4)
            #expect(level.gain > 1)
            let input = tone(peak: 0.9 * CaramelStreamLevel.ceiling / level.gain, count: 4_800)
            let output = level.apply(to: input)
            #expect(output == input.map { $0 * level.gain })
            #expect(level.limiterGain == 1)
        }

        /// No sample passes the ceiling, from the first loud sample on, and the limiter adds no delay.
        @Test func loudAudioStaysUnderTheCeilingWithoutDelay() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate)
            // The first sample is already a peak: a limiter that reads ahead would have nothing to read.
            let input = [Float](repeating: 0.5, count: 10) + tone(peak: 0.8, count: 9_600)
            let output = level.apply(to: input)
            #expect(output.count == input.count)
            #expect(output.allSatisfy { abs($0) <= CaramelStreamLevel.ceiling })
            #expect(abs(output[0] - CaramelStreamLevel.ceiling) < 1e-6)
            // The limiter lowers its gain and does not cut the wave flat.
            // A cut at the ceiling would hold 4 of 5 samples of this tone there.
            func partAtCeiling(_ samples: ArraySlice<Float>) -> Double {
                Double(samples.count { abs($0) >= 0.999 * CaramelStreamLevel.ceiling }) / Double(samples.count)
            }
            let cut = input.map { max(-CaramelStreamLevel.ceiling, min(CaramelStreamLevel.ceiling, $0 * level.gain)) }
            #expect(partAtCeiling(cut[1_000...]) > 0.75)
            #expect(partAtCeiling(output[1_000...]) < 0.25)
            // A sample keeps its sign, and silence stays silence.
            #expect(zip(input, output).allSatisfy { $0 * $1 >= 0 })
            #expect(level.apply(to: [0, 0, 0]) == [0, 0, 0])
        }

        /// The limiter's gain rises again after a peak: quiet audio that follows gets the fixed gain.
        @Test func limiterRecoversAfterAPeak() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate)
            _ = level.apply(to: [1])
            let lowered = level.limiterGain
            #expect(lowered < 1)
            // After one release time, 63% of the reduction is back.
            let count = Int(CaramelStreamLevel.releaseTime * Self.sampleRate)
            _ = level.apply(to: [Float](repeating: 0, count: count))
            let recovered = (level.limiterGain - lowered) / (1 - lowered)
            #expect(abs(recovered - 0.632) < 0.01, "\(recovered)")
            // After two seconds, the gain is the fixed gain.
            _ = level.apply(to: [Float](repeating: 0, count: 96_000))
            let quiet: Float = 0.01
            #expect(abs(level.apply(to: [quiet])[0] - quiet * level.gain) < 1e-7)
        }

        /// Pieces give the samples of one call, because the value keeps the limiter's gain between them.
        @Test func piecesGiveTheSamplesOfOneCall() {
            let input = tone(peak: 0.05, count: 5_000) + tone(peak: 0.9, count: 5_000) + tone(peak: 0.1, count: 5_000)
            var whole = CaramelStreamLevel(sampleRate: Self.sampleRate)
            let expected = whole.apply(to: input)
            var pieces = CaramelStreamLevel(sampleRate: Self.sampleRate)
            var output: [Float] = []
            for start in stride(from: 0, to: input.count, by: 1_234) {
                output += pieces.apply(to: Array(input[start ..< min(start + 1_234, input.count)]))
            }
            #expect(output == expected)
            #expect(pieces.limiterGain == whole.limiterGain)
        }

        /// A gain of zero decibels changes only the samples over the ceiling.
        @Test func otherGainIsApplied() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate, gainInDecibels: 0)
            #expect(level.gain == 1)
            #expect(level.apply(to: [0.25, -0.5]) == [0.25, -0.5])
        }
    }
#endif
