#if MLX
    import Foundation
    import Testing

    @testable import AnySpeechSynthesizer

    /// Tests of the limiter of a stream with a fixed gain, which compute on the CPU.
    @Suite struct CaramelStreamLevelTests {
        static let sampleRate = 48_000.0

        /// A tone of 220 Hz with a peak value.
        private func tone(peak: Float, count: Int) -> [Float] {
            (0 ..< count).map { peak * Float(sin(2 * Double.pi * 220 * Double($0) / Self.sampleRate)) }
        }

        /// Audio that stays under the ceiling after the gain has the gain only, sample for sample.
        @Test func quietAudioHasTheFixedGainOnly() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate, isAutomatic: false)
            #expect(abs(20 * log10(Double(level.gain)) - CaramelStreamLevel.gainInDecibels) < 1e-4)
            #expect(level.gain > 1)
            let input = tone(peak: 0.9 * CaramelStreamLevel.ceiling / level.gain, count: 4_800)
            let output = level.apply(to: input)
            #expect(output == input.map { $0 * level.gain })
            #expect(level.limiterGain == 1)
        }

        /// No sample passes the ceiling, from the first loud sample on, and the limiter adds no delay.
        @Test func loudAudioStaysUnderTheCeilingWithoutDelay() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate, isAutomatic: false)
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
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate, isAutomatic: false)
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
            var whole = CaramelStreamLevel(sampleRate: Self.sampleRate, isAutomatic: false)
            let expected = whole.apply(to: input)
            var pieces = CaramelStreamLevel(sampleRate: Self.sampleRate, isAutomatic: false)
            var output: [Float] = []
            for start in stride(from: 0, to: input.count, by: 1_234) {
                output += pieces.apply(to: Array(input[start ..< min(start + 1_234, input.count)]))
            }
            #expect(output == expected)
            #expect(pieces.limiterGain == whole.limiterGain)
        }

        /// The gain, the ceiling, and the release time are the same at another sample rate.
        @Test(arguments: [24_000.0, 44_100.0])
        func gainCeilingAndReleaseAreTheSameAtAnotherSampleRate(sampleRate: Double) {
            func tone(peak: Float, count: Int) -> [Float] {
                (0 ..< count).map { peak * Float(sin(2 * Double.pi * 220 * Double($0) / sampleRate)) }
            }
            var quiet = CaramelStreamLevel(sampleRate: sampleRate, isAutomatic: false)
            let input = tone(peak: 0.9 * CaramelStreamLevel.ceiling / quiet.gain, count: Int(sampleRate / 10))
            #expect(quiet.apply(to: input) == input.map { $0 * quiet.gain })
            #expect(abs(20 * log10(Double(quiet.gain)) - CaramelStreamLevel.gainInDecibels) < 1e-4)

            var loud = CaramelStreamLevel(sampleRate: sampleRate, isAutomatic: false)
            let output = loud.apply(to: [0.5] + tone(peak: 0.8, count: Int(sampleRate / 5)))
            #expect(output.allSatisfy { abs($0) <= CaramelStreamLevel.ceiling })
            #expect(abs(output[0] - CaramelStreamLevel.ceiling) < 1e-6)

            // After one release time, 63% of the reduction is back: the time is in seconds, not in samples.
            var level = CaramelStreamLevel(sampleRate: sampleRate, isAutomatic: false)
            _ = level.apply(to: [1])
            let lowered = level.limiterGain
            _ = level.apply(to: [Float](repeating: 0, count: Int(CaramelStreamLevel.releaseTime * sampleRate)))
            let recovered = (level.limiterGain - lowered) / (1 - lowered)
            #expect(abs(recovered - 0.632) < 0.01, "\(recovered)")
        }

        /// A gain of zero decibels changes only the samples over the ceiling.
        @Test func otherGainIsApplied() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate, gainInDecibels: 0, isAutomatic: false)
            #expect(level.gain == 1)
            #expect(level.apply(to: [0.25, -0.5]) == [0.25, -0.5])
        }
    }

    /// Tests of the slow automatic gain of a stream, which compute on the CPU.
    @Suite struct CaramelAutomaticGainTests {
        static let sampleRate = 48_000.0
        /// The samples of one block of the gain: 5 ms.
        static let block = 240

        /// A tone of 220 Hz with a peak value.
        private func tone(peak: Float, seconds: Double) -> [Float] {
            (0 ..< Int(seconds * Self.sampleRate)).map {
                peak * Float(sin(2 * Double.pi * 220 * Double($0) / Self.sampleRate))
            }
        }

        /// The gain before each block of a signal, in decibels, and the output.
        private func gains(_ level: inout CaramelStreamLevel, _ input: [Float]) -> (gains: [Double], output: [Float]) {
            var gains: [Double] = []
            var output: [Float] = []
            for start in stride(from: 0, to: input.count, by: Self.block) {
                gains.append(level.currentGainInDecibels)
                output += level.apply(to: Array(input[start ..< min(start + Self.block, input.count)]))
            }
            gains.append(level.currentGainInDecibels)
            return (gains, output)
        }

        /// The greatest change of the gain over one second.
        private func greatestChangeInOneSecond(_ gains: [Double]) -> Double {
            let second = Int(Self.sampleRate) / Self.block
            return gains.indices.dropLast(second).reduce(0) { max($0, abs(gains[$1 + second] - gains[$1])) }
        }

        /// A run starts with the starting gain, and the gain adds no delay:
        /// the first samples out are the first samples in, with that gain.
        @Test func runStartsWithTheStartingGainAndNoDelay() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate)
            #expect(level.currentGainInDecibels == CaramelStreamLevel.gainInDecibels)
            let input = tone(peak: 0.002, seconds: 1)
            let output = level.apply(to: input)
            #expect(output.count == input.count)
            #expect(output[..<Self.block] == input[..<Self.block].map { $0 * level.gain }[...])
            // Later samples have another gain, because the tone is quiet.
            #expect(abs(output[47_000]) > abs(input[47_000] * level.gain) * 1.1)
        }

        /// The gain of a sample depends only on the samples before it: it reads no sample ahead.
        @Test func gainReadsNoSampleAhead() {
            let quiet = tone(peak: 0.002, seconds: 2)
            var loudEnd = quiet
            let change = 60_000
            for index in change ..< loudEnd.count { loudEnd[index] *= 100 }
            var first = CaramelStreamLevel(sampleRate: Self.sampleRate)
            var second = CaramelStreamLevel(sampleRate: Self.sampleRate)
            let (a, b) = (first.apply(to: quiet), second.apply(to: loudEnd))
            #expect(a[..<change] == b[..<change])
            #expect(a[change...] != b[change...])
        }

        /// Quiet speech gets more gain and loud speech less, never faster than the greatest rate,
        /// and within the limits of the gain.
        @Test func gainFollowsTheLoudnessSlowlyAndWithinItsLimits() {
            let rate = CaramelAutomaticGain.maximumRate
            let range = CaramelAutomaticGain.gainRange
            let start = CaramelStreamLevel.gainInDecibels

            var quiet = CaramelStreamLevel(sampleRate: Self.sampleRate)
            let rising = gains(&quiet, tone(peak: 0.001, seconds: 8)).gains
            #expect(rising[200] > start + 1 && rising[200] <= start + rate + 1e-9)
            #expect(abs(rising[rising.count - 1] - range.upperBound) < 0.1)
            #expect(rising.allSatisfy { range.contains($0) })
            #expect(greatestChangeInOneSecond(rising) <= rate + 1e-9)
            // The change has no step: from one block to the next, it is the rate for 5 ms at most.
            #expect(zip(rising, rising.dropFirst()).allSatisfy { abs($1 - $0) <= rate * 0.005 + 1e-12 })

            var loud = CaramelStreamLevel(sampleRate: Self.sampleRate)
            let falling = gains(&loud, tone(peak: 0.8, seconds: 8)).gains
            #expect(falling[200] < start - 1 && falling[200] >= start - rate - 1e-9)
            #expect(abs(falling[falling.count - 1] - range.lowerBound) < 0.1)
            #expect(greatestChangeInOneSecond(falling) <= rate + 1e-9)

            // Speech that changes its level at once does not make the gain faster.
            var mixed = CaramelStreamLevel(sampleRate: Self.sampleRate)
            let input = tone(peak: 0.001, seconds: 2) + tone(peak: 0.8, seconds: 2) + tone(peak: 0.001, seconds: 2)
            #expect(greatestChangeInOneSecond(gains(&mixed, input).gains) <= rate + 1e-9)
        }

        /// A long tone comes to rest at the target loudness, when the gain for it is within the limits.
        @Test func steadySoundComesToTheTargetLoudness() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate)
            // This tone needs about 14 dB.
            let (gains, output) = gains(&level, tone(peak: 0.0535, seconds: 12))
            let last = Array(output[(output.count - 96_000)...])
            let loudness = CaramelSignal.integratedLoudness(last.map(Double.init), sampleRate: Self.sampleRate)
            // The guess of the start still has a part of the measure, which becomes less with the time.
            #expect(abs(loudness - CaramelAutomaticGain.targetLoudness) < 0.6, "\(loudness) LUFS")
            #expect(abs(gains[gains.count - 1] - 14) < 1, "\(gains[gains.count - 1]) dB")
            // The limiter had no work, so the test measured the gain alone.
            #expect(level.limiterGain == 1)
            // At rest, the gain does not move: in the last second, it changed by less than 0.1 dB.
            #expect(abs(gains[gains.count - 1] - gains[gains.count - 201]) < 0.1)
        }

        /// Silence before the first sound leaves the gain where it is, and a long pause does not add gain
        /// beyond what the speech before it asked for.
        @Test func silenceDoesNotMoveTheGain() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate)
            let silence = [Float](repeating: 0, count: 144_000)
            #expect(gains(&level, silence).gains.allSatisfy { abs($0 - CaramelStreamLevel.gainInDecibels) < 1e-9 })

            // After speech, the gain goes on to the gain that the speech asked for, and no further:
            // a long pause does not bring it to the greatest gain.
            var spoken = CaramelStreamLevel(sampleRate: Self.sampleRate)
            let before = gains(&spoken, tone(peak: 0.0535, seconds: 12)).gains
            let after = gains(&spoken, silence + silence + silence).gains
            #expect(abs(after[after.count - 1] - before[before.count - 1]) < 0.3)
            #expect(abs(after[after.count - 1] - after[after.count - 201]) < 1e-6)
        }

        /// A pause does not stop the gain. After a short, quiet sound the gain is still on its way,
        /// and it goes on through the pause, at its rate, toward the gain that the sound asked for.
        @Test func gainGoesOnThroughAPauseAfterAShortSound() throws {
            let rate = CaramelAutomaticGain.maximumRate
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate)
            let sound = gains(&level, tone(peak: 0.01, seconds: 1)).gains
            let pause = gains(&level, [Float](repeating: 0, count: 3 * 48_000)).gains
            let start = try #require(sound.last)
            // The values of the review: 11.73 dB after the sound, and 14.55 dB after one second of the pause.
            #expect(abs(start - 11.73) < 0.05, "\(start) dB")
            #expect(abs(pause[200] - 14.55) < 0.05, "\(pause[200]) dB")
            #expect(greatestChangeInOneSecond(sound + pause) <= rate + 1e-9)
            // The gain comes to rest in the pause, under its greatest value: silence alone asks for no gain.
            let end = try #require(pause.last)
            #expect(abs(end - pause[pause.count - 201]) < 0.05)
            #expect(end < CaramelAutomaticGain.gainRange.upperBound - 1, "\(end) dB")
            // The level that decides whether a block is speech falls slowly, so the first blocks of the pause
            // are in the estimate, and the gain rests above the gain that the sound alone asks for:
            // the guess of the start with the weight of 0.5 s, and the sound for 1 s.
            let target = CaramelAutomaticGain.targetLoudness
            let loudness = CaramelSignal.integratedLoudness(
                tone(peak: 0.01, seconds: 2).map(Double.init),
                sampleRate: Self.sampleRate
            )
            func power(_ loudness: Double) -> Double { pow(10, (loudness + 0.691) / 10) }
            let guess = power(target - CaramelStreamLevel.gainInDecibels)
            let prior = CaramelAutomaticGain.priorDuration
            let asked = target - CaramelSignal.loudness(ofMeanSquare: (guess * prior + power(loudness)) / (prior + 1))
            // The level falls by the 10 dB of the gate in 0.46 s, so that much silence is in the estimate.
            let counted = CaramelAutomaticGain.momentaryTime * log(10)
            let expected = asked + 10 * log10((prior + 1 + counted) / (prior + 1))
            #expect(end > asked + 1, "\(end) and \(asked) dB")
            #expect(abs(end - expected) < 0.2, "\(end) and \(expected) dB")
        }

        /// A new run starts as the first run did, whatever the run before was.
        @Test func newRunStartsFromTheStartingGain() {
            let run = tone(peak: 0.004, seconds: 2)
            var fresh = CaramelStreamLevel(sampleRate: Self.sampleRate)
            let expected = fresh.apply(to: run)

            var level = CaramelStreamLevel(sampleRate: Self.sampleRate)
            _ = level.apply(to: tone(peak: 0.0005, seconds: 3))
            #expect(level.currentGainInDecibels > CaramelStreamLevel.gainInDecibels + 3)
            level.startRun()
            #expect(level.currentGainInDecibels == CaramelStreamLevel.gainInDecibels)
            #expect(level.apply(to: run) == expected)
            // Without the start of a run, the gain goes on from the run before.
            var carried = CaramelStreamLevel(sampleRate: Self.sampleRate)
            _ = carried.apply(to: tone(peak: 0.0005, seconds: 3))
            #expect(carried.apply(to: run) != expected)
        }

        /// Pieces of any length give the samples of one call.
        @Test func piecesGiveTheSamplesOfOneCall() {
            let input = tone(peak: 0.002, seconds: 1) + tone(peak: 0.9, seconds: 1) + tone(peak: 0.01, seconds: 1)
            var whole = CaramelStreamLevel(sampleRate: Self.sampleRate)
            let expected = whole.apply(to: input)
            var pieces = CaramelStreamLevel(sampleRate: Self.sampleRate)
            var output: [Float] = []
            for start in stride(from: 0, to: input.count, by: 1_001) {
                output += pieces.apply(to: Array(input[start ..< min(start + 1_001, input.count)]))
            }
            #expect(output == expected)
            #expect(pieces.currentGainInDecibels == whole.currentGainInDecibels)
        }

        /// The automatic gain has the same speed, limits, and target at another sample rate.
        @Test(arguments: [24_000.0, 44_100.0])
        func automaticGainIsTheSameAtAnotherSampleRate(sampleRate: Double) {
            func tone(peak: Float, seconds: Double) -> [Float] {
                (0 ..< Int(seconds * sampleRate)).map {
                    peak * Float(sin(2 * Double.pi * 220 * Double($0) / sampleRate))
                }
            }
            /// The gain at each tenth of a second of a signal, in decibels, and the output.
            func gains(_ level: inout CaramelStreamLevel, _ input: [Float]) -> (gains: [Double], output: [Float]) {
                let step = Int(sampleRate / 10)
                var gains: [Double] = []
                var output: [Float] = []
                for start in stride(from: 0, to: input.count, by: step) {
                    gains.append(level.currentGainInDecibels)
                    output += level.apply(to: Array(input[start ..< min(start + step, input.count)]))
                }
                gains.append(level.currentGainInDecibels)
                return (gains, output)
            }
            let rate = CaramelAutomaticGain.maximumRate
            let start = CaramelStreamLevel.gainInDecibels

            // A quiet tone: the gain rises at the greatest rate, which is in decibels for each second.
            var quiet = CaramelStreamLevel(sampleRate: sampleRate)
            let rising = gains(&quiet, tone(peak: 0.001, seconds: 8)).gains
            #expect(rising[0] == start)
            #expect(rising[10] > start + 1 && rising[10] <= start + rate + 1e-6, "\(rising[10])")
            #expect(zip(rising, rising.dropFirst(10)).allSatisfy { abs($1 - $0) <= rate + 1e-6 })
            #expect(abs(rising[rising.count - 1] - CaramelAutomaticGain.gainRange.upperBound) < 0.1)

            // A steady tone comes to the target loudness, as at the model's rate.
            var level = CaramelStreamLevel(sampleRate: sampleRate)
            let (steady, output) = gains(&level, tone(peak: 0.0535, seconds: 12))
            let last = Array(output[(output.count - Int(2 * sampleRate))...])
            let loudness = CaramelSignal.integratedLoudness(last.map(Double.init), sampleRate: sampleRate)
            #expect(abs(loudness - CaramelAutomaticGain.targetLoudness) < 0.6, "\(loudness) LUFS")
            #expect(abs(steady[steady.count - 1] - 14) < 1, "\(steady[steady.count - 1]) dB")
            #expect(level.limiterGain == 1)
        }

        /// Without the automatic gain, every sample has the fixed gain.
        @Test func fixedGainDoesNotFollowTheLoudness() {
            var level = CaramelStreamLevel(sampleRate: Self.sampleRate, isAutomatic: false)
            let input = tone(peak: 0.001, seconds: 3)
            #expect(level.apply(to: input) == input.map { $0 * level.gain })
            #expect(abs(level.currentGainInDecibels - CaramelStreamLevel.gainInDecibels) < 1e-4)
        }
    }
#endif
