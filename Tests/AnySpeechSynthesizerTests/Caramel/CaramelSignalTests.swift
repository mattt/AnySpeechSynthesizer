#if MLX
    import Foundation
    import Testing

    @testable import AnySpeechSynthesizer

    /// The signals of `scripts/caramel_reference.py`, which the tests compute again,
    /// and the values that SciPy, pyloudnorm, and `caramel.py` gave for them.
    enum CaramelSignalFixture {
        struct Filter: Decodable {
            var kind: String
            var order: Int
            var edges: [Double]
            var impulse: [Double]
            var voice: [Double]
        }

        struct Percentiles: Decodable {
            var seed: UInt32
            var count: Int
            var q: [Double]
            var values: [Double]
            var median_of_even: Double
        }

        struct Limiter: Decodable {
            var seed: UInt32
            var count: Int
            var held: [Double]
            var smooth: [Double]
        }

        struct Signal: Decodable {
            var name: String
            var count: Int
            var pitch: Double
            var seed: UInt32
            var gain: Double
            /// The integrated loudness, or `nil` for a signal with no block above the gate.
            var lufs: Double?
            var before: Double?
            var after: Double?
            var peak: Double?
            var step: Int?
            var samples: [Double]?
            /// The first sample of a quiet part that goes to the end of the signal, and its gain.
            var quiet_from: Int?
            var quiet_gain: Float?
            /// The first sample of a click, the number of its samples, and their level.
            var click_at: Int?
            var click_count: Int?
            var click_level: Float?

            var voice: [Float] {
                var samples = CaramelSignalFixture.voice(count: count, pitch: pitch, seed: seed, gain: gain)
                if let quiet_from, let quiet_gain {
                    for index in quiet_from ..< samples.count { samples[index] *= quiet_gain }
                }
                if let click_at, let click_count, let click_level {
                    for index in click_at ..< click_at + click_count { samples[index] = click_level }
                }
                return samples
            }
        }

        struct Take: Decodable {
            var count: Int
            var pitch: Double
            var seed: UInt32
            var gain: Double
            var noise: Double
            var floor: Double
            var stopped: Bool
            var latent_seed: UInt32
        }

        struct Terms: Decodable {
            var hnr: Double
            var fry_frac: Double
            var bleed: Double
            var sim: Double
            var dur_dev: Double
            var score: Double
        }

        struct Scores: Decodable {
            var takes: [Take]
            var best: Int
            var terms: [Terms]
        }

        struct File: Decodable {
            var filters: [Filter]
            var percentiles: Percentiles
            var limiter: Limiter
            var loudness: [Signal]
            var masters: [Signal]
            var reference_seed: UInt32
            var scores: [Scores]
        }

        static func load() throws -> File {
            try CaramelFixture.decode(File.self, from: "signal-fixtures.json")
        }

        /// Values from -0.5 to 0.5 of the linear congruential generator of the script.
        static func noise(count: Int, seed: UInt32) -> [Double] {
            var state = seed
            return (0 ..< count).map { _ in
                state = state &* 1_664_525 &+ 1_013_904_223
                return Double(state) / 4_294_967_296.0 - 0.5
            }
        }

        /// The script's signal like speech: six harmonics of a pitch in bursts with pauses, and noise.
        static func voice(
            count: Int,
            pitch: Double,
            seed: UInt32,
            gain: Double,
            noise level: Double = 0.01,
            floor: Double = 0.02
        ) -> [Float] {
            let noise = noise(count: count, seed: seed)
            return (0 ..< count).map { index in
                var voice = 0.0
                for harmonic in 1 ... 6 {
                    voice +=
                        sin(2.0 * Double.pi * pitch * Double(harmonic) * Double(index) / 48000.0) / Double(harmonic)
                }
                let envelope = index % 24000 < 16800 ? 1.0 : floor
                return Float(gain * (envelope * 0.3 * voice + level * noise[index]))
            }
        }

        static func greatestDifference(_ values: [Double], _ expected: [Double]) -> Double {
            guard values.count == expected.count else { return .infinity }
            return zip(values, expected).reduce(0) { max($0, abs($1.0 - $1.1)) }
        }
    }

    /// Tests of the signal processing for the choice among takes and for the mastering.
    /// They use no GPU and no file of the model.
    @Suite struct CaramelSignalTests {
        let fixture: CaramelSignalFixture.File

        init() throws {
            fixture = try CaramelSignalFixture.load()
        }

        private func sections(_ filter: CaramelSignalFixture.Filter) -> [CaramelSignal.Section] {
            let band: CaramelSignal.Band =
                filter.kind == "highpass" ? .highpass(filter.edges[0]) : .bandpass(filter.edges[0], filter.edges[1])
            return CaramelSignal.butterworth(order: filter.order, band, sampleRate: 48000)
        }

        /// The Butterworth filters give the samples of SciPy's `butter` and `sosfilt`.
        @Test func butterworthFiltersGiveTheSamplesOfSciPy() {
            #expect(fixture.filters.count == 3)
            let voice = CaramelSignalFixture.voice(count: 48000, pitch: 140, seed: 1, gain: 1).map(Double.init)
            for filter in fixture.filters {
                let sections = sections(filter)
                #expect(sections.count == (filter.kind == "highpass" ? 1 : 3))
                var impulse = [Double](repeating: 0, count: filter.impulse.count)
                impulse[0] = 1
                let response = CaramelSignal.filter(impulse, with: sections)
                #expect(CaramelSignalFixture.greatestDifference(response, filter.impulse) < 1e-10, "\(filter.edges)")
                let filtered = CaramelSignal.filter(voice, with: sections)
                let sampled = stride(from: 0, to: filtered.count, by: 997).map { filtered[$0] }
                #expect(CaramelSignalFixture.greatestDifference(sampled, filter.voice) < 1e-8, "\(filter.edges)")
            }
        }

        /// The percentiles are those of NumPy, which interpolates between two values.
        @Test func percentilesAreThoseOfNumPy() {
            let item = fixture.percentiles
            let data = CaramelSignalFixture.noise(count: item.count, seed: item.seed)
            for (q, expected) in zip(item.q, item.values) {
                #expect(abs(CaramelSignal.percentile(data, q) - expected) < 1e-12, "\(q)")
            }
            #expect(abs(CaramelSignal.median(Array(data[..<36])) - item.median_of_even) < 1e-12)
            #expect(CaramelSignal.median([3, 1, 2]) == 2)
            #expect(CaramelSignal.percentile([7], 35) == 7)
        }

        /// The two filters of the limiter give the values of `scipy.ndimage`.
        @Test func limiterFiltersGiveTheValuesOfSciPy() {
            let item = fixture.limiter
            let trim = CaramelSignalFixture.noise(count: item.count, seed: item.seed).map { min(0, $0 * 6 + 1) }
            let held = CaramelSignal.minimumFilter(trim, size: 45, origin: 10)
            #expect(CaramelSignalFixture.greatestDifference(held, item.held) < 1e-12)
            let smooth = CaramelSignal.gaussianFilter(held, sigma: 4, truncate: 2.5)
            #expect(CaramelSignalFixture.greatestDifference(smooth, item.smooth) < 1e-12)
            // A window is cut at the ends of the values, where it repeats the nearest value.
            #expect(CaramelSignal.minimumFilter([0, -1, 0, 0, 0, 0], size: 3, origin: 1) == [0, -1, -1, -1, 0, 0])
            #expect(
                CaramelSignal.gaussianFilter([2, 2, 2], sigma: 4, truncate: 2.5).allSatisfy { abs($0 - 2) < 1e-12 }
            )
        }

        /// The loudness is that of pyloudnorm's meter for ITU-R BS.1770.
        @Test func integratedLoudnessIsThatOfPyloudnorm() {
            #expect(fixture.loudness.count == 10)
            for item in fixture.loudness {
                var samples = item.voice.map(Double.init)
                samples += [Double](repeating: 0, count: max(0, 19200 - samples.count))
                let loudness = CaramelSignal.integratedLoudness(samples, sampleRate: 48000)
                if let expected = item.lufs {
                    #expect(abs(loudness - expected) < 1e-6, "\(item.name)")
                } else {
                    #expect(loudness == -.infinity, "\(item.name)")
                }
            }
            // A signal that is shorter than one block has no loudness.
            #expect(CaramelSignal.integratedLoudness([0.1, 0.2], sampleRate: 48000) == -.infinity)
        }

        /// The mastering gives the samples of `_master_audio` without its Opus step.
        @Test func masteringGivesTheSamplesOfPython() throws {
            #expect(fixture.masters.count == 10)
            for item in fixture.masters {
                let input = item.voice
                let result = CaramelMastering.master(input, sampleRate: 48000)
                #expect(result.samples.count == input.count)
                let step = try #require(item.step)
                let sampled = stride(from: 0, to: result.samples.count, by: step).map { Double(result.samples[$0]) }
                let difference = CaramelSignalFixture.greatestDifference(sampled, try #require(item.samples))
                #expect(difference < 2e-6, "\(item.name): \(difference)")
                let peak = Double(result.samples.reduce(0) { max($0, abs($1)) })
                #expect(abs(peak - (try #require(item.peak))) < 2e-6, "\(item.name)")
                if let before = item.before {
                    #expect(abs(try #require(result.loudnessBefore) - before) < 1e-6, "\(item.name)")
                } else {
                    #expect(result.loudnessBefore == nil, "\(item.name)")
                }
            }
        }

        /// Two signals reach parts of the code that the others do not: the limiter and the relative gate.
        @Test func fixturesHaveAPeakForTheLimiterAndAPartForTheRelativeGate() throws {
            // The gain to -16 LUFS puts the click far above the ceiling, so the limiter lowers it.
            let click = try #require(fixture.masters.first { $0.name == "click" })
            let before = try #require(click.before)
            let gain = pow(10, min(-16 - before, 24) / 20)
            #expect(gain * Double(try #require(click.click_level)) > 4 * CaramelMastering.ceiling)
            let mastered = CaramelMastering.master(click.voice, sampleRate: 48000).samples
            let at = try #require(click.click_at)
            #expect(mastered[at ..< at + 24].allSatisfy { abs(Double($0)) <= CaramelMastering.ceiling + 1e-6 })
            #expect(Double(abs(mastered[at + 12])) > 0.5 * CaramelMastering.ceiling)

            // The quiet part is above the absolute gate of -70 LUFS and under the relative gate,
            // so the loudness of the signal is that of its first second, and not that of all its blocks.
            let quiet = try #require(fixture.loudness.first { $0.name == "quiet part" })
            let all = quiet.voice.map(Double.init)
            let from = try #require(quiet.quiet_from)
            let whole = CaramelSignal.integratedLoudness(all, sampleRate: 48000)
            let loud = CaramelSignal.integratedLoudness(Array(all[..<from]), sampleRate: 48000)
            let tail = CaramelSignal.integratedLoudness(Array(all[from...]), sampleRate: 48000)
            #expect(tail > -70 && tail < whole - 10)
            #expect(abs(whole - loud) < 1.5)
            #expect(abs(whole - (try #require(quiet.lufs))) < 1e-6)
        }

        /// The mastering brings speech to -16 LUFS, and keeps every sample under the ceiling of -1.35 dB.
        @Test func masteringReachesTheTargetUnderTheCeiling() throws {
            let ceiling = Float(pow(10, -1.35 / 20))
            for item in fixture.masters {
                let result = CaramelMastering.master(item.voice, sampleRate: 48000)
                #expect(result.samples.allSatisfy { abs($0) <= ceiling + 1e-6 }, "\(item.name)")
                guard let after = item.after, let before = item.before, before > -40 else { continue }
                var samples = result.samples.map(Double.init)
                samples += [Double](repeating: 0, count: max(0, 19200 - samples.count))
                let loudness = CaramelSignal.integratedLoudness(samples, sampleRate: 48000)
                #expect(abs(loudness - after) < 1e-4, "\(item.name)")
                if item.click_at == nil {
                    #expect(abs(loudness - -16) < 0.06, "\(item.name)")
                } else {
                    // The limiter lowers the samples around the click, so the result is under the target.
                    #expect(loudness < -16 && loudness > -17, "\(item.name)")
                }
            }
            // A signal with no sample of 0.001 or more is returned as it is.
            let quiet = [Float](repeating: 0.0005, count: 4800)
            #expect(CaramelMastering.master(quiet, sampleRate: 48000).samples == quiet)
            #expect(CaramelMastering.master([], sampleRate: 48000).samples.isEmpty)
        }

        private func takes(_ set: CaramelSignalFixture.Scores) -> [CaramelTakeSelector.Take] {
            set.takes.map { take in
                CaramelTakeSelector.Take(
                    latents: CaramelSignalFixture.noise(count: 64 * 40, seed: take.latent_seed).map { Float($0 * 2) },
                    featureSize: 64,
                    samples: CaramelSignalFixture.voice(
                        count: take.count,
                        pitch: take.pitch,
                        seed: take.seed,
                        gain: take.gain,
                        noise: take.noise,
                        floor: take.floor
                    ),
                    stopped: take.stopped
                )
            }
        }

        private var reference: [Float] {
            CaramelSignalFixture.noise(count: 64, seed: fixture.reference_seed).map { Float($0 + 0.2) }
        }

        /// Each term of a take's score, and the choice, are those of `_score_candidates`.
        @Test func scoresOfTakesAreThoseOfPython() throws {
            #expect(fixture.scores.count == 3)
            for set in fixture.scores {
                let takes = takes(set)
                let terms = CaramelTakeSelector.terms(of: takes, reference: reference, sampleRate: 48000)
                #expect(terms.count == set.terms.count)
                for (index, (term, expected)) in zip(terms, set.terms).enumerated() {
                    let term = try #require(term)
                    #expect(abs(term.harmonicClarity - expected.hnr) < 1e-4, "\(index)")
                    #expect(abs(term.fryFraction - expected.fry_frac) < 1e-9, "\(index)")
                    #expect(abs(term.bleed - expected.bleed) < 1e-4, "\(index)")
                    #expect(abs(term.similarity - expected.sim) < 1e-5, "\(index)")
                    #expect(abs(term.durationDeviation - expected.dur_dev) < 1e-9, "\(index)")
                    #expect(abs(term.score - expected.score) < 1e-3, "\(index)")
                }
                #expect(CaramelTakeSelector.best(of: takes, reference: reference, sampleRate: 48000) == set.best)
            }
        }

        /// The cases of the choice that need no score.
        @Test func choiceHandlesOneTakeAndShortTakes() {
            let voice = CaramelSignalFixture.voice(count: 48000, pitch: 140, seed: 1, gain: 0.5)
            let latents = CaramelSignalFixture.noise(count: 64 * 8, seed: 2).map { Float($0) }
            func take(_ samples: [Float], stopped: Bool = true) -> CaramelTakeSelector.Take {
                .init(latents: latents, featureSize: 64, samples: samples, stopped: stopped)
            }
            // One take is the choice, as in Python.
            #expect(CaramelTakeSelector.best(of: [take([])], reference: reference, sampleRate: 48000) == 0)
            // A take with less than four frames of 30 ms has no score, so another take is the choice.
            let short = take(Array(voice[..<5000]))
            #expect(
                CaramelTakeSelector.terms(of: [short, take(voice)], reference: reference, sampleRate: 48000)[0] == nil
            )
            #expect(CaramelTakeSelector.best(of: [short, take(voice)], reference: reference, sampleRate: 48000) == 1)
            // With no take that has a score, the first is the choice.
            #expect(CaramelTakeSelector.best(of: [short, short], reference: reference, sampleRate: 48000) == 0)
            // A take that did not stop by itself loses 3.5 points.
            let both = CaramelTakeSelector.terms(
                of: [take(voice), take(voice, stopped: false)],
                reference: reference,
                sampleRate: 48000
            )
            #expect(abs((both[0]?.score ?? 0) - (both[1]?.score ?? 0) - 3.5) < 1e-9)
        }
    }
#endif
