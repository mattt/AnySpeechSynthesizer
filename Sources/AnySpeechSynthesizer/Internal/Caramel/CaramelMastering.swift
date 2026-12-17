// This file is adapted from Caramel-2 (https://huggingface.co/naklecha/caramel-2,
// revision c9d3330b16626cbbf49339387c67386326aed792),
// Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), licensed under the Apache License, Version 2.0.
// It ports `_master_audio` and `_score_candidates` in `caramel.py`.
// This file was changed from the original:
// the code is rewritten in Swift, with the functions of `CaramelSignal` in place of SciPy, NumPy, and pyloudnorm;
// the mastering does not have the step that encodes the audio with Opus through the `ffmpeg` program;
// the autocorrelation of a frame is a sum of products and not a Fourier transform;
// and the reference of a voice is its stored vector only.
// See the NOTICE file.

#if MLX
    import Accelerate
    import Foundation

    /// The mastering of Caramel-2's `generate`: two filters, a gain to a loudness, and a limiter.
    ///
    /// The original also encodes the audio with Opus at 48 kbit/s and decodes it again,
    /// when the `ffmpeg` program is installed. This version does not have that step,
    /// so its audio is that of the original on a computer without `ffmpeg`.
    enum CaramelMastering {
        /// The loudness that the gain aims for, in LUFS.
        static let targetLoudness = -16.0
        /// The greatest sample after the mastering: -1.35 dB.
        static let ceiling = pow(10, -1.35 / 20)

        struct Result {
            var samples: [Float]
            /// The loudness of the filtered audio before the gain, in LUFS,
            /// or `nil` when the audio has no loudness or is returned as it is.
            var loudnessBefore: Double?
        }

        /// Masters the audio of one run.
        ///
        /// A high-pass filter at 72 Hz and a boost of 1 dB at 2.7 kHz come first.
        /// One gain for the whole run then brings the loudness to -16 LUFS, with at most 24 dB.
        /// Where a peak would pass the ceiling, a smooth envelope lowers the gain around it,
        /// and the gain is corrected up to two times for the loudness that the envelope took away.
        ///
        /// - Returns: The audio, with the same number of samples. Audio with no sample of 0.001 or more
        ///   is returned as it is.
        static func master(_ audio: [Float], sampleRate: Double) -> Result {
            let input = audio.map(Double.init)
            guard input.contains(where: { abs($0) >= 0.001 }) else { return Result(samples: audio) }

            var filtered = CaramelSignal.filter(
                input,
                with: CaramelSignal.butterworth(order: 2, .highpass(72), sampleRate: sampleRate)
            )
            let w = 2.0 * Double.pi * 2700.0 / sampleRate
            let a = pow(10.0, 1.0 / 40.0)
            let alpha = sin(w) / 1.6
            let mid = -2.0 * cos(w)
            filtered = CaramelSignal.filter(
                filtered,
                with: [
                    CaramelSignal.Section(
                        numerator: [1.0 + alpha * a, mid, 1.0 - alpha * a],
                        denominator: [1.0 + alpha / a, mid, 1.0 - alpha / a]
                    )
                ]
            )

            // The meter needs one block of 400 ms, so shorter audio is measured with silence after it.
            let blockLength = Int((sampleRate * 0.4).rounded(.toNearestOrEven))
            func loudness(_ samples: [Double]) -> Double {
                let padding = [Double](repeating: 0, count: max(0, blockLength - samples.count))
                return CaramelSignal.integratedLoudness(samples + padding, sampleRate: sampleRate)
            }
            let before = loudness(filtered)
            let isMeasured = before.isFinite && before > -55.0
            var gain = isMeasured ? min(24.0, targetLoudness - before) : 0.0

            // The peak of each millisecond.
            let size = Int(sampleRate) / 1000
            let peaks = stride(from: 0, to: filtered.count, by: size).map { start in
                filtered[start ..< min(start + size, filtered.count)].reduce(0) { max($0, abs($1)) }
            }
            var output = filtered
            for _ in 0 ..< 3 {
                let factor = pow(10.0, gain / 20.0)
                let trim = peaks.map { min(0.0, 20.0 * log10(ceiling / max($0 * factor, 1e-9))) }
                if trim.contains(where: { $0 < 0 }) {
                    // The reduction starts before a peak and ends after it, and it has no corner.
                    let held = CaramelSignal.minimumFilter(trim, size: 45, origin: 10)
                    let smooth = CaramelSignal.gaussianFilter(held, sigma: 4, truncate: 2.5)
                    output = filtered.indices.map { index in
                        let place = Double(index) / Double(size)
                        let lower = min(Int(place), smooth.count - 1)
                        let upper = min(lower + 1, smooth.count - 1)
                        let envelope = smooth[lower] + (smooth[upper] - smooth[lower]) * (place - Double(lower))
                        return filtered[index] * pow(10.0, (gain + envelope) / 20.0)
                    }
                } else {
                    output = filtered.map { $0 * factor }
                }
                let after = loudness(output)
                if !after.isFinite || !isMeasured || gain >= 24.0 || targetLoudness - after < 0.06 { break }
                gain = min(24.0, gain + targetLoudness - after)
            }
            let peak = output.reduce(0) { max($0, abs($1)) }
            if peak > ceiling {
                let scale = ceiling / peak
                output = output.map { $0 * scale }
            }
            return Result(samples: output.map { Float($0) }, loudnessBefore: before.isFinite ? before : nil)
        }
    }

    /// The choice among the takes of one run, as Caramel-2's `_score_candidates` makes it.
    ///
    /// A take's score needs no model. It is higher for a clear voice with one pitch, and lower for
    /// vocal fry, for sound in the pauses, for a voice unlike the stored one, for a length unlike
    /// that of the other takes, and for a take that the model did not end by itself.
    enum CaramelTakeSelector {
        /// One take of a run.
        struct Take {
            /// The latent frames of the take, frame after frame, each of `featureSize` values.
            var latents: [Float]
            var featureSize: Int
            /// The audio of the take.
            var samples: [Float]
            /// Whether the model ended the take by itself, and not at a limit of patches.
            var stopped: Bool
        }

        /// The parts of a take's score.
        struct Terms: Equatable {
            /// The median of the greatest autocorrelation of the voiced frames, from 0 through 1.
            var harmonicClarity: Double
            /// The part of the voiced frames with a pitch under 79 Hz.
            var fryFraction: Double
            /// The level of the quiet frames over the level of the loud frames.
            var bleed: Double
            /// The cosine of the angle between the take's mean latent frame and the voice's vector.
            var similarity: Double
            /// The distance of the take's length from the median length, as a part of that length.
            var durationDeviation: Double
            var score: Double
        }

        /// Returns the index of the take with the highest score, or 0 when no take has a score.
        ///
        /// - Parameters:
        ///   - takes: The takes of one run.
        ///   - reference: The stored vector of the voice, `vec` in `voices.safetensors`.
        static func best(of takes: [Take], reference: [Float], sampleRate: Double) -> Int {
            guard takes.count > 1 else { return 0 }
            var best = (index: 0, score: -1e9)
            for (index, terms) in terms(of: takes, reference: reference, sampleRate: sampleRate).enumerated() {
                if let terms, terms.score > best.score { best = (index, terms.score) }
            }
            return best.index
        }

        /// Returns the parts of each take's score, or `nil` for a take with less than four frames of audio.
        static func terms(of takes: [Take], reference: [Float], sampleRate: Double) -> [Terms?] {
            let norm = reference.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
            let reference = reference.map { Double($0) / (norm + 1e-8) }
            let voiceBand = CaramelSignal.butterworth(order: 3, .bandpass(80, 3400), sampleRate: sampleRate)
            let middleBand = CaramelSignal.butterworth(order: 3, .bandpass(150, 3400), sampleRate: sampleRate)
            let window = Int(0.030 * sampleRate)
            let hop = Int(0.010 * sampleRate)
            let lags = Int(sampleRate / 400) ..< Int(sampleRate / 65)
            let fryLag = Int(sampleRate / 79)

            let durations = takes.map { Double($0.samples.count) / sampleRate }
            let clean = zip(takes, durations).filter(\.0.stopped).map(\.1)
            let medianDuration = CaramelSignal.median(clean.isEmpty ? durations : clean)

            return zip(takes, durations).map { take, duration in
                guard take.samples.count >= window * 4 else { return nil }
                let samples = take.samples.map(Double.init)
                let frameCount = (samples.count - window) / hop + 1
                /// The filtered audio as the original keeps it, in single precision, and the level of each frame.
                func framed(_ sections: [CaramelSignal.Section]) -> (signal: [Double], levels: [Double]) {
                    let signal = CaramelSignal.filter(samples, with: sections).map { Double(Float($0)) }
                    let levels = signal.withUnsafeBufferPointer { buffer in
                        (0 ..< frameCount).map { frame in
                            var mean = 0.0
                            vDSP_measqvD(buffer.baseAddress! + frame * hop, 1, &mean, vDSP_Length(window))
                            return mean.squareRoot()
                        }
                    }
                    return (signal, levels)
                }

                // 1. One clear pitch in the voiced frames, and not a pitch under 79 Hz.
                let (band, levels) = framed(voiceBand)
                let threshold = max(0.012, 0.25 * (CaramelSignal.percentile(levels, 90) + 1e-8))
                let voiced = (0 ..< frameCount).filter { levels[$0] > threshold }
                var harmonicClarity = 0.0
                var fryFraction = 1.0
                if voiced.count >= 4 {
                    var peaks: [Double] = []
                    var fryCount = 0
                    var frame = [Double](repeating: 0, count: window)
                    for index in voiced {
                        let start = index * hop
                        var mean = 0.0
                        band.withUnsafeBufferPointer { buffer in
                            vDSP_meanvD(buffer.baseAddress! + start, 1, &mean, vDSP_Length(window))
                        }
                        for offset in 0 ..< window { frame[offset] = band[start + offset] - mean }
                        // The autocorrelation at a lag, which is that of the original's transform of 4,096 points:
                        // the frame and the lag together are shorter than the transform.
                        func correlation(_ lag: Int) -> Double {
                            var sum = 0.0
                            frame.withUnsafeBufferPointer { buffer in
                                vDSP_dotprD(
                                    buffer.baseAddress!,
                                    1,
                                    buffer.baseAddress! + lag,
                                    1,
                                    &sum,
                                    vDSP_Length(window - lag)
                                )
                            }
                            return sum
                        }
                        let energy = correlation(0) + 1e-8
                        var peak = (value: -Double.infinity, lag: lags.lowerBound)
                        for lag in lags {
                            let value = correlation(lag) / energy
                            if value > peak.value { peak = (value, lag) }
                        }
                        peaks.append(peak.value)
                        if peak.lag > fryLag { fryCount += 1 }
                    }
                    harmonicClarity = CaramelSignal.median(peaks)
                    fryFraction = Double(fryCount) / Double(voiced.count)
                }

                // 2. Sound in the pauses: the level of the quiet frames against the loud ones.
                let middle = framed(middleBand).levels
                let inner = middle.count > 40 ? Array(middle[15 ..< middle.count - 15]) : middle
                let loud = CaramelSignal.percentile(inner, 90) + 1e-8
                let quietLimit = CaramelSignal.percentile(inner, 35)
                let quiet = inner.filter { $0 <= quietLimit }
                let bleed = quiet.isEmpty ? 0.0 : CaramelSignal.percentile(quiet, 75) / loud

                // 3. The voice: the mean of the latent frames, without the quarter with the least norm.
                let size = take.featureSize
                let frames = take.latents.count / size
                let norms = (0 ..< frames).map { frame in
                    take.latents[frame * size ..< (frame + 1) * size].reduce(0.0) { $0 + Double($1) * Double($1) }
                        .squareRoot()
                }
                let limit = frames > 4 ? CaramelSignal.percentile(norms, 25) : -Double.infinity
                let active = (0 ..< frames).filter { norms[$0] >= limit }
                var mean = [Double](repeating: 0, count: size)
                for frame in active {
                    for index in 0 ..< size { mean[index] += Double(take.latents[frame * size + index]) }
                }
                mean = mean.map { $0 / Double(max(active.count, 1)) }
                let meanNorm = mean.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
                let similarity = zip(mean, reference).reduce(0.0) { $0 + $1.0 * $1.1 } / (meanNorm + 1e-8)

                // 4. The length against the other takes, and a clean stop.
                let durationDeviation = abs(duration - medianDuration) / max(medianDuration, 1.0)
                let score =
                    2.6 * harmonicClarity - 2.2 * fryFraction - 3.5 * max(0.0, bleed - 0.03) + 1.6 * similarity
                    - 2.2 * durationDeviation - (take.stopped ? 0.0 : 3.5)
                return Terms(
                    harmonicClarity: harmonicClarity,
                    fryFraction: fryFraction,
                    bleed: bleed,
                    similarity: similarity,
                    durationDeviation: durationDeviation,
                    score: score
                )
            }
        }
    }
#endif
