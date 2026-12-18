// The loudness meter in this file follows pyloudnorm 0.2.0 (https://github.com/csteinmetz1/pyloudnorm),
// Copyright (c) 2018 Christian Steinmetz, licensed under the MIT License,
// which Caramel-2's `_master_audio` calls: the K-weighting filters and the gated measurement of
// `Meter.integrated_loudness` and `IIRfilter.generate_coefficients`.
// This file was changed from the original: the code is rewritten in Swift, for one channel.
// The other functions are new code. They compute what the SciPy and NumPy functions compute
// that `caramel.py` calls, and they were written from the definitions of those functions.
// See the NOTICE file.

#if MLX
    import Accelerate
    import Foundation

    /// The signal processing that Caramel-2's code takes from SciPy, NumPy, and pyloudnorm,
    /// for the choice among takes and for the mastering.
    ///
    /// The functions compute in `Double` on the CPU, as the Python functions do.
    enum CaramelSignal {
        // MARK: - Filters

        /// A filter of the second order, with the first coefficient of its denominator equal to 1.
        struct Section: Equatable {
            var b0: Double
            var b1: Double
            var b2: Double
            var a1: Double
            var a2: Double

            /// Creates a section from coefficients with any first coefficient of the denominator.
            init(numerator: [Double], denominator: [Double]) {
                let a0 = denominator[0]
                (b0, b1, b2) = (numerator[0] / a0, numerator[1] / a0, numerator[2] / a0)
                (a1, a2) = (denominator[1] / a0, denominator[2] / a0)
            }
        }

        /// The band of a filter, with its edges in hertz.
        enum Band {
            case highpass(Double)
            case bandpass(Double, Double)
        }

        private struct Complex {
            var real: Double
            var imaginary: Double

            static func + (lhs: Complex, rhs: Complex) -> Complex {
                Complex(real: lhs.real + rhs.real, imaginary: lhs.imaginary + rhs.imaginary)
            }

            static func - (lhs: Complex, rhs: Complex) -> Complex {
                Complex(real: lhs.real - rhs.real, imaginary: lhs.imaginary - rhs.imaginary)
            }

            static func * (lhs: Complex, rhs: Complex) -> Complex {
                Complex(
                    real: lhs.real * rhs.real - lhs.imaginary * rhs.imaginary,
                    imaginary: lhs.real * rhs.imaginary + lhs.imaginary * rhs.real
                )
            }

            static func / (lhs: Complex, rhs: Complex) -> Complex {
                let scale = rhs.real * rhs.real + rhs.imaginary * rhs.imaginary
                return Complex(
                    real: (lhs.real * rhs.real + lhs.imaginary * rhs.imaginary) / scale,
                    imaginary: (lhs.imaginary * rhs.real - lhs.real * rhs.imaginary) / scale
                )
            }

            var squareRoot: Complex {
                let magnitude = (real * real + imaginary * imaginary).squareRoot()
                let root = ((magnitude + abs(real)) / 2).squareRoot()
                guard root > 0 else { return Complex(real: 0, imaginary: 0) }
                let other = imaginary / (2 * root)
                return real >= 0
                    ? Complex(real: root, imaginary: other)
                    : Complex(real: abs(other), imaginary: imaginary < 0 ? -root : root)
            }
        }

        /// Designs a digital Butterworth filter, as SciPy's `butter` does with `output="sos"`.
        ///
        /// The design is the analog prototype, the change of its band with the edges warped for the
        /// bilinear transform, and that transform. The sections give the filter of SciPy's sections.
        /// Their order and the zeros of each can differ, which changes the samples only by rounding.
        ///
        /// - Parameters:
        ///   - order: The order of the prototype. A band-pass filter has twice this order.
        ///   - band: The band and its edges in hertz.
        ///   - sampleRate: The sample rate in hertz.
        static func butterworth(order: Int, _ band: Band, sampleRate: Double) -> [Section] {
            // The poles of the prototype, on the left half of the unit circle.
            let prototype = stride(from: -order + 1, to: order, by: 2).map { index -> Complex in
                let angle = Double.pi * Double(index) / Double(2 * order)
                return Complex(real: -cos(angle), imaginary: -sin(angle))
            }
            // SciPy designs for a sample rate of 2, so the transform has the constant 4.
            let transform = 4.0
            func warped(_ frequency: Double) -> Complex {
                Complex(real: transform * tan(Double.pi * frequency / sampleRate), imaginary: 0)
            }
            let one = Complex(real: 1, imaginary: 0)
            var poles: [Complex] = []
            var zeros: [Complex] = []
            var gain = 1.0
            switch band {
            case .highpass(let edge):
                poles = prototype.map { warped(edge) / $0 }
                zeros = [Complex](repeating: Complex(real: 0, imaginary: 0), count: order)
            case .bandpass(let low, let high):
                let (low, high) = (warped(low).real, warped(high).real)
                let width = high - low
                let center = Complex(real: low * high, imaginary: 0)
                for pole in prototype {
                    let scaled = pole * Complex(real: width / 2, imaginary: 0)
                    let root = (scaled * scaled - center).squareRoot
                    poles += [scaled + root, scaled - root]
                }
                zeros = [Complex](repeating: Complex(real: 0, imaginary: 0), count: order)
                gain = pow(width, Double(order))
            }
            // The bilinear transform. A zero at infinity becomes a zero at -1.
            let four = Complex(real: transform, imaginary: 0)
            var numerator = one
            var denominator = one
            for zero in zeros { numerator = numerator * (four - zero) }
            for pole in poles { denominator = denominator * (four - pole) }
            gain *= (numerator / denominator).real
            var digitalZeros = zeros.map { ((four + $0) / (four - $0)).real }
            digitalZeros += [Double](repeating: -1, count: poles.count - zeros.count)
            let digitalPoles = poles.map { (four + $0) / (four - $0) }

            // One section for each pair of poles: a pole above the real axis with its conjugate,
            // or two real poles. A wide band-pass filter of an odd order has two real poles.
            var denominators = digitalPoles.filter { $0.imaginary > 0 }.map { pole in
                [1, -2 * pole.real, pole.real * pole.real + pole.imaginary * pole.imaginary]
            }
            let real = digitalPoles.filter { $0.imaginary == 0 }.map(\.real)
            precondition(
                real.count.isMultiple(of: 2) && 2 * denominators.count + real.count == digitalPoles.count,
                "The poles of the filter are not in pairs."
            )
            for index in stride(from: 0, to: real.count, by: 2) {
                denominators.append([1, -(real[index] + real[index + 1]), real[index] * real[index + 1]])
            }
            var sections: [Section] = []
            for (index, denominator) in denominators.enumerated() {
                let (first, second) = (digitalZeros[2 * index], digitalZeros[2 * index + 1])
                let scale = index == 0 ? gain : 1
                sections.append(
                    Section(
                        numerator: [scale, -scale * (first + second), scale * first * second],
                        denominator: denominator
                    )
                )
            }
            return sections
        }

        /// Filters a signal with sections one after the other, from a state of zeros,
        /// as SciPy's `sosfilt` and `lfilter` do.
        static func filter(_ signal: [Double], with sections: [Section]) -> [Double] {
            var signal = signal
            for section in sections {
                var (first, second) = (0.0, 0.0)
                for index in signal.indices {
                    let input = signal[index]
                    let output = section.b0 * input + first
                    first = section.b1 * input - section.a1 * output + second
                    second = section.b2 * input - section.a2 * output
                    signal[index] = output
                }
            }
            return signal
        }

        // MARK: - Statistics

        /// A percentile of values, as NumPy's `percentile` gives it: between two values, in proportion.
        ///
        /// - Parameters:
        ///   - values: The values, which must not be empty.
        ///   - q: The percentile, from 0 through 100.
        static func percentile(_ values: [Double], _ q: Double) -> Double {
            percentile(sorted: values.sorted(), q)
        }

        static func percentile(sorted: [Double], _ q: Double) -> Double {
            precondition(!sorted.isEmpty, "A percentile needs a value.")
            let place = q / 100 * Double(sorted.count - 1)
            let lower = Int(place.rounded(.down))
            let upper = min(lower + 1, sorted.count - 1)
            let part = place - Double(lower)
            // NumPy computes from the upper value when the place is nearer to it.
            return part < 0.5
                ? sorted[lower] + (sorted[upper] - sorted[lower]) * part
                : sorted[upper] - (sorted[upper] - sorted[lower]) * (1 - part)
        }

        /// The median of values, which must not be empty.
        static func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            let middle = sorted.count / 2
            return sorted.count.isMultiple(of: 2) ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
        }

        // MARK: - Filters of the limiter

        /// The least value in a window around each value, as `scipy.ndimage.minimum_filter1d` gives it
        /// with the mode "nearest": past an end, the window has the value at that end.
        ///
        /// - Parameters:
        ///   - size: The length of the window.
        ///   - origin: The number of places by which the window moves to the left of its center.
        static func minimumFilter(_ values: [Double], size: Int, origin: Int) -> [Double] {
            guard let last = values.indices.last else { return [] }
            let start = -(size / 2) - origin
            return values.indices.map { index in
                var least = Double.infinity
                for offset in start ..< start + size {
                    least = min(least, values[min(max(index + offset, 0), last)])
                }
                return least
            }
        }

        /// The values after a Gaussian filter, as `scipy.ndimage.gaussian_filter1d` gives them
        /// with the mode "nearest".
        ///
        /// - Parameters:
        ///   - sigma: The standard deviation of the kernel, in values.
        ///   - truncate: The half-length of the kernel, in standard deviations.
        static func gaussianFilter(_ values: [Double], sigma: Double, truncate: Double) -> [Double] {
            guard let last = values.indices.last else { return [] }
            let radius = Int(truncate * sigma + 0.5)
            var kernel = (-radius ... radius).map { exp(-0.5 / (sigma * sigma) * Double($0 * $0)) }
            let total = kernel.reduce(0, +)
            kernel = kernel.map { $0 / total }
            return values.indices.map { index in
                var sum = 0.0
                for (place, weight) in kernel.enumerated() {
                    sum += weight * values[min(max(index + place - radius, 0), last)]
                }
                return sum
            }
        }

        // MARK: - Loudness

        /// The filters of the "K-weighting" of ITU-R BS.1770, as pyloudnorm's `Meter` makes them:
        /// a high shelf and a high pass, with the formulas of the Audio EQ Cookbook.
        static func kWeighting(sampleRate: Double) -> [Section] {
            func coefficients(gain: Double, q: Double, frequency: Double, isShelf: Bool) -> Section {
                let a = pow(10, gain / 40)
                let w0 = 2 * Double.pi * (frequency / sampleRate)
                let alpha = sin(w0) / (2 * q)
                if isShelf {
                    return Section(
                        numerator: [
                            a * ((a + 1) + (a - 1) * cos(w0) + 2 * a.squareRoot() * alpha),
                            -2 * a * ((a - 1) + (a + 1) * cos(w0)),
                            a * ((a + 1) + (a - 1) * cos(w0) - 2 * a.squareRoot() * alpha),
                        ],
                        denominator: [
                            (a + 1) - (a - 1) * cos(w0) + 2 * a.squareRoot() * alpha,
                            2 * ((a - 1) - (a + 1) * cos(w0)),
                            (a + 1) - (a - 1) * cos(w0) - 2 * a.squareRoot() * alpha,
                        ]
                    )
                }
                return Section(
                    numerator: [(1 + cos(w0)) / 2, -(1 + cos(w0)), (1 + cos(w0)) / 2],
                    denominator: [1 + alpha, -2 * cos(w0), 1 - alpha]
                )
            }
            return [
                coefficients(gain: 4, q: 1 / 2.0.squareRoot(), frequency: 1500, isShelf: true),
                coefficients(gain: 0, q: 0.5, frequency: 38, isShelf: false),
            ]
        }

        /// The loudness in LUFS of a mean square of K-weighted samples.
        static func loudness(ofMeanSquare power: Double) -> Double { -0.691 + 10 * log10(power) }

        /// The integrated loudness of a mono signal in LUFS, as pyloudnorm's `Meter` measures it:
        /// the K-weighting of ITU-R BS.1770, blocks of 400 ms that overlap by 75%, and the two gates.
        ///
        /// - Returns: The loudness, or negative infinity when no block is above the gates
        ///   or the signal is shorter than one block.
        static func integratedLoudness(_ samples: [Double], sampleRate: Double) -> Double {
            let blockLength = 0.4
            guard Double(samples.count) >= blockLength * sampleRate else { return -.infinity }
            let weighted = filter(samples, with: kWeighting(sampleRate: sampleRate))

            let step = 1.0 - 0.75
            let duration = Double(samples.count) / sampleRate
            let blockCount = Int(((duration - blockLength) / (blockLength * step)).rounded(.toNearestOrEven) + 1)
            var powers: [Double] = []
            for block in 0 ..< max(blockCount, 0) {
                let lower = Int(blockLength * (Double(block) * step) * sampleRate)
                let upper = min(Int(blockLength * (Double(block) * step + 1) * sampleRate), weighted.count)
                var sum = 0.0
                if lower < upper {
                    weighted.withUnsafeBufferPointer { buffer in
                        vDSP_svesqD(buffer.baseAddress! + lower, 1, &sum, vDSP_Length(upper - lower))
                    }
                }
                powers.append(sum / (blockLength * sampleRate))
            }
            func loudness(_ power: Double) -> Double { Self.loudness(ofMeanSquare: power) }
            func mean(_ values: [Double]) -> Double { values.reduce(0, +) / Double(values.count) }
            // The absolute gate at -70 LUFS, and then the gate 10 LU under the loudness of what passed it.
            let absolute = powers.filter { loudness($0) >= -70 }
            guard !absolute.isEmpty else { return -.infinity }
            let relative = loudness(mean(absolute)) - 10
            let gated = powers.filter { loudness($0) > relative && loudness($0) > -70 }
            guard !gated.isEmpty else { return -.infinity }
            return loudness(mean(gated))
        }
    }
#endif
