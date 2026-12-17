// This file is adapted from Caramel-2 (https://huggingface.co/naklecha/caramel-2,
// revision c9d3330b16626cbbf49339387c67386326aed792),
// Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), licensed under the Apache License, Version 2.0.
// It ports `_guidance_schedule` and the schedule `cosine125_180` in `caramel.py`.
// The schedule follows `src/voxcpm/modules/locdit/unified_cfm.py` in VoxCPM (https://github.com/OpenBMB/VoxCPM),
// Copyright OpenBMB, licensed under the Apache License, Version 2.0.
// This file was changed from the original:
// the code is rewritten in Swift, and only the default schedule of the guidance is ported.
// See the NOTICE file.

#if MLX
    import Foundation

    /// The times and the guidance weights of the flow's Euler steps.
    ///
    /// The times go from 1 to 0 with a cosine warp.
    /// The first steps make no update, and the weight of the guidance rises on a cosine curve over the others.
    struct CaramelSchedule: Equatable {
        /// The time at the start of each step, and 0 at the end: one more value than steps.
        let times: [Float]
        /// The weight of the guidance for each step. The steps that make no update have a weight of 0.
        let weights: [Float]
        /// The number of first steps that make no update.
        let skippedSteps: Int

        /// The lowest and the highest weight of the guidance, from the schedule `cosine125_180`.
        static let weightRange: ClosedRange<Double> = 1.25 ... 1.80

        /// The number of steps.
        var stepCount: Int { times.count - 1 }

        /// The length of each step in time.
        var timeSteps: [Float] { zip(times, times.dropFirst()).map { $0 - $1 } }

        /// Makes the schedule for a number of steps, in the arithmetic of NumPy's float32 as the original computes it.
        init(stepCount: Int) {
            precondition(stepCount >= 1, "A schedule needs a step.")
            let quarterTurn = Float(Double.pi / 2)
            times = (0 ... stepCount).map { index in
                // NumPy's `linspace` computes in float64, ends at the exact stop, and then converts.
                let linear = index == stepCount ? Float(0) : Float(1.0 + Double(index) * (-1.0 / Double(stepCount)))
                return linear + (cosf(quarterTurn * linear) - 1 + linear)
            }
            let skipped = max(1, Int(Double(stepCount + 1) * 0.04))
            let rising = max(0, stepCount - skipped)
            var weights = [Float](repeating: 0, count: skipped)
            for index in 0 ..< rising {
                let position = Double(index) / Double(max(1, rising - 1))
                let curve = (1.0 - cos(Double.pi * position)) / 2.0
                let (low, high) = (Self.weightRange.lowerBound, Self.weightRange.upperBound)
                weights.append(Float(low + (high - low) * curve))
            }
            self.weights = weights
            skippedSteps = skipped
        }
    }
#endif
