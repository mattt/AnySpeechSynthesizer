#if MLX
    import AVFAudio
    import Foundation
    import MLX
    import Testing

    @testable import AnySpeechSynthesizer

    /// Measures the speed and the memory of Caramel-2 on this Mac, and prints the values.
    ///
    /// The suite runs with `ENABLE_CARAMEL_TESTS=1` and `CARAMEL_MEASURE=1`, when the model's files are installed.
    /// Run it in a release build, because a debug build compiles MLX without optimization:
    ///
    /// ```sh
    /// ENABLE_CARAMEL_TESTS=1 CARAMEL_MEASURE=1 mise run _swift:mlx -- test -c release -Xswiftc -enable-testing \
    ///     --only-use-versions-from-resolved-file --traits MLX --filter CaramelMeasurementTests
    /// ```
    ///
    /// The suite expects only that the model gives audio. The numbers are for a person to read.
    @Suite(
        .serialized,
        .enabled(
            if: shouldRunCaramelTests && CaramelFixture.isInstalled
                && ProcessInfo.processInfo.environment["CARAMEL_MEASURE"] == "1"
        )
    )
    struct CaramelMeasurementTests {
        static let texts = [
            "Wait, hold on, you actually got the apartment?",
            "The quick brown fox jumps over the lazy dog, and the five boxing wizards jump quickly.",
            "I did. I still can't believe it. We move in on the first of next month.",
        ]

        private func seconds(_ duration: Duration) -> Double {
            Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
        }

        private func megabytes(_ bytes: Int) -> String {
            String(format: "%.0f MB", Double(bytes) / 1_048_576)
        }

        /// The time to load the files, and the memory that MLX holds after it.
        @Test func loading() async throws {
            let clock = ContinuousClock()
            let directory = CaramelFixture.installedDirectory
            var start = clock.now
            _ = try CaramelTokenizer(contentsOf: directory.appending(path: CaramelCheckpoint.Path.tokenizer))
            print("measure: tokenizer load \(String(format: "%.2f", seconds(clock.now - start))) s")
            start = clock.now
            let runtime = try await CaramelFixture.installedRuntime()
            print("measure: model load \(String(format: "%.2f", seconds(clock.now - start))) s")
            print(
                "measure: after load, MLX active \(megabytes(Memory.activeMemory)), "
                    + "peak \(megabytes(Memory.peakMemory)), cache \(megabytes(Memory.cacheMemory))"
            )
            _ = runtime
        }

        /// The time of each stage of a run: the prefill, the patches, and the vocoder.
        @Test(arguments: [7, 16])
        @CaramelDevice func stages(steps: Int) async throws {
            let clock = ContinuousClock()
            let runtime = try await CaramelFixture.installedRuntime()
            for round in 0 ..< 2 {
                var start = clock.now
                let tokens = try runtime.tokens(for: Self.texts[1], tone: "", readsPauseTags: false)
                var generation = try runtime.makeGeneration(
                    tokens: tokens,
                    voice: "caramel-2-female",
                    seed: 697,
                    stepCount: steps
                )
                let prefill = seconds(clock.now - start)
                var patchTimes: [Double] = []
                var vocoderTimes: [Double] = []
                var state: CaramelVocoder.StreamState? = CaramelVocoder.StreamState()
                var pair: [MLXArray] = []
                while true {
                    start = clock.now
                    let patch = runtime.nextPatch(of: &generation)
                    if let patch {
                        patchTimes.append(seconds(clock.now - start))
                        pair.append(patch)
                    }
                    if pair.count == 2 || (patch == nil && !pair.isEmpty) {
                        start = clock.now
                        _ = runtime.vocoder.decode(concatenated(pair, axis: 1), state: &state)
                        vocoderTimes.append(seconds(clock.now - start))
                        pair = []
                    }
                    if patch == nil { break }
                }
                func summary(_ times: [Double]) -> String {
                    let sorted = times.sorted()
                    return String(
                        format: "median %.3f s, first %.3f s, worst %.3f s, sum %.2f s",
                        sorted[sorted.count / 2],
                        times[0],
                        sorted[sorted.count - 1],
                        times.reduce(0, +)
                    )
                }
                print(
                    "measure: \(steps) steps, round \(round): prefill \(String(format: "%.3f", prefill)) s; "
                        + "\(patchTimes.count) patches (160 ms of audio each): \(summary(patchTimes)); "
                        + "\(vocoderTimes.count) vocoder calls (320 ms each): \(summary(vocoderTimes))"
                )
            }
        }

        /// The memory of MLX and the time to decode a long take: in pieces, as the executor decodes it,
        /// and in one call, as the original does.
        ///
        /// The take has the latent frames of a real run, repeated to 320 patches, which are 51.2 seconds of audio.
        @Test @CaramelDevice func longTakeDecoding() async throws {
            let clock = ContinuousClock()
            let runtime = try await CaramelFixture.installedRuntime()
            let tokens = try runtime.tokens(for: Self.texts[1], tone: "", readsPauseTags: false)
            var generation = try runtime.makeGeneration(
                tokens: tokens,
                voice: "caramel-2-female",
                seed: 697,
                stepCount: 7
            )
            var patches: [MLXArray] = []
            while let patch = runtime.nextPatch(of: &generation) { patches.append(patch) }
            let patchCount = 320
            let run = concatenated(patches, axis: 1)
            let repeats = (patchCount + patches.count - 1) / patches.count
            let frames = concatenated([MLXArray](repeating: run, count: repeats), axis: 1)[
                0...,
                ..<(patchCount * runtime.configuration.patchSize),
                0...
            ]
            eval(frames)
            var start = clock.now
            var pieces: [Float] = []
            for patchesPerPiece in [2, 4, 8, 16, 32] {
                runtime.releaseBuffers()
                Memory.peakMemory = 0
                start = clock.now
                let samples = runtime.vocoder.decode(
                    frames,
                    framesPerPiece: patchesPerPiece * runtime.configuration.patchSize
                ) { _ in }
                // The test compares the samples of the executor's number of patches.
                if patchesPerPiece == CaramelSpeechExecutor.patchesPerDecodedPiece { pieces = samples }
                print(
                    "measure: \(patchCount) patches in pieces of \(patchesPerPiece): "
                        + "\(String(format: "%.2f", seconds(clock.now - start))) s, "
                        + "MLX peak \(megabytes(Memory.peakMemory))"
                )
            }

            runtime.releaseBuffers()
            Memory.peakMemory = 0
            start = clock.now
            var none: CaramelVocoder.StreamState?
            let whole = runtime.vocoder.decode(frames, state: &none)
            print(
                "measure: \(patchCount) patches in one call: "
                    + "\(String(format: "%.2f", seconds(clock.now - start))) s, MLX peak \(megabytes(Memory.peakMemory))"
            )
            #expect(pieces.count == whole.count)
            let difference = zip(pieces, whole).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            print("measure: the greatest difference of a sample is \(difference)")
            #expect(difference <= 1e-4)
        }

        /// Writes the speech of each line of a text file, for a recognizer to transcribe.
        ///
        /// `CARAMEL_AUDIO_TEXTS` names the file, and `CARAMEL_AUDIO_DIR` the directory for the WAV files.
        /// The files are those of a stream with 7 steps, and of a file with 16 steps and one take or four takes.
        /// `CARAMEL_AUDIO_VOICE` names one voice, for a run that writes the files of that voice only.
        @Test(.enabled(if: ProcessInfo.processInfo.environment["CARAMEL_AUDIO_DIR"] != nil))
        func writesAudio() async throws {
            let environment = ProcessInfo.processInfo.environment
            let directory = URL(fileURLWithPath: try #require(environment["CARAMEL_AUDIO_DIR"]))
            let texts = try String(contentsOfFile: try #require(environment["CARAMEL_AUDIO_TEXTS"]), encoding: .utf8)
                .split(separator: "\n").map(String.init)
            let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
            let clock = ContinuousClock()
            let voices = environment["CARAMEL_AUDIO_VOICE"].map { [$0] } ?? ["caramel-2-female", "caramel-2-male"]
            for voice in voices {
                let voiceValue = SpeechSynthesizer.Voice(id: voice)
                for takes in [0, 1, 4] {
                    var time = Duration.zero
                    var frameCount = 0
                    for (index, text) in texts.enumerated() {
                        let kind = takes == 0 ? "stream-7" : "file-16-takes-\(takes)"
                        let file = directory.appending(path: String(format: "%@-%@-%02d.wav", voice, kind, index))
                        let start = clock.now
                        var samples: [Float] = []
                        if takes == 0 {
                            for try await audio in synthesizer.streamSynthesis(of: SpeechText(text), voice: voiceValue)
                            {
                                samples += audio.samples.channels[0]
                            }
                        } else {
                            var options = SynthesisOptions()
                            options[custom: CaramelSpeechSynthesisModel.self] = .init(takes: takes)
                            samples =
                                try await synthesizer.synthesize(SpeechText(text), voice: voiceValue, options: options)
                                .samples.channels[0]
                        }
                        time += clock.now - start
                        frameCount += samples.count
                        let buffer = try SynthesizedAudio(
                            samples: AudioSamples(samples, sampleRate: 48_000),
                            framePosition: 0
                        ).makeBuffer()
                        let settings: [String: Any] = [
                            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48_000.0,
                            AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false,
                        ]
                        try AVAudioFile(
                            forWriting: file,
                            settings: settings,
                            commonFormat: .pcmFormatFloat32,
                            interleaved: false
                        ).write(from: buffer)
                    }
                    let audioSeconds = Double(frameCount) / 48_000
                    print(
                        "measure: \(voice) \(takes == 0 ? "stream with 7 steps" : "file with 16 steps and \(takes) takes"): "
                            + "\(String(format: "%.1f", audioSeconds)) s of audio in "
                            + "\(String(format: "%.1f", seconds(time))) s, "
                            + "real-time factor \(String(format: "%.2f", seconds(time) / audioSeconds))"
                    )
                }
            }
        }

        /// The texts of the level measurement: one to three sentences, as the model card asks, of several kinds.
        static let levelTexts = [
            "Wait, hold on, you actually got the apartment?",
            "The quick brown fox jumps over the lazy dog, and the five boxing wizards jump quickly.",
            "I did. I still can't believe it. We move in on the first of next month.",
            "Please put the kettle on, and tell me about your day.",
            "No. Absolutely not. We are not doing that again.",
            "The train to the coast leaves at a quarter past nine, so we should be at the station by nine.",
        ]

        /// The level of a stream at the vocoder's own level, with a fixed gain, and with the automatic gain,
        /// each with the limiter.
        ///
        /// The streams are those of the public interface with 7 steps: each text with both voices and the six tones.
        /// For each stream, the test prints the loudness, the level, and the peak of the vocoder's audio,
        /// the gain that brings that audio to the loudness of a mastered file, the values of the same audio
        /// after the mastering of a file, and the values after the fixed gain and after the automatic gain.
        /// Then it prints the spread of the loudness between the streams in each case,
        /// how fast the automatic gain moved, and how much the limiter did.
        /// Last, it prints the loudness for several fixed gains and release times of the limiter.
        ///
        /// `CARAMEL_LEVEL_TEXTS` sets the number of texts, for a short run.
        /// `CARAMEL_LEVEL_DIR` names a directory that keeps the vocoder's samples of each stream,
        /// so that a second run measures other gains without the model.
        @Test func streamLevels() async throws {
            func decibels(_ value: Double) -> Double { 20 * log10(max(value, 1e-9)) }
            func level(_ samples: [Float]) -> (loudness: Double, rms: Double, peak: Double) {
                let values = samples.map(Double.init)
                let meanSquare = values.reduce(0) { $0 + $1 * $1 } / Double(max(values.count, 1))
                return (
                    CaramelSignal.integratedLoudness(values, sampleRate: 48_000),
                    decibels(meanSquare.squareRoot()),
                    decibels(values.reduce(0) { max($0, abs($1)) })
                )
            }
            func format(_ value: Double) -> String { String(format: "%6.1f", value) }
            func summary(_ values: [Double]) -> String {
                let sorted = values.sorted()
                let mean = values.reduce(0, +) / Double(values.count)
                let deviation = (values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(values.count))
                    .squareRoot()
                return "mean \(format(mean)), median \(format(CaramelSignal.median(values))), "
                    + "least \(format(sorted[0])), greatest \(format(sorted[sorted.count - 1])), "
                    + "range \(format(sorted[sorted.count - 1] - sorted[0])), "
                    + "standard deviation \(String(format: "%.2f", deviation)), "
                    + "from the 5th to the 95th percentile \(format(CaramelSignal.percentile(values, 5))) to "
                    + "\(format(CaramelSignal.percentile(values, 95)))"
            }

            let environment = ProcessInfo.processInfo.environment
            let count = environment["CARAMEL_LEVEL_TEXTS"].flatMap(Int.init)
            let texts = Array(Self.levelTexts.prefix(count ?? Self.levelTexts.count))
            let directory = environment["CARAMEL_LEVEL_DIR"].map { URL(fileURLWithPath: $0) }
            if let directory {
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            }
            let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
            struct Stream {
                var voice: String
                var tone: String
                var samples: [Float]
                var loudness: Double
                var gainToTarget: Double
                var masteredLevel: Double
                var fixedLoudness: Double
                var automaticLoudness: Double
            }
            var streams: [Stream] = []
            for voice in ["caramel-2-female", "caramel-2-male"] {
                for tone in CaramelSpeechSynthesisModel.Tone.allCases {
                    for (index, text) in texts.enumerated() {
                        func samples(masters: Bool?) async throws -> [Float] {
                            var options = SynthesisOptions()
                            options[custom: CaramelSpeechSynthesisModel.self] = .init(
                                tone: tone,
                                mastersLoudness: masters
                            )
                            var samples: [Float] = []
                            let stream = synthesizer.streamSynthesis(
                                of: SpeechText(text),
                                voice: SpeechSynthesizer.Voice(id: voice),
                                options: options
                            )
                            for try await audio in stream { samples += audio.samples.channels[0] }
                            return samples
                        }
                        let file = directory?.appending(path: "\(voice)-\(tone.name)-\(index).f32")
                        let plain: [Float]
                        if let file, let data = try? Data(contentsOf: file) {
                            plain = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                        } else {
                            plain = try await samples(masters: false)
                            try file.map { try plain.withUnsafeBytes { Data($0) }.write(to: $0) }
                            // The stream of the public interface has the package's gain.
                            if index == 0 {
                                var gained = CaramelStreamLevel(sampleRate: 48_000)
                                let stream = try await samples(masters: nil)
                                #expect(CaramelRuntime.relativeDifference(stream, gained.apply(to: plain)) <= 1e-3)
                            }
                        }
                        #expect(!plain.isEmpty)
                        let before = level(plain)
                        let mastered = level(CaramelMastering.master(plain, sampleRate: 48_000).samples)
                        var fixedGain = CaramelStreamLevel(sampleRate: 48_000, isAutomatic: false)
                        let fixed = level(fixedGain.apply(to: plain))
                        var gained = CaramelStreamLevel(sampleRate: 48_000)
                        let after = level(gained.apply(to: plain))
                        print(
                            "measure: level \(voice) \(tone.name) text \(index): "
                                + "vocoder \(format(before.loudness)) LUFS, \(format(before.rms)) dBFS RMS, "
                                + "peak \(format(before.peak)) dBFS; "
                                + "gain to -16 LUFS \(format(CaramelMastering.targetLoudness - before.loudness)) dB; "
                                + "mastered \(format(mastered.loudness)) LUFS, \(format(mastered.rms)) dBFS RMS; "
                                + "with the fixed gain \(format(fixed.loudness)) LUFS; "
                                + "with the automatic gain \(format(after.loudness)) LUFS, "
                                + "\(format(after.rms)) dBFS RMS, peak \(format(after.peak)) dBFS, "
                                + "gain at the end \(format(gained.currentGainInDecibels)) dB"
                        )
                        streams.append(
                            Stream(
                                voice: voice,
                                tone: tone.name,
                                samples: plain,
                                loudness: before.loudness,
                                gainToTarget: CaramelMastering.targetLoudness - before.loudness,
                                masteredLevel: mastered.rms,
                                fixedLoudness: fixed.loudness,
                                automaticLoudness: after.loudness
                            )
                        )
                    }
                }
            }

            func group(_ name: String, _ streams: [Stream]) {
                print(
                    "measure: \(name), \(streams.count) streams at the vocoder's level, "
                        + "LUFS: \(summary(streams.map(\.loudness)))"
                )
            }
            group("all", streams)
            print("measure: gain to -16 LUFS, dB: \(summary(streams.map(\.gainToTarget)))")
            print("measure: level after the mastering of a file, dBFS RMS: \(summary(streams.map(\.masteredLevel)))")
            for voice in Set(streams.map(\.voice)).sorted() { group(voice, streams.filter { $0.voice == voice }) }
            for tone in CaramelSpeechSynthesisModel.Tone.allCases.map(\.name) {
                group(tone, streams.filter { $0.tone == tone })
            }
            // A sample that the limiter lowered by more than 1 dB has less than this part of its value.
            let oneDecibel = Float(pow(10, -1.0 / 20))

            // The spread between the streams, each of which is one run, and what the automatic gain did.
            print("measure: spread at the vocoder's level, LUFS: \(summary(streams.map(\.loudness)))")
            print("measure: spread with the fixed gain, LUFS: \(summary(streams.map(\.fixedLoudness)))")
            print("measure: spread with the automatic gain, LUFS: \(summary(streams.map(\.automaticLoudness)))")
            for isAutomatic in [false, true] {
                // The gain before each block of 5 ms, in decibels.
                let block = 240
                var (lowered, total) = (0, 0)
                var (greatestInOneSecond, greatestRate) = (0.0, 0.0)
                var ends: [Double] = []
                var travels: [Double] = []
                for stream in streams {
                    var gained = CaramelStreamLevel(sampleRate: 48_000, isAutomatic: isAutomatic)
                    var gain = CaramelAutomaticGain(sampleRate: 48_000, startingGain: CaramelStreamLevel.gainInDecibels)
                    var gains: [Double] = []
                    let output = gained.apply(to: stream.samples)
                    for (index, (input, output)) in zip(stream.samples, output).enumerated() {
                        if index.isMultiple(of: block) { gains.append(gain.gainInDecibels) }
                        let factor = isAutomatic ? gain.next(input) : gained.gain
                        if input != 0, abs(output) < abs(input * factor) * oneDecibel { lowered += 1 }
                    }
                    total += output.count
                    guard isAutomatic else { continue }
                    let second = 48_000 / block
                    for index in gains.indices.dropLast() {
                        greatestRate = max(greatestRate, abs(gains[index + 1] - gains[index]) / 0.005)
                        if index + second < gains.count {
                            greatestInOneSecond = max(greatestInOneSecond, abs(gains[index + second] - gains[index]))
                        }
                    }
                    ends.append(gains[gains.count - 1])
                    // The way of the gain that is more than the way from its start to its end:
                    // a gain that goes up and comes down again has a long way.
                    let way = zip(gains, gains.dropFirst()).reduce(0) { $0 + abs($1.1 - $1.0) }
                    travels.append(way - abs(gains[gains.count - 1] - gains[0]))
                }
                print(
                    "measure: with the \(isAutomatic ? "automatic" : "fixed") gain, the limiter lowered "
                        + "\(String(format: "%.2f%%", 100 * Double(lowered) / Double(total))) of the samples "
                        + "by more than 1 dB"
                )
                if isAutomatic {
                    print(
                        "measure: automatic gain: greatest change in one second \(format(greatestInOneSecond)) dB, "
                            + "greatest rate \(format(greatestRate)) dB/s; gain at the end of a stream, dB: "
                            + "\(summary(ends)); way of the gain beyond its net change, dB: \(summary(travels))"
                    )
                }
            }
            for release in [0.03, 0.05, 0.1] {
                for gain in [7.0, 8.0, 9.0, 10.0, 11.5] {
                    var loudness: [Double] = []
                    var rms: [Double] = []
                    // The samples that the limiter lowered by more than 1 dB, those that it put at the ceiling,
                    // which have another shape than the vocoder's, and all samples.
                    var (lowered, shaped, total) = (0, 0, 0)
                    var least: Float = 1
                    for stream in streams {
                        var gained = CaramelStreamLevel(
                            sampleRate: 48_000,
                            gainInDecibels: gain,
                            isAutomatic: false,
                            releaseTime: release
                        )
                        let output = gained.apply(to: stream.samples)
                        let after = level(output)
                        loudness.append(after.loudness)
                        rms.append(after.rms)
                        for (input, output) in zip(stream.samples, output) where input != 0 {
                            let part = abs(output) / abs(input * gained.gain)
                            if part < oneDecibel { lowered += 1 }
                            least = min(least, part)
                            if part < 0.999, abs(output) >= 0.9999 * CaramelStreamLevel.ceiling { shaped += 1 }
                        }
                        total += output.count
                    }
                    func percent(_ count: Int) -> String {
                        String(format: "%.2f%%", 100 * Double(count) / Double(total))
                    }
                    print(
                        "measure: fixed gain \(format(gain)) dB, release \(Int(release * 1000)) ms: "
                            + "LUFS \(summary(loudness)); dBFS RMS \(summary(rms)); "
                            + "the limiter lowered \(percent(lowered)) of the samples by more than 1 dB, "
                            + "put \(percent(shaped)) at the ceiling, and lowered one by "
                            + "\(format(-decibels(Double(least)))) dB"
                    )
                }
            }
        }

        /// The time of a file or one value, with one take and with four, and the memory of MLX.
        @Test(arguments: [1, 4])
        func whole(takes: Int) async throws {
            let clock = ContinuousClock()
            var options = SynthesisOptions()
            options[custom: CaramelSpeechSynthesisModel.self] = .init(takes: takes)
            let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
            Memory.peakMemory = 0
            for (index, text) in ([Self.texts[0]] + Self.texts).enumerated() {
                let start = clock.now
                let audio = try await synthesizer.synthesize(SpeechText(text), options: options)
                let total = seconds(clock.now - start)
                let audioSeconds = Double(audio.samples.frameCount) / 48_000
                print(
                    "measure: \(takes) takes, \(index == 0 ? "first value" : "value \(index)"): "
                        + "\(String(format: "%.2f", audioSeconds)) s of audio in \(String(format: "%.2f", total)) s, "
                        + "real-time factor \(String(format: "%.2f", total / audioSeconds))"
                )
            }
            print(
                "measure: \(takes) takes, MLX active \(megabytes(Memory.activeMemory)), "
                    + "peak \(megabytes(Memory.peakMemory)), cache \(megabytes(Memory.cacheMemory))"
            )
        }

        /// The time to the first piece of audio and the speed of a stream, for each number of steps.
        @Test(arguments: [7, 16])
        func streaming(steps: Int) async throws {
            let clock = ContinuousClock()
            var options = SynthesisOptions()
            options[custom: CaramelSpeechSynthesisModel.self] = .init(steps: steps)
            let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
            // The first stream of a process also loads the files and compiles the steps.
            for (index, text) in ([Self.texts[0]] + Self.texts).enumerated() {
                let start = clock.now
                var first: Duration?
                var frameCount = 0
                var slowestGap = Duration.zero
                var last = start
                for try await audio in synthesizer.streamSynthesis(of: SpeechText(text), options: options) {
                    let now = clock.now
                    if first == nil { first = now - start } else { slowestGap = max(slowestGap, now - last) }
                    last = now
                    frameCount += audio.samples.frameCount
                }
                let total = seconds(clock.now - start)
                let audioSeconds = Double(frameCount) / 48_000
                #expect(frameCount > 0)
                print(
                    "measure: \(steps) steps, \(index == 0 ? "first stream" : "stream \(index)"): "
                        + "first audio \(String(format: "%.3f", seconds(first ?? .zero))) s, "
                        + "\(String(format: "%.2f", audioSeconds)) s of audio in \(String(format: "%.2f", total)) s, "
                        + "real-time factor \(String(format: "%.2f", total / audioSeconds)), "
                        + "longest wait between pieces \(String(format: "%.3f", seconds(slowestGap))) s"
                )
            }
            print(
                "measure: \(steps) steps, MLX active \(megabytes(Memory.activeMemory)), "
                    + "peak \(megabytes(Memory.peakMemory)), cache \(megabytes(Memory.cacheMemory))"
            )
        }
    }
#endif
