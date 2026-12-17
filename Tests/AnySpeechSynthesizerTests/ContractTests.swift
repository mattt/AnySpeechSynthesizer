import AVFoundation
import Foundation
import Synchronization
import Testing

@testable import AnySpeechSynthesizer

/// Tests of what the synthesizer does with any model. They use a model that returns a tone.
@Suite(.timeLimit(.minutes(1)))
struct ContractTests {
    @Test func streamKeepsTheModelsAudioAndCountsFrames() async throws {
        let model = FakeModel(pieceCount: 3, pieceLength: 1_000, sampleRate: 24_000)
        let pieces = try await TestAudio.collect(SpeechSynthesizer(model: model).streamSynthesis(of: "Hello."))

        #expect(pieces.map(\.framePosition) == [0, 1_000, 2_000])
        #expect(pieces.flatMap { $0.samples.channels[0] } == model.samples)
        for piece in pieces {
            #expect(piece.samples.sampleRate == 24_000)
            #expect(piece.samples.channelCount == 1)
        }
        #expect(pieces[0].duration == 1_000.0 / 24_000.0)
    }

    @Test func oneValueHoldsAllOfTheSpeech() async throws {
        let model = FakeModel()
        let audio = try await SpeechSynthesizer(model: model).synthesize("Hello.")
        #expect(audio.framePosition == 0)
        #expect(audio.samples.channels == [model.samples])
    }

    @Test func aFileAndOneValueAskForTheWholeAndAStreamDoesNot() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let model = FakeModel()
        let synthesizer = SpeechSynthesizer(model: model)

        _ = try await TestAudio.collect(synthesizer.streamSynthesis(of: "Hello."))
        _ = try await synthesizer.synthesize("Hello.")
        try await synthesizer.synthesize("Hello.", to: scratch.file("hello.wav"))

        #expect(model.log.requests.map(\.delivery) == [.incremental, .whole, .whole])
    }

    @Test func theRequestCarriesTheTextTheVoiceAndTheOptions() async throws {
        var options = SynthesisOptions(volume: 0.5, language: Locale.Language(identifier: "en-GB"))
        options[custom: FakeModel.self] = .init(tone: "warm")
        let voice = SpeechSynthesizer.Voice(id: "two")

        var accepting = FakeModel()
        accepting.capabilities.markup = [.plain, .ssml]
        _ = try await SpeechSynthesizer(model: accepting)
            .synthesize(.ssml("<speak>Hi</speak>"), voice: voice, options: options)
        let request = try #require(accepting.log.requests.first)
        #expect(request.text == SpeechText("<speak>Hi</speak>", markup: .ssml))
        #expect(request.voice == voice)
        #expect(request.options == options)
        #expect(request.options[custom: FakeModel.self]?.tone == "warm")
    }

    @Test func volumeIsAGainOnEverySample() async throws {
        let model = FakeModel()
        let audio = try await SpeechSynthesizer(model: model)
            .synthesize("Hello.", options: SynthesisOptions(volume: 0.25))
        #expect(audio.samples.channels[0] == model.samples.map { $0 * 0.25 })
    }

    @Test func sampleRateOptionResamplesTheAudio() async throws {
        let model = FakeModel(pieceCount: 4, pieceLength: 6_000, sampleRate: 24_000)
        let pieces = try await TestAudio.collect(
            SpeechSynthesizer(model: model).streamSynthesis(of: "Hello.", options: SynthesisOptions(sampleRate: 48_000))
        )
        let samples = pieces.flatMap { $0.samples.channels[0] }

        #expect(pieces.allSatisfy { $0.samples.sampleRate == 48_000 })
        // One second of input is one second of output.
        #expect(abs(samples.count - 48_000) <= 2)
        // The tone keeps its level; this is not a check of the resampler's quality.
        #expect(abs(TestAudio.level(samples) - TestAudio.level(model.samples)) < 0.01)
        // The positions are consecutive in the output's frames.
        var position: AVAudioFramePosition = 0
        for piece in pieces {
            #expect(piece.framePosition == position)
            position += AVAudioFramePosition(piece.samples.frameCount)
        }
    }

    // MARK: - Errors

    @Test(arguments: ["", "  \n\t "])
    func emptyTextIsAnErrorBeforeTheModelWorks(text: String) async throws {
        let model = FakeModel()
        await expectError(.invalidText) {
            _ = try await SpeechSynthesizer(model: model).synthesize(text)
        }
        await expectError(.invalidText) {
            _ = try await TestAudio.collect(SpeechSynthesizer(model: model).streamSynthesis(of: text))
        }
        #expect(model.log.requests.isEmpty)
    }

    @Test func unsupportedMarkupIsAnError() async throws {
        let model = FakeModel()
        await expectError(.unsupportedMarkup) {
            _ = try await SpeechSynthesizer(model: model).synthesize(.ssml("<speak>Hello.</speak>"))
        }
        await expectError(.unsupportedMarkup) {
            let text = SpeechText("Hello <p:500> there.", markup: SpeechText.Markup(rawValue: "caramel"))
            _ = try await SpeechSynthesizer(model: model).synthesize(text)
        }
        #expect(model.log.requests.isEmpty)
    }

    @Test func unknownVoiceIsTheModelsError() async throws {
        await expectError(.voiceNotFound) {
            _ = try await SpeechSynthesizer(model: FakeModel())
                .synthesize("Hello.", voice: SpeechSynthesizer.Voice(id: "three"))
        }
    }

    @Test func optionsThatTheModelCannotApplyAreIgnored() async throws {
        // The model does not change the rate or the pitch, and it has no custom options of the system model.
        let model = FakeModel()
        #expect(!model.capabilities.adjustsRate && !model.capabilities.adjustsPitch)
        var options = SynthesisOptions(rate: 1.5, pitch: 0.8)
        options[custom: SystemSpeechSynthesisModel.self] = .init(rate: 0.9)
        let audio = try await SpeechSynthesizer(model: model).synthesize("Hello.", options: options)
        #expect(audio.samples.channels == [model.samples])
        // The model gets the options as they are, so a model that applies a part of them can.
        #expect(model.log.requests.map(\.options) == [options])
        #expect(!SynthesisOptions.unsupportedOptionsAreErrors)
    }

    @Test func valuesOutOfRangeAreErrorsForEveryModel() async throws {
        let model = FakeModel()
        let synthesizer = SpeechSynthesizer(model: model)
        let refused = [
            SynthesisOptions(rate: 0),
            SynthesisOptions(rate: -1),
            SynthesisOptions(rate: .nan),
            SynthesisOptions(pitch: 0),
            SynthesisOptions(pitch: .infinity),
            SynthesisOptions(volume: 1.5),
            SynthesisOptions(volume: -0.1),
            SynthesisOptions(sampleRate: 0),
            SynthesisOptions(sampleRate: .infinity),
        ]
        for options in refused {
            await expectError(.unsupportedConfiguration) {
                _ = try await synthesizer.synthesize("Hello.", options: options)
            }
        }
        #expect(model.log.requests.isEmpty)

        var adjusting = FakeModel()
        adjusting.capabilities = SpeechSynthesisCapabilities(adjustsRate: true, adjustsPitch: true)
        _ = try await SpeechSynthesizer(model: adjusting)
            .synthesize("Hello.", options: SynthesisOptions(rate: 1.5, pitch: 0.8))
        await expectError(.unsupportedConfiguration) {
            _ = try await SpeechSynthesizer(model: adjusting).synthesize("Hello.", options: SynthesisOptions(rate: 0))
        }
    }

    @Test(arguments: [false, true], [24_000.0, 48_000.0, 16_000.0])
    func allTheAudioFromBeforeAModelsErrorArrives(markers: Bool, sampleRate: Double) async throws {
        var model = FakeModel()
        model.failure = FakeEngineError(code: 42)
        if markers { model.markers = [[SpeechSynthesisWordMarker(textRange: 0 ..< 5, time: 0.1)]] }
        let stream = SpeechSynthesizer(model: model)
            .streamSynthesis(of: "Hello.", options: SynthesisOptions(sampleRate: sampleRate))
        var iterator = stream.makeAsyncIterator()
        var frameCount = 0
        var positions: [AVAudioFramePosition]?
        await #expect(throws: FakeEngineError(code: 42)) {
            while let piece = try await iterator.next() {
                frameCount += piece.samples.frameCount
                if let new = piece.wordMarkers { positions = (positions ?? []) + new.map(\.framePosition) }
            }
        }
        // The model returned 3,000 frames at 24 kHz before its error.
        #expect(frameCount == Int(0.125 * sampleRate))
        #expect(positions == (markers ? [AVAudioFramePosition(0.1 * sampleRate)] : nil))
        #expect(try await iterator.next() == nil)
    }

    @Test func aModelsOwnErrorArrivesUnchanged() async throws {
        var model = FakeModel()
        model.failure = FakeEngineError(code: 42)
        await #expect(throws: FakeEngineError(code: 42)) {
            _ = try await SpeechSynthesizer(model: model).synthesize("Hello.")
        }
        // An error is the end of a stream.
        var iterator = SpeechSynthesizer(model: model).streamSynthesis(of: "Hello.").makeAsyncIterator()
        var count = 0
        do {
            while try await iterator.next() != nil { count += 1 }
            Issue.record("The stream ended without an error.")
        } catch {
            #expect(error is FakeEngineError)
        }
        #expect(count == 3)
        #expect(try await iterator.next() == nil)
    }

    @Test func noAudioIsAnError() async throws {
        var model = FakeModel()
        model.pieces = [AudioSamples([], sampleRate: 24_000)]
        await expectError(.invalidResult) {
            _ = try await SpeechSynthesizer(model: model).synthesize("Hello.")
        }
        model.pieces = []
        await expectError(.invalidResult) {
            _ = try await TestAudio.collect(SpeechSynthesizer(model: model).streamSynthesis(of: "Hello."))
        }
    }

    @Test func aChangeOfSampleRateDuringOneRunIsResampled() async throws {
        // A system voice can change the rate in one run, when an SSML text names two voices.
        var model = FakeModel(pieceCount: 3, pieceLength: 1_000, sampleRate: 24_000)
        model.pieces.append(AudioSamples(TestAudio.tone(frameCount: 4_800, sampleRate: 48_000), sampleRate: 48_000))
        model.pieces.append(AudioSamples(TestAudio.tone(frameCount: 1_000, sampleRate: 24_000), sampleRate: 24_000))
        let synthesizer = SpeechSynthesizer(model: model)

        // Without the option, the audio has the rate of the first piece.
        var pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: "Hello."))
        #expect(pieces.allSatisfy { $0.samples.sampleRate == 24_000 })
        var frameCount = pieces.reduce(0) { $0 + $1.samples.frameCount }
        // 4,800 frames at 48 kHz are 2,400 frames at 24 kHz.
        #expect(abs(frameCount - 6_400) <= 2)
        #expect(pieces.map(\.framePosition) == positions(of: pieces))
        // The pieces at the output's rate are not changed.
        #expect(pieces.prefix(3).flatMap { $0.samples.channels[0] } == Array(model.samples.prefix(3_000)))
        #expect(pieces.last?.samples == model.pieces.last)

        // With the option, every piece has the rate of the option.
        let options = SynthesisOptions(sampleRate: 48_000)
        pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: "Hello.", options: options))
        #expect(pieces.allSatisfy { $0.samples.sampleRate == 48_000 })
        frameCount = pieces.reduce(0) { $0 + $1.samples.frameCount }
        #expect(abs(frameCount - 12_800) <= 4)
        #expect(pieces.map(\.framePosition) == positions(of: pieces))
        #expect(pieces.contains { $0.samples == model.pieces[3] })
    }

    /// Collects the samples of a run of a model, as one channel.
    func output(of model: FakeModel, sampleRate: Double? = nil) async throws -> [Float] {
        let options = SynthesisOptions(sampleRate: sampleRate)
        let pieces = try await TestAudio.collect(
            SpeechSynthesizer(model: model).streamSynthesis(of: "Hello.", options: options)
        )
        #expect(pieces.map(\.framePosition) == positions(of: pieces))
        return pieces.flatMap { $0.samples.channels[0] }
    }

    /// The number of frames at each end of a converted stream that the tests of values do not check.
    ///
    /// A converter assumes silence before the first frame of a stream and after the last,
    /// so the samples at the two ends bend toward zero.
    static let edge = 64

    @Test func aChangeOfSampleRateKeepsAConstantSignalConstant() async throws {
        func constant(_ frameCount: Int, _ sampleRate: Double) -> AudioSamples {
            AudioSamples([Float](repeating: 0.5, count: frameCount), sampleRate: sampleRate)
        }
        var model = FakeModel()

        // The first run is at the output's rate, and the second run is converted.
        model.pieces = [constant(1_000, 24_000), constant(4_800, 48_000)]
        var samples = try await output(of: model)
        #expect(samples.count == 3_400)
        // The first converted samples are at the join. Without the history of the first run, they were 0.36 and 0.54.
        #expect(samples[1_000 ..< 1_008].allSatisfy { abs($0 - 0.5) < 0.01 }, "\(samples[1_000 ..< 1_008])")
        #expect(samples.dropLast(Self.edge).allSatisfy { abs($0 - 0.5) < 0.01 })

        // The first run is converted, and its last samples are at the join.
        model.pieces = [constant(4_800, 48_000), constant(1_000, 24_000)]
        samples = try await output(of: model, sampleRate: 24_000)
        #expect(samples.count == 3_400)
        #expect(samples[2_392 ..< 2_400].allSatisfy { abs($0 - 0.5) < 0.01 }, "\(samples[2_392 ..< 2_400])")
        #expect(samples.dropFirst(Self.edge).allSatisfy { abs($0 - 0.5) < 0.01 })

        // Both runs are converted.
        model.pieces = [constant(2_205, 22_050), constant(2_400, 24_000), constant(2_205, 22_050)]
        samples = try await output(of: model, sampleRate: 16_000)
        #expect(samples.count == 4_800)
        #expect(samples.dropFirst(Self.edge).dropLast(Self.edge).allSatisfy { abs($0 - 0.5) < 0.01 })
    }

    @Test func aChangeOfSampleRateKeepsAToneContinuous() async throws {
        // One tone of 220 Hz in three runs. The second run has a length that is not a whole frame of the output.
        func tone(from start: Double, frameCount: Int, sampleRate: Double) -> AudioSamples {
            let samples = (0 ..< frameCount).map { frame in
                Float(0.5 * sin(2 * Double.pi * 220 * (start + Double(frame) / sampleRate)))
            }
            return AudioSamples(samples, sampleRate: sampleRate)
        }
        func runs(_ parts: [(frameCount: Int, sampleRate: Double)]) -> [AudioSamples] {
            var start = 0.0
            return parts.map { part in
                defer { start += Double(part.frameCount) / part.sampleRate }
                return tone(from: start, frameCount: part.frameCount, sampleRate: part.sampleRate)
            }
        }
        /// The largest difference between the output and the tone at the output's instants.
        func error(of samples: [Float], sampleRate: Double) -> Float {
            let expected = tone(from: 0, frameCount: samples.count, sampleRate: sampleRate).channels[0]
            return zip(samples, expected).dropFirst(Self.edge).dropLast(Self.edge)
                .reduce(0) { max($0, abs($1.0 - $1.1)) }
        }
        var model = FakeModel()

        model.pieces = runs([(1_000, 24_000), (4_801, 48_000), (1_500, 24_000)])
        var samples = try await output(of: model)
        // 1,000 + 2,400.5 + 1,500 frames, to the next whole frame.
        #expect(samples.count == 4_901)
        // The third run starts half a frame after an instant of the output, which is 0.014 for this tone.
        #expect(error(of: samples, sampleRate: 24_000) < 0.03)

        model.pieces = runs([(2_205, 22_050), (2_401, 24_000), (4_410, 22_050)])
        samples = try await output(of: model, sampleRate: 16_000)
        #expect(abs(samples.count - 6_401) <= 1)
        #expect(error(of: samples, sampleRate: 16_000) < 0.03)
    }

    @Test func manyChangesOfSampleRateDoNotChangeTheLength() async throws {
        // Each pair is 1,000 + 2,400.5 frames at 24 kHz. A count for each run alone gave 340,100 frames.
        var model = FakeModel()
        let first = AudioSamples([Float](repeating: 0.5, count: 1_000), sampleRate: 24_000)
        let second = AudioSamples([Float](repeating: 0.5, count: 4_801), sampleRate: 48_000)
        model.pieces = (0 ..< 100).flatMap { _ in [first, second] }
        let samples = try await output(of: model)
        #expect(samples.count == 340_050)
        #expect(samples.dropLast(Self.edge).allSatisfy { abs($0 - 0.5) < 0.01 })
    }

    /// The position that each piece has when the pieces are consecutive.
    func positions(of pieces: [SynthesizedAudio]) -> [AVAudioFramePosition] {
        var position: AVAudioFramePosition = 0
        return pieces.map { piece in
            defer { position += AVAudioFramePosition(piece.samples.frameCount) }
            return position
        }
    }

    @Test func audioThatTheSynthesizerCannotUseIsAnError() async throws {
        var model = FakeModel()
        model.pieces.append(try AudioSamples(channels: [[0.1], [0.2]], sampleRate: 24_000))
        await expectError(.invalidResult) {
            _ = try await SpeechSynthesizer(model: model).synthesize("Hello.")
        }
        for sampleRate in [-1, 0, .nan, .infinity] {
            model.pieces = [AudioSamples([0.1, 0.2], sampleRate: sampleRate)]
            await expectError(.invalidResult) {
                _ = try await SpeechSynthesizer(model: model).synthesize("Hello.")
            }
        }
        model.pieces = [try AudioSamples(channels: [], sampleRate: 24_000)]
        await expectError(.invalidResult) {
            _ = try await SpeechSynthesizer(model: model).synthesize("Hello.")
        }
    }

    // MARK: - Pull and cancellation

    @Test func theSynthesizerAsksForAudioOnlyWhenTheCallerDoes() async throws {
        let model = FakeModel(pieceCount: 10)
        var iterator = SpeechSynthesizer(model: model).streamSynthesis(of: "Hello.").makeAsyncIterator()
        #expect(model.log.requests.isEmpty)

        _ = try await iterator.next()
        _ = try await iterator.next()
        #expect(model.log.nextCalls == 2)
        #expect(model.log.released == 0)
    }

    @Test func leavingAStreamReleasesTheExecutor() async throws {
        let model = FakeModel(pieceCount: 10)
        for try await _ in SpeechSynthesizer(model: model).streamSynthesis(of: "Hello.") {
            break
        }
        #expect(model.log.nextCalls == 1)
        #expect(model.log.released == 1)
    }

    @Test func cancellationThrowsAndReleasesTheExecutor() async throws {
        var model = FakeModel(pieceCount: 1_000)
        model.delay = .milliseconds(20)
        let synthesizer = SpeechSynthesizer(model: model)
        let task = Task { try await synthesizer.synthesize("Hello.") }
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
        #expect(model.log.nextCalls < 100)
        #expect(model.log.released == 1)
    }

    @Test func aCancelledTaskGetsNoAudio() async throws {
        let model = FakeModel()
        let synthesizer = SpeechSynthesizer(model: model)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await synthesizer.synthesize("Hello.")
        }
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
        #expect(model.log.requests.isEmpty)
    }

    // MARK: - Models

    @Test func aModelWithoutAssetsNeedsNoInstallation() async throws {
        let synthesizer = SpeechSynthesizer(model: FakeModel())
        #expect(synthesizer.isAvailable)
        #expect(try await synthesizer.assetInstallationRequest() == nil)
        #expect(synthesizer.model.attribution == nil)
        #expect(try await synthesizer.voices().map(\.id) == ["one", "two"])
        #expect(try await synthesizer.voices().map(\.name) == ["one", "Two"])
    }

    @Test func anInstallationRequestRunsItsOperationOnceForEachCall() async throws {
        let progress = Progress(totalUnitCount: 10)
        let calls = Mutex(0)
        let request = AssetInstallationRequest(progress: progress) {
            calls.withLock { $0 += 1 }
            progress.completedUnitCount = 10
        }
        // Creating the request does not start the installation.
        #expect(calls.withLock { $0 } == 0)
        #expect(request.progress.completedUnitCount == 0)
        try await request.downloadAndInstall()
        #expect(calls.withLock { $0 } == 1)
        #expect(request.progress.completedUnitCount == 10)

        let failing = AssetInstallationRequest(progress: Progress()) { throw FakeEngineError() }
        await #expect(throws: FakeEngineError()) {
            try await failing.downloadAndInstall()
        }
    }

    @Test func aCancelledDownloadIsACancellation() async throws {
        // URLSession reports a cancelled task as a URLError.
        let request = AssetInstallationRequest(progress: Progress()) {
            withUnsafeCurrentTask { $0?.cancel() }
            throw URLError(.cancelled)
        }
        await #expect(throws: CancellationError.self) {
            try await Task { try await request.downloadAndInstall() }.value
        }
        // The same error in a task that is not cancelled is the download's own failure.
        let failing = AssetInstallationRequest(progress: Progress()) { throw URLError(.cancelled) }
        await #expect(throws: URLError.self) {
            try await failing.downloadAndInstall()
        }
    }

    @Test func aModelStatesItsVoicesOnlyWhenItHasAList() async throws {
        struct Unlisted: SpeechSynthesisModel {
            func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
                try await FakeModel().makeExecutor(for: request)
            }
        }
        #expect(try await SpeechSynthesizer(model: Unlisted()).voices().isEmpty)
    }

    @Test func aRequestChecksItselfForAModelsCapabilities() throws {
        let plain = SpeechSynthesisCapabilities()
        try SpeechSynthesisRequest(text: SpeechText("Hello.")).validate(for: plain)
        #expect(throws: SpeechSynthesisError.self) {
            try SpeechSynthesisRequest(text: SpeechText(" ")).validate(for: plain)
        }
        #expect(throws: SpeechSynthesisError.self) {
            try SpeechSynthesisRequest(text: .ssml("<speak>Hello.</speak>")).validate(for: plain)
        }
        try SpeechSynthesisRequest(text: SpeechText("Hello."), options: SynthesisOptions(rate: 2)).validate(for: plain)
        #expect(throws: SpeechSynthesisError.self) {
            try SpeechSynthesisRequest(text: SpeechText("Hello."), options: SynthesisOptions(rate: 0)).validate(
                for: plain
            )
        }
    }
}

/// Tests of the value types.
struct ValueTests {
    @Test func customOptionsBelongToOneTypeOfModel() {
        var options = SynthesisOptions(rate: 1.2)
        #expect(options[custom: FakeModel.self] == nil)
        options[custom: FakeModel.self] = .init(tone: "warm")
        options[custom: SystemSpeechSynthesisModel.self] = .init(rate: 0.55)
        #expect(options[custom: FakeModel.self]?.tone == "warm")
        #expect(options[custom: SystemSpeechSynthesisModel.self]?.rate == 0.55)

        var same = SynthesisOptions(rate: 1.2)
        same[custom: SystemSpeechSynthesisModel.self] = .init(rate: 0.55)
        #expect(same != options)
        same[custom: FakeModel.self] = .init(tone: "warm")
        #expect(same == options)
        same[custom: FakeModel.self] = .init(tone: "calm")
        #expect(same != options)
        same[custom: FakeModel.self] = nil
        #expect(same[custom: FakeModel.self] == nil)
    }

    @Test func textIsPlainUnlessItNamesItsMarkup() {
        let text = SpeechText("Hello.")
        #expect(text.markup == .plain)
        #expect(SpeechText.ssml("<speak/>").markup == .ssml)
        #expect("\(text)" == "Hello.")
    }

    @Test func anErrorDescribesItself() {
        let error = SpeechSynthesisError.voiceNotFound("No voice named x.")
        #expect(error.kind == .voiceNotFound)
        #expect(error.localizedDescription == "No voice named x.")
        let wrapped = SpeechSynthesisError.backendFailure(underlying: FakeEngineError())
        #expect(wrapped.kind == .backendFailure)
        #expect(wrapped.underlyingError is FakeEngineError)
        #expect(SpeechSynthesisError(kind: .missingAssets).message == "Missing assets")
    }

    @Test func channelsHaveOneLength() throws {
        let stereo = try AudioSamples(channels: [[0.1, 0.2], [0.3, 0.4]], sampleRate: 48_000)
        #expect(stereo.channelCount == 2)
        #expect(stereo.frameCount == 2)
        #expect(try AudioSamples(channels: [], sampleRate: 48_000).frameCount == 0)
        #expect(throws: SpeechSynthesisError.self) {
            try AudioSamples(channels: [[0.1, 0.2], [0.3]], sampleRate: 48_000)
        }
        do {
            _ = try AudioSamples(channels: [[], [0.3]], sampleRate: 48_000)
            Issue.record("Channels of different lengths were accepted.")
        } catch let error as SpeechSynthesisError {
            #expect(error.kind == .invalidResult)
        }
    }

    @Test func synthesizedAudioDoesNotChangeWhenItsBufferDoes() throws {
        let audio = SynthesizedAudio(samples: AudioSamples([0.1, 0.2, 0.3], sampleRate: 24_000), framePosition: 5)
        let buffer = try audio.makeBuffer()
        #expect(buffer.format.sampleRate == 24_000)
        #expect(buffer.format.channelCount == 1)
        #expect(buffer.format.commonFormat == .pcmFormatFloat32)
        #expect(!buffer.format.isInterleaved)
        #expect(TestAudio.channels(buffer) == [[0.1, 0.2, 0.3]])

        // The buffer is a copy that belongs to the caller.
        let channel = try #require(buffer.floatChannelData)[0]
        channel[0] = 9
        buffer.frameLength = 1
        #expect(audio.samples.channels == [[0.1, 0.2, 0.3]])
        #expect(audio.duration == 3.0 / 24_000.0)
        #expect(TestAudio.channels(try audio.makeBuffer()) == [[0.1, 0.2, 0.3]])
        #expect(
            audio == SynthesizedAudio(samples: AudioSamples([0.1, 0.2, 0.3], sampleRate: 24_000), framePosition: 5)
        )
    }

    @Test func audioThatABufferCannotHoldIsAnErrorAndNotACrash() {
        for sampleRate in [0, -1, .nan, .infinity] {
            let audio = SynthesizedAudio(samples: AudioSamples([0.1], sampleRate: sampleRate), framePosition: 0)
            #expect(throws: SpeechSynthesisError.self) {
                _ = try audio.makeBuffer()
            }
        }
    }

    @Test func aVoiceSupportsALanguageByItsParts() {
        func voice(_ identifiers: String...) -> SpeechSynthesizer.Voice {
            SpeechSynthesizer.Voice(id: "v", languages: identifiers.map { Locale.Language(identifier: $0) })
        }
        func language(_ identifier: String) -> Locale.Language { Locale.Language(identifier: identifier) }

        #expect(voice("en-GB").supports(language("en")))
        #expect(voice("en-GB").supports(language("en-GB")))
        #expect(!voice("en-GB").supports(language("en-US")))
        #expect(!voice("en-GB").supports(language("de")))
        #expect(voice("en").supports(language("en")))
        #expect(!voice("en").supports(language("en-GB")))
        #expect(voice("zh-CN").supports(language("zh-Hans")))
        #expect(!voice("zh-TW").supports(language("zh-Hans")))
        #expect(voice("de-DE", "fr-FR").supports(language("fr")))
        #expect(!voice().supports(language("en")))
        // `contains` finds only a language whose components are all the same.
        #expect(voice("en-GB").languages.contains(language("en_GB")))
        #expect(!voice("en-GB").languages.contains(language("en")))
    }
}
