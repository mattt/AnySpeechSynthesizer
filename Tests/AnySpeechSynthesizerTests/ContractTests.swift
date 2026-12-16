import AVFoundation
import Foundation
import Testing

@testable import AnySpeechSynthesizer

/// Tests of what the synthesizer does with any model. They use a model that returns a tone.
@Suite(.timeLimit(.minutes(1)))
struct ContractTests {
    @Test func streamKeepsTheModelsAudioAndCountsFrames() async throws {
        let model = FakeModel(pieceCount: 3, pieceLength: 1_000, sampleRate: 24_000)
        let pieces = try await TestAudio.collect(SpeechSynthesizer(model: model).streamSynthesis(of: "Hello."))

        #expect(pieces.map(\.framePosition) == [0, 1_000, 2_000])
        #expect(pieces.flatMap { TestAudio.channels($0.buffer)[0] } == model.samples)
        for piece in pieces {
            let format = piece.buffer.format
            #expect(format.sampleRate == 24_000)
            #expect(format.channelCount == 1)
            #expect(format.commonFormat == .pcmFormatFloat32)
            #expect(!format.isInterleaved)
        }
        #expect(pieces[0].duration == 1_000.0 / 24_000.0)
    }

    @Test func oneBufferHoldsAllOfTheSpeech() async throws {
        let model = FakeModel()
        let audio = try await SpeechSynthesizer(model: model).synthesize("Hello.")
        #expect(audio.framePosition == 0)
        #expect(TestAudio.channels(audio.buffer) == [model.samples])
    }

    @Test func fileAndBufferAskForTheWholeAndAStreamDoesNot() async throws {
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
        #expect(TestAudio.channels(audio.buffer)[0] == model.samples.map { $0 * 0.25 })
    }

    @Test func sampleRateOptionResamplesTheAudio() async throws {
        let model = FakeModel(pieceCount: 4, pieceLength: 6_000, sampleRate: 24_000)
        let pieces = try await TestAudio.collect(
            SpeechSynthesizer(model: model).streamSynthesis(of: "Hello.", options: SynthesisOptions(sampleRate: 48_000))
        )
        let samples = pieces.flatMap { TestAudio.channels($0.buffer)[0] }

        #expect(pieces.allSatisfy { $0.buffer.format.sampleRate == 48_000 })
        // One second of input is one second of output.
        #expect(abs(samples.count - 48_000) <= 2)
        // The tone keeps its level; this is not a check of the resampler's quality.
        #expect(abs(TestAudio.level(samples) - TestAudio.level(model.samples)) < 0.01)
        // The positions are consecutive in the output's frames.
        var position: AVAudioFramePosition = 0
        for piece in pieces {
            #expect(piece.framePosition == position)
            position += AVAudioFramePosition(piece.buffer.frameLength)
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

    @Test func optionsThatTheModelCannotApplyAreErrors() async throws {
        let model = FakeModel()
        let synthesizer = SpeechSynthesizer(model: model)
        let refused = [
            SynthesisOptions(rate: 1.5),
            SynthesisOptions(pitch: 1.5),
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

    @Test func aChangeOfFormatDuringOneRunIsAnError() async throws {
        var model = FakeModel()
        model.pieces.append(AudioSamples(TestAudio.tone(frameCount: 100, sampleRate: 48_000), sampleRate: 48_000))
        await expectError(.invalidResult) {
            _ = try await SpeechSynthesizer(model: model).synthesize("Hello.")
        }
        model.pieces = [AudioSamples([0.1, 0.2], sampleRate: -1)]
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

    @Test func anInstallationRequestRunsItsOperationOnce() async throws {
        let progress = Progress(totalUnitCount: 10)
        let request = AssetInstallationRequest(progress: progress) {
            progress.completedUnitCount = 10
        }
        #expect(request.progress.completedUnitCount == 0)
        try await request.downloadAndInstall()
        #expect(request.progress.completedUnitCount == 10)

        let failing = AssetInstallationRequest(progress: Progress()) { throw FakeEngineError() }
        await #expect(throws: FakeEngineError()) {
            try await failing.downloadAndInstall()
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

    @Test func aStringLiteralIsPlainText() {
        let text: SpeechText = "Hello."
        #expect(text == SpeechText("Hello."))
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
}
