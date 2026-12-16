import AVFoundation
import Foundation
import Testing

@testable import AnySpeechSynthesizer

/// Tests of the system's speech synthesizer. They need no download, no network, and no recording.
///
/// The voices of a machine differ, and a CI runner can have few.
/// The suite does not run on a machine with no voice.
/// A test that needs a second voice or a voice for a language records a known issue when there is none.
/// No test compares samples with stored values: the tests check the format, that the speech is not silent,
/// and how one result relates to another.
@Suite(.enabled(if: SystemSpeechSynthesisModel().isAvailable), .timeLimit(.minutes(2)))
struct SystemSpeechSynthesisModelTests {
    let synthesizer = SpeechSynthesizer()
    static let sentence = "The quick brown fox jumps over the lazy dog."

    /// Requires that audio is speech-like: Float32, mono, and not silent.
    func expectSpeech(_ audio: SynthesizedAudio, sourceLocation: SourceLocation = #_sourceLocation) {
        let format = audio.buffer.format
        #expect(format.commonFormat == .pcmFormatFloat32, sourceLocation: sourceLocation)
        #expect(!format.isInterleaved, sourceLocation: sourceLocation)
        #expect(format.channelCount == 1, sourceLocation: sourceLocation)
        #expect(format.sampleRate >= 8_000, sourceLocation: sourceLocation)
        let samples = TestAudio.channels(audio.buffer)[0]
        #expect(samples.allSatisfy { $0.isFinite }, sourceLocation: sourceLocation)
        // The speech is not silent; this is not a check of how it sounds.
        #expect(TestAudio.peak(samples) > 0.05, sourceLocation: sourceLocation)
        #expect(TestAudio.level(samples) > 0.005, sourceLocation: sourceLocation)
        // A sentence of nine words takes more than half a second and less than a minute.
        #expect((0.5 ... 60).contains(audio.duration), sourceLocation: sourceLocation)
    }

    @Test func theDefaultVoiceSpeaks() async throws {
        expectSpeech(try await synthesizer.synthesize(Self.sentence))
    }

    @Test func aStreamHasOneFormatAndConsecutivePositions() async throws {
        let text = String(repeating: Self.sentence + " ", count: 8)
        let pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: text))
        let first = try #require(pieces.first)

        // The executor limits each piece, so a text of this length arrives in several.
        #expect(pieces.count > 1)
        var position: AVAudioFramePosition = 0
        for piece in pieces {
            #expect(piece.buffer.format == first.buffer.format)
            #expect(piece.buffer.frameLength > 0)
            #expect(piece.framePosition == position)
            position += AVAudioFramePosition(piece.buffer.frameLength)
        }
        let whole = try await synthesizer.synthesize(text)
        expectSpeech(whole)
        // Two runs of one text have the same length within 5 percent.
        #expect(abs(Double(position) - Double(whole.buffer.frameLength)) < 0.05 * Double(position))
    }

    @Test func aFileHasTheVoicesSampleRate() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.wav")
        try await synthesizer.synthesize(Self.sentence, to: url)
        let file = try TestAudio.read(url)
        let buffer = try await synthesizer.synthesize(Self.sentence)

        #expect(file.sampleRate == buffer.buffer.format.sampleRate)
        #expect(file.channels.count == 1)
        #expect(TestAudio.peak(file.channels[0]) > 0.05)
        #expect(try scratch.contents() == ["speech.wav"])
    }

    @Test func sampleRateOptionGivesThatRate() async throws {
        let audio = try await synthesizer.synthesize(Self.sentence, options: SynthesisOptions(sampleRate: 48_000))
        #expect(audio.buffer.format.sampleRate == 48_000)
        expectSpeech(audio)
        let native = try await synthesizer.synthesize(Self.sentence)
        // The speech has the same length in seconds at both rates, within 5 percent.
        #expect(abs(audio.duration - native.duration) < 0.05 * native.duration)
    }

    @Test func rateChangesTheLengthOfTheSpeech() async throws {
        let normal = try await synthesizer.synthesize(Self.sentence)
        let fast = try await synthesizer.synthesize(Self.sentence, options: SynthesisOptions(rate: 2))
        let slow = try await synthesizer.synthesize(Self.sentence, options: SynthesisOptions(rate: 0.6))
        expectSpeech(fast)
        expectSpeech(slow)
        // The table is exact for some voices only, so the test checks the direction and a margin.
        #expect(fast.duration < 0.8 * normal.duration)
        #expect(slow.duration > 1.2 * normal.duration)
    }

    @Test func pitchKeepsTheLengthOfTheSpeech() async throws {
        let normal = try await synthesizer.synthesize(Self.sentence)
        let high = try await synthesizer.synthesize(Self.sentence, options: SynthesisOptions(pitch: 1.5))
        expectSpeech(high)
        #expect(abs(high.duration - normal.duration) < 0.1 * normal.duration)
    }

    @Test func volumeIsALinearGain() async throws {
        let full = try await synthesizer.synthesize(Self.sentence)
        let half = try await synthesizer.synthesize(Self.sentence, options: SynthesisOptions(volume: 0.5))
        let ratio =
            TestAudio.level(TestAudio.channels(half.buffer)[0]) / TestAudio.level(TestAudio.channels(full.buffer)[0])
        // Two runs of the system's synthesizer can differ a little, so the ratio has a tolerance.
        #expect(abs(ratio - 0.5) < 0.05)

        let silent = try await synthesizer.synthesize(Self.sentence, options: SynthesisOptions(volume: 0))
        #expect(TestAudio.peak(TestAudio.channels(silent.buffer)[0]) == 0)
    }

    @Test func customOptionsSetTheUtterancesOwnRate() async throws {
        var options = SynthesisOptions(rate: 0.6)
        options[custom: SystemSpeechSynthesisModel.self] = .init(rate: AVSpeechUtteranceMaximumSpeechRate)
        let normal = try await synthesizer.synthesize(Self.sentence)
        let fastest = try await synthesizer.synthesize(Self.sentence, options: options)
        // The custom rate replaces the common rate, which alone makes the speech slower.
        #expect(fastest.duration < 0.8 * normal.duration)
    }

    @Test func ssmlIsSpokenAndABreakAddsTime() async throws {
        let plain = try await synthesizer.synthesize(.ssml("<speak>One two.</speak>"))
        let paused = try await synthesizer.synthesize(.ssml("<speak>One <break time=\"2s\"/> two.</speak>"))
        #expect(TestAudio.peak(TestAudio.channels(plain.buffer)[0]) > 0.05)
        #expect(TestAudio.peak(TestAudio.channels(paused.buffer)[0]) > 0.05)
        #expect(paused.duration > plain.duration + 1)
    }

    // MARK: - Voices

    @Test func voicesDescribeTheSystemsVoices() async throws {
        let voices = try await synthesizer.voices()
        #expect(!voices.isEmpty)
        #expect(Set(voices.map(\.id)).count == voices.count)
        for voice in voices {
            #expect(!voice.name.isEmpty)
            #expect(voice.languages.count == 1)
            #expect(voice.quality != nil)
            let systemVoice = try #require(AVSpeechSynthesisVoice(identifier: voice.id))
            #expect(SpeechSynthesizer.Voice(systemVoice) == voice)
        }
    }

    @Test func aChosenVoiceSpeaks() async throws {
        let voices = try await synthesizer.voices().filter { !$0.traits.contains(.novelty) }
        let english = voices.filter { $0.languages.contains { $0.languageCode == "en" } }
        withKnownIssue("The machine has fewer than two English voices.") {
            #expect(english.count >= 2)
        } when: {
            english.count < 2
        }
        // The first and the last voice are two different voices when there are two.
        for voice in Set([english.first, english.last].compactMap { $0 }) {
            expectSpeech(try await synthesizer.synthesize(Self.sentence, voice: voice))
        }
    }

    @Test func aLanguageSelectsAVoice() async throws {
        let german = Locale.Language(identifier: "de")
        let hasGerman = try await synthesizer.voices().contains { $0.languages.contains { $0.languageCode == "de" } }
        guard hasGerman else {
            withKnownIssue("The machine has no German voice.") {
                Issue.record("No German voice is installed.")
            }
            return
        }
        let audio = try await synthesizer.synthesize(
            "Der schnelle braune Fuchs springt über den faulen Hund.",
            options: SynthesisOptions(language: german)
        )
        expectSpeech(audio)
    }

    // MARK: - Errors

    @Test func anUnknownVoiceIsAnError() async throws {
        let voice = SpeechSynthesizer.Voice(id: "com.example.voice.that-is-not-installed")
        await expectError(.voiceNotFound) {
            _ = try await synthesizer.synthesize(Self.sentence, voice: voice)
        }
        await expectError(.voiceNotFound) {
            _ = try await TestAudio.collect(synthesizer.streamSynthesis(of: Self.sentence, voice: voice))
        }
    }

    @Test func aLanguageWithoutAVoiceIsAnError() async throws {
        await expectError(.unsupportedLanguage) {
            let options = SynthesisOptions(language: Locale.Language(identifier: "zz"))
            _ = try await synthesizer.synthesize(Self.sentence, options: options)
        }
    }

    @Test(arguments: ["", "   \n"])
    func emptyTextIsAnError(text: String) async throws {
        await expectError(.invalidText) {
            _ = try await synthesizer.synthesize(text)
        }
    }

    @Test func markupThatIsNotSSMLIsAnError() async throws {
        await expectError(.invalidText) {
            _ = try await synthesizer.synthesize(.ssml("Hello <p:500> world"))
        }
        await expectError(.unsupportedMarkup) {
            let text = SpeechText("Hello <p:500> world", markup: SpeechText.Markup(rawValue: "caramel"))
            _ = try await synthesizer.synthesize(text)
        }
    }

    @Test func rateAndPitchWithSSMLAreErrors() async throws {
        for options in [SynthesisOptions(rate: 1.5), SynthesisOptions(pitch: 1.5)] {
            await expectError(.unsupportedConfiguration) {
                _ = try await synthesizer.synthesize(.ssml("<speak>Hello.</speak>"), options: options)
            }
        }
    }

    // MARK: - Cancellation

    /// The text is about 20 minutes of speech, which the system makes in about 12 seconds on an Apple M4 Max.
    static let longText = String(repeating: "This is a long sentence that keeps going and going. ", count: 400)

    @Test func cancellationStopsALongText() async throws {
        let synthesizer = synthesizer
        let clock = ContinuousClock()
        let started = clock.now
        let task = Task { try await synthesizer.synthesize(Self.longText) }
        try await Task.sleep(for: .milliseconds(700))
        task.cancel()
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
        // The task ends soon after the cancellation, not after the whole text.
        #expect(clock.now - started < .seconds(5))
    }

    @Test func leavingAStreamEarlyKeepsTheStartOnly() async throws {
        var frames: AVAudioFramePosition = 0
        var sampleRate = 0.0
        for try await audio in synthesizer.streamSynthesis(of: Self.longText) {
            frames += AVAudioFramePosition(audio.buffer.frameLength)
            sampleRate = audio.buffer.format.sampleRate
            if frames > 20_000 { break }
        }
        #expect(frames > 20_000)
        // The loop ended with seconds of speech, and the text has minutes.
        #expect(Double(frames) / sampleRate < 30)
        // A new run after the early exit works.
        expectSpeech(try await synthesizer.synthesize(Self.sentence))
    }

    @Test func twoTextsAtTheSameTimeBothFinish() async throws {
        async let first = synthesizer.synthesize(Self.sentence)
        async let second = synthesizer.synthesize("A second sentence, spoken at the same time as the first.")
        expectSpeech(try await first)
        expectSpeech(try await second)
    }

    // MARK: - The rate table

    @Test func theRateTableCoversItsRange() {
        typealias Model = SystemSpeechSynthesisModel
        #expect(Model.utteranceRate(forSpeed: 1) == 0.5)
        #expect(Model.utteranceRate(forSpeed: 0.1) == 0)
        #expect(Model.utteranceRate(forSpeed: 100) == 1)
        #expect(abs(Model.utteranceRate(forSpeed: 1.59) - 0.6) < 0.001)
        #expect(abs(Model.utteranceRate(forSpeed: 1.85) - 0.65) < 0.001)
        let speeds = stride(from: 0.3, through: 5, by: 0.1).map { Model.utteranceRate(forSpeed: $0) }
        #expect(zip(speeds, speeds.dropFirst()).allSatisfy { $0 <= $1 })
    }
}
