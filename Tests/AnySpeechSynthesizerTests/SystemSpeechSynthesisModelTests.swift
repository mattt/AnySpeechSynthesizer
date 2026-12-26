import AVFoundation
import Foundation
import Synchronization
import Testing

@testable import AnySpeechSynthesizer

/// Tests of the system's speech synthesizer. They need no download, no network, and no recording.
///
/// The voices of a machine differ, and a CI runner can have few.
/// The suite does not run on a machine where the system lists no voice;
/// ``SystemSpeechSynthesisModelRuleTests`` has the tests that need none.
/// A test that needs a second voice or a voice for a language records a known issue when there is none.
/// No test compares samples with stored values: the tests check the format, that the speech is not silent,
/// and how one result relates to another.
///
/// The tests run one at a time. The system makes speech for all of a machine's processes,
/// and several long texts at the same time made the first audio of one arrive after more than 10 seconds.
@Suite(.enabled(if: !AVSpeechSynthesisVoice.speechVoices().isEmpty), .serialized, .timeLimit(.minutes(2)))
struct SystemSpeechSynthesisModelTests {
    let synthesizer = SpeechSynthesizer()
    static let sentence = "The quick brown fox jumps over the lazy dog."

    /// Requires that audio is speech-like: Float32, mono, and not silent.
    func expectSpeech(_ audio: SynthesizedAudio, sourceLocation: SourceLocation = #_sourceLocation) {
        #expect(audio.samples.channelCount == 1, sourceLocation: sourceLocation)
        #expect(audio.samples.sampleRate >= 8_000, sourceLocation: sourceLocation)
        let samples = audio.samples.channels.first ?? []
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
            #expect(piece.samples.sampleRate == first.samples.sampleRate)
            #expect(piece.samples.channelCount == 1)
            #expect(piece.samples.frameCount > 0)
            #expect(piece.framePosition == position)
            position += AVAudioFramePosition(piece.samples.frameCount)
        }
        let whole = try await synthesizer.synthesize(text)
        expectSpeech(whole)
        // Two runs of one text have the same length within 5 percent.
        #expect(abs(Double(position) - Double(whole.samples.frameCount)) < 0.05 * Double(position))
        // The system reports an end after each part of a long text. A run that stopped there would be short.
        let single = try await synthesizer.synthesize(Self.sentence)
        #expect(whole.duration > 0.7 * 8 * single.duration)
    }

    @Test func aFileHasTheVoicesSampleRate() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.wav")
        try await synthesizer.synthesize(Self.sentence, to: url)
        let file = try TestAudio.read(url)
        let buffer = try await synthesizer.synthesize(Self.sentence)

        #expect(file.sampleRate == buffer.samples.sampleRate)
        #expect(file.channels.count == 1)
        #expect(TestAudio.peak(file.channels[0]) > 0.05)
        #expect(try scratch.contents() == ["speech.wav"])
    }

    @Test func sampleRateOptionGivesThatRate() async throws {
        let audio = try await synthesizer.synthesize(Self.sentence, options: SynthesisOptions(sampleRate: 48_000))
        #expect(audio.samples.sampleRate == 48_000)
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
            TestAudio.level(half.samples.channels[0]) / TestAudio.level(full.samples.channels[0])
        // Two runs of the system's synthesizer can differ a little, so the ratio has a tolerance.
        #expect(abs(ratio - 0.5) < 0.05)

        let silent = try await synthesizer.synthesize(Self.sentence, options: SynthesisOptions(volume: 0))
        #expect(TestAudio.peak(silent.samples.channels[0]) == 0)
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
        #expect(TestAudio.peak(plain.samples.channels[0]) > 0.05)
        #expect(TestAudio.peak(paused.samples.channels[0]) > 0.05)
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

    /// The voices that the tests speak with: no Personal Voice, which is a person's data, and no novelty voice.
    func ordinaryVoices() async throws -> [SpeechSynthesizer.Voice] {
        try await synthesizer.voices().filter { $0.traits.isDisjoint(with: [.personal, .novelty]) }
    }

    @Test func aChosenVoiceSpeaks() async throws {
        let voices = try await ordinaryVoices()
        let english = voices.filter { $0.supports(Locale.Language(identifier: "en")) }
        withKnownIssue("The machine has fewer than two ordinary English voices.") {
            #expect(english.count >= 2)
        } when: {
            english.count < 2
        }
        // The first and the last voice are two different voices when there are two.
        // Without an English voice, the test speaks with a voice for another language.
        let candidates = english.isEmpty ? voices : english
        let chosen = Set([candidates.first, candidates.last].compactMap { $0 })
        try #require(!chosen.isEmpty, "The machine has only Personal Voices and novelty voices.")
        for voice in chosen {
            expectSpeech(try await synthesizer.synthesize(Self.sentence, voice: voice))
        }
    }

    @Test func theUtteranceHasTheVoiceAndTheSettingsOfTheRequest() async throws {
        typealias Model = SystemSpeechSynthesisModel
        let text = SpeechText(Self.sentence)
        // Every voice in the list makes an utterance with that voice.
        let voices = try await synthesizer.voices()
        for voice in voices {
            let utterance = try Model.utterance(for: SpeechSynthesisRequest(text: text, voice: voice))
            #expect(utterance.voice?.identifier == voice.id)
            #expect(utterance.speechString == Self.sentence)
        }

        // A language selects a voice for that language. The voice wins over the language.
        let anyVoice = try #require(voices.first)
        let voiceLanguage = try #require(anyVoice.languages.first)
        var options = SynthesisOptions(language: voiceLanguage)
        var utterance = try Model.utterance(for: SpeechSynthesisRequest(text: text, options: options))
        let chosenLanguage = try #require(utterance.voice?.language)
        #expect(Locale.Language(identifier: chosenLanguage).languageCode == voiceLanguage.languageCode)
        if let other = voices.first(where: { $0.languages.first?.languageCode != voiceLanguage.languageCode }) {
            utterance = try Model.utterance(for: SpeechSynthesisRequest(text: text, voice: other, options: options))
            #expect(utterance.voice?.identifier == other.id)
        }

        // Without a voice and a language, the system chooses.
        utterance = try Model.utterance(for: SpeechSynthesisRequest(text: text))
        #expect(utterance.voice == nil)
        #expect(utterance.rate == AVSpeechUtteranceDefaultSpeechRate)
        #expect(utterance.pitchMultiplier == 1)
        #expect(utterance.volume == 1)

        // The common options set the utterance, and the package applies the volume.
        options = SynthesisOptions(rate: 2, pitch: 1.5, volume: 0.5)
        utterance = try Model.utterance(for: SpeechSynthesisRequest(text: text, options: options))
        #expect(utterance.rate == Model.utteranceRate(forSpeed: 2))
        #expect(utterance.pitchMultiplier == 1.5)
        #expect(utterance.volume == 1)

        // The custom options replace the common ones.
        options[custom: Model.self] = .init(rate: 0.25, pitchMultiplier: 0.75)
        utterance = try Model.utterance(for: SpeechSynthesisRequest(text: text, options: options))
        #expect(utterance.rate == 0.25)
        #expect(utterance.pitchMultiplier == 0.75)
    }

    @Test func aLanguageSelectsAVoice() async throws {
        let german = Locale.Language(identifier: "de")
        let hasGerman = try await synthesizer.voices().contains { $0.supports(german) }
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

    @Test func aLanguageWithARegionSelectsAVoiceForThatRegion() async throws {
        // Without the region, the system chooses between the regions of a language by a rule of its own.
        let languages = Set(try await synthesizer.voices().flatMap(\.languages)).filter { $0.region != nil }
        let regions = Dictionary(grouping: languages, by: \.languageCode).filter { $0.value.count > 1 }
        guard !regions.isEmpty else {
            withKnownIssue("The machine has no language with voices for two regions.") {
                Issue.record("No language has voices for two regions.")
            }
            return
        }
        for language in regions.values.joined() {
            let utterance = try SystemSpeechSynthesisModel.utterance(
                for: SpeechSynthesisRequest(
                    text: SpeechText(Self.sentence),
                    options: SynthesisOptions(language: language)
                )
            )
            let voice = SpeechSynthesizer.Voice(try #require(utterance.voice))
            #expect(voice.supports(language), "\(language.maximalIdentifier) gave \(voice.id)")
        }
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

    @Test func aLanguageWithoutAVoiceIsNoErrorWhenTheRequestHasAVoice() async throws {
        let options = SynthesisOptions(language: Locale.Language(identifier: "zz"))
        let voice = try await englishVoice()
        expectSpeech(try await synthesizer.synthesize(Self.sentence, voice: voice, options: options))
        // The voice decides: the speech is the voice's, as without the language.
        let utterance = try SystemSpeechSynthesisModel.utterance(
            for: SpeechSynthesisRequest(text: SpeechText(Self.sentence), voice: voice, options: options)
        )
        #expect(utterance.voice?.identifier == voice.id)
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

    @Test func rateAndPitchWithSSMLAreIgnored() async throws {
        // The system ignores these settings for SSML, so the model cannot apply them, also as custom options.
        let text = SpeechText.ssml("<speak>\(Self.sentence)</speak>")
        let normal = try await synthesizer.synthesize(text)
        var customRate = SynthesisOptions()
        customRate[custom: SystemSpeechSynthesisModel.self] = .init(rate: 0.7)
        var customPitch = SynthesisOptions()
        customPitch[custom: SystemSpeechSynthesisModel.self] = .init(pitchMultiplier: 1.5)
        for options in [SynthesisOptions(rate: 2), SynthesisOptions(pitch: 1.5), customRate, customPitch] {
            // The length does not show a change of pitch, so the utterance's own settings are checked too.
            let utterance = try SystemSpeechSynthesisModel.utterance(
                for: SpeechSynthesisRequest(text: text, options: options)
            )
            #expect(utterance.rate == AVSpeechUtteranceDefaultSpeechRate)
            #expect(utterance.pitchMultiplier == 1)
            let audio = try await synthesizer.synthesize(text, options: options)
            expectSpeech(audio)
            // The speech has its normal length, within 5 percent. A rate of 2 gives half the length for plain text.
            #expect(abs(audio.duration - normal.duration) < 0.05 * normal.duration)
        }
        // A value out of range is an error with SSML too.
        var invalid = SynthesisOptions()
        invalid[custom: SystemSpeechSynthesisModel.self] = .init(rate: 2)
        await expectError(.unsupportedConfiguration) {
            _ = try await synthesizer.synthesize(text, options: invalid)
        }
    }

    @Test func anSSMLTextWithTwoVoicesHasOneSampleRate() async throws {
        // On macOS 27, the Eloquence voices give 16 kHz and the compact voices give 22.05 kHz.
        let voices = try await ordinaryVoices().filter { $0.supports(Locale.Language(identifier: "en")) }
        guard
            let first = voices.first(where: { $0.id.contains("eloquence") }),
            let second = voices.first(where: { $0.id.contains(".compact.") })
        else {
            withKnownIssue("The machine does not have an Eloquence voice and a compact voice for English.") {
                Issue.record("Two voices with different sample rates are not installed.")
            }
            return
        }
        let text = SpeechText.ssml(
            // The system finds a voice by its identifier. For a name such as Eddy, it uses another voice.
            "<speak><voice name=\"\(first.id)\">One two three.</voice>"
                + "<voice name=\"\(second.id)\">Four five six.</voice></speak>"
        )
        let pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: text))
        let sampleRate = try #require(pieces.first?.samples.sampleRate)
        #expect(pieces.allSatisfy { $0.samples.sampleRate == sampleRate })
        var samples = try #require(pieces.first?.samples)
        for piece in pieces.dropFirst() { samples.append(piece.samples) }
        let whole = SynthesizedAudio(samples: samples, framePosition: 0)
        expectSpeech(whole)
        // The speech has both parts: it is as long as the two voices' parts together, within 20 percent.
        let firstPart = try await synthesizer.synthesize(
            .ssml("<speak><voice name=\"\(first.id)\">One two three.</voice></speak>")
        )
        let secondPart = try await synthesizer.synthesize(
            .ssml("<speak><voice name=\"\(second.id)\">Four five six.</voice></speak>")
        )
        let sum = firstPart.duration + secondPart.duration
        #expect(abs(whole.duration - sum) < 0.2 * sum, "\(whole.duration) and \(sum)")

        // The system gave two rates, so the synthesizer resampled a part. Another system can give one.
        let executor = try await SystemSpeechSynthesisModel().makeExecutor(for: SpeechSynthesisRequest(text: text))
        var rates: Set<Double> = []
        while let piece = try await executor.next() { rates.insert(piece.sampleRate) }
        withKnownIssue("The system gave one sample rate for two voices, so the resampling was not used.") {
            #expect(rates.count == 2)
        } when: {
            rates.count < 2
        }
    }

    /// A voice for the tests of English words. Another language's voice can speak an English text
    /// with other words: Kyoko gave two markers for "One two three."
    func englishVoice() async throws -> SpeechSynthesizer.Voice {
        let voices = try await ordinaryVoices().filter { $0.supports(Locale.Language(identifier: "en")) }
        return try #require(voices.first { $0.id.contains("Samantha") } ?? voices.first)
    }

    /// Records a known issue when the system reported no word markers for a speech.
    ///
    /// The system does not report markers for every utterance. On macOS 26 runners, the first utterances
    /// of this suite had none, and later ones with the same voice and text had them.
    /// The package then gives `nil`, which these tests accept. An empty array is a fault, and it fails a test.
    ///
    /// - Returns: `true` when the speech has no markers, so that the test stops.
    func systemGaveNoMarkers(
        _ markers: [SynthesizedAudio.WordMarker]?,
        sourceLocation: SourceLocation = #_sourceLocation
    ) -> Bool {
        guard markers == nil else { return false }
        withKnownIssue("The system reported no word markers for this speech.", sourceLocation: sourceLocation) {
            Issue.record("wordMarkers is nil.", sourceLocation: sourceLocation)
        }
        return true
    }

    /// The markers of all the pieces of a stream, or `nil` when no piece has markers.
    ///
    /// The first pieces of a stream can have `nil`: the system can report its first marker after its first audio.
    func markers(of pieces: [SynthesizedAudio]) -> [SynthesizedAudio.WordMarker]? {
        pieces.contains { $0.wordMarkers != nil } ? pieces.flatMap { $0.wordMarkers ?? [] } : nil
    }

    @Test func theSystemReportsItsMarkersBeforeTheEndOfAnUtterance() async throws {
        // The package reads the markers until the delegate's `didFinish`, and releases the synthesizer then.
        // This test asks the system directly, and keeps the synthesizer for half a second after the end.
        let probe = SystemCallbackProbe(text: "One two three.", voiceIdentifier: try await englishVoice().id)
        try await TestAudio.wait(for: .seconds(30)) { probe.counts.isFinished }
        try await Task.sleep(for: .milliseconds(500))
        let counts = probe.counts
        let system = ProcessInfo.processInfo.operatingSystemVersionString
        let facts =
            "\(system): \(counts.bufferCallbacks) buffer callbacks, "
            + "\(counts.bufferCallbacksOffMainThread) not on the main thread; "
            + "\(counts.markerCallbacks) marker callbacks, \(counts.markerCallbacksOffMainThread) not on the main thread; "
            + "\(counts.wordMarkers) word markers before the end and \(counts.lateWordMarkers) after it."
        #expect(counts.isFinished, "\(facts)")
        // A marker after the end is one that the package does not return. That is a fault of the package.
        #expect(counts.lateWordMarkers == 0, "\(facts)")
        withKnownIssue("The system reported no word markers. \(facts)") {
            #expect(counts.wordMarkers + counts.lateWordMarkers > 0)
        } when: {
            counts.wordMarkers + counts.lateWordMarkers == 0
        }
    }

    @Test(arguments: ["Cafe\u{301} one two.", "Caf\u{E9} one two.", "Cafe\u{301}\u{1F600} one two. Cafe\u{301}."])
    func markersNameTheWordsOfATextWithACombiningMark(text: String) async throws {
        let voice = try await englishVoice()
        // The ranges are in the text as the caller wrote it, for both spellings of the accent.
        let plain = try await synthesizer.synthesize(text, voice: voice)
        guard !systemGaveNoMarkers(plain.wordMarkers) else { return }
        let found = try words(of: plain, in: text)
        #expect(!found.contains("?"), "\(found)")
        #expect(found.first?.hasPrefix("Caf\u{E9}") == true, "\(found)")
        #expect(found.filter { $0 == "one" || $0 == "two" } == ["one", "two"], "\(found)")
        if text.hasSuffix("\u{301}.") { #expect(found.last == "Caf\u{E9}", "\(found)") }

        // The same holds for SSML, where the ranges are in the source,
        let source = "<speak>\(text)</speak>"
        let ssml = try await synthesizer.synthesize(.ssml(source), voice: voice)
        guard !systemGaveNoMarkers(ssml.wordMarkers) else { return }
        #expect(try words(of: ssml, in: source) == found)

        // and for a text in pieces whose accent arrives alone, at another sample rate.
        let parts = text.unicodeScalars.split(separator: "\u{301}", maxSplits: 1, omittingEmptySubsequences: false)
        guard parts.count == 2 else { return }
        let stream = AsyncStream<String> { continuation in
            continuation.yield(String(String.UnicodeScalarView(parts[0])))
            continuation.yield("\u{301}" + String(String.UnicodeScalarView(parts[1])))
            continuation.finish()
        }
        let pieces = try await TestAudio.collect(
            synthesizer.streamSynthesis(of: stream, voice: voice, options: SynthesisOptions(sampleRate: 48_000))
        )
        guard !systemGaveNoMarkers(markers(of: pieces)) else { return }
        let whole = SynthesizedAudio(
            samples: try #require(pieces.first?.samples),
            framePosition: 0,
            wordMarkers: markers(of: pieces)
        )
        #expect(try words(of: whole, in: text) == found)
    }

    /// The words that the markers of a speech name in its text, without punctuation.
    func words(of audio: SynthesizedAudio, in text: String) throws -> [String] {
        try #require(audio.wordMarkers).map { marker in
            guard let range = marker.range(in: text) else { return "?" }
            return text[range].trimmingCharacters(in: .punctuationCharacters)
        }
    }

    @Test func aKnownTextHasAMarkerForEachWord() async throws {
        let text = "One two three."
        let audio = try await synthesizer.synthesize(text, voice: try await englishVoice())
        guard !systemGaveNoMarkers(audio.wordMarkers) else { return }
        let markers = try #require(audio.wordMarkers)
        #expect(try words(of: audio, in: text) == ["One", "two", "three"])
        let positions = markers.map(\.framePosition)
        #expect(positions.first.map { $0 >= 0 } == true)
        #expect(zip(positions, positions.dropFirst()).allSatisfy { $0 < $1 }, "\(positions)")
        #expect(positions.last.map { $0 < audio.samples.frameCount } == true, "\(positions)")
        // A word of this text takes more than a tenth of a second.
        let seconds = positions.map { Double($0) / audio.samples.sampleRate }
        #expect(zip(seconds, seconds.dropFirst()).allSatisfy { $1 - $0 > 0.1 }, "\(seconds)")
        // Each word has sound: the 50 ms after its start are not silence.
        let window = Int(0.05 * audio.samples.sampleRate)
        for position in positions.dropFirst() {
            let start = Int(position)
            let end = min(start + window, audio.samples.frameCount)
            #expect(TestAudio.level(Array(audio.samples.channels[0][start ..< end])) > 0.001)
        }
    }

    @Test func markersKeepTheirTimesAtAnotherSampleRate() async throws {
        let text = "One two three."
        let voice = try await englishVoice()
        let native = try await synthesizer.synthesize(text, voice: voice)
        let resampled = try await synthesizer.synthesize(
            text,
            voice: voice,
            options: SynthesisOptions(sampleRate: 48_000)
        )
        guard !systemGaveNoMarkers(native.wordMarkers), !systemGaveNoMarkers(resampled.wordMarkers) else { return }
        let nativeSeconds = try #require(native.wordMarkers).map {
            Double($0.framePosition) / native.samples.sampleRate
        }
        let resampledSeconds = try #require(resampled.wordMarkers).map { Double($0.framePosition) / 48_000 }
        #expect(nativeSeconds.count == 3)
        #expect(resampledSeconds.count == 3)
        for (one, other) in zip(nativeSeconds, resampledSeconds) {
            #expect(abs(one - other) < 0.001, "\(nativeSeconds) and \(resampledSeconds)")
        }
        #expect(try #require(native.wordMarkers).map(\.textRange) == resampled.wordMarkers?.map(\.textRange))
    }

    @Test func aStreamHasEachMarkerOnceInItsPiece() async throws {
        let text = String(repeating: "One two three four five six seven eight nine ten. ", count: 6)
        let voice = try await englishVoice()
        let pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: text, voice: voice))
        #expect(pieces.count > 1)
        guard !systemGaveNoMarkers(markers(of: pieces)) else { return }
        let markers = pieces.flatMap { $0.wordMarkers ?? [] }
        #expect(markers.count == 60, "\(markers.count)")
        let positions = markers.map(\.framePosition)
        #expect(zip(positions, positions.dropFirst()).allSatisfy { $0 < $1 })
        #expect(zip(markers, markers.dropFirst()).allSatisfy { $0.textRange.upperBound <= $1.textRange.lowerBound })
        let end = try #require(pieces.last.map { $0.framePosition + AVAudioFramePosition($0.samples.frameCount) })
        #expect(positions.last.map { $0 < end } == true)
        // No marker is in a piece before the piece that has its frame.
        for piece in pieces {
            for marker in piece.wordMarkers ?? [] {
                #expect(marker.framePosition < piece.framePosition + AVAudioFramePosition(piece.samples.frameCount))
            }
        }
    }

    @Test func markersOfSSMLWithTwoVoicesStayOnOneTimeline() async throws {
        let voices = try await ordinaryVoices().filter { $0.supports(Locale.Language(identifier: "en")) }
        guard
            let first = voices.first(where: { $0.id.contains("eloquence") }),
            let second = voices.first(where: { $0.id.contains(".compact.") })
        else {
            withKnownIssue("The machine does not have an Eloquence voice and a compact voice for English.") {
                Issue.record("Two voices with different sample rates are not installed.")
            }
            return
        }
        let source =
            "<speak><voice name=\"\(first.id)\">One two three.</voice>"
            + "<voice name=\"\(second.id)\">Four five six.</voice></speak>"
        let audio = try await synthesizer.synthesize(.ssml(source))
        guard !systemGaveNoMarkers(audio.wordMarkers) else { return }
        // The ranges are in the SSML source.
        #expect(try words(of: audio, in: source) == ["One", "two", "three", "Four", "five", "six"])
        let positions = try #require(audio.wordMarkers).map(\.framePosition)
        #expect(zip(positions, positions.dropFirst()).allSatisfy { $0 < $1 }, "\(positions)")
        #expect(positions.last.map { $0 < audio.samples.frameCount } == true)

        // The second voice's words are where they are when the second voice speaks alone, after the first part.
        let firstPart = try await synthesizer.synthesize(
            .ssml("<speak><voice name=\"\(first.id)\">One two three.</voice></speak>"),
            options: SynthesisOptions(sampleRate: audio.samples.sampleRate)
        )
        let secondPart = try await synthesizer.synthesize(
            .ssml("<speak><voice name=\"\(second.id)\">Four five six.</voice></speak>"),
            options: SynthesisOptions(sampleRate: audio.samples.sampleRate)
        )
        guard !systemGaveNoMarkers(secondPart.wordMarkers) else { return }
        let alone = try #require(secondPart.wordMarkers).map(\.framePosition)
        #expect(alone.count == 3)
        let tolerance = AVAudioFramePosition(0.2 * audio.samples.sampleRate)
        for (together, single) in zip(positions.dropFirst(3), alone) {
            let expected = AVAudioFramePosition(firstPart.samples.frameCount) + single
            #expect(abs(together - expected) < tolerance, "\(positions), \(alone), \(firstPart.samples.frameCount)")
        }
    }

    @Test func aTextInPiecesIsOneSpeechWithMarkersInTheWholeText() async throws {
        let parts = ["One two ", "three. Fo", "ur five six."]
        let text = AsyncStream<String> { continuation in
            for part in parts { continuation.yield(part) }
            continuation.finish()
        }
        let voice = try await englishVoice()
        let pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: text, voice: voice))
        let sampleRate = try #require(pieces.first?.samples.sampleRate)
        #expect(pieces.allSatisfy { $0.samples.sampleRate == sampleRate })
        var samples = try #require(pieces.first?.samples)
        var position: AVAudioFramePosition = 0
        for piece in pieces {
            #expect(piece.framePosition == position)
            position += AVAudioFramePosition(piece.samples.frameCount)
            if piece.framePosition > 0 { samples.append(piece.samples) }
        }
        // The speech is the two sentences, one after the other.
        let first = try await synthesizer.synthesize("One two three. ", voice: voice)
        let second = try await synthesizer.synthesize("Four five six.", voice: voice)
        #expect(samples.frameCount == first.samples.frameCount + second.samples.frameCount)
        let whole = SynthesizedAudio(samples: samples, framePosition: 0, wordMarkers: markers(of: pieces))
        expectSpeech(whole)
        guard !systemGaveNoMarkers(whole.wordMarkers), !systemGaveNoMarkers(second.wordMarkers) else { return }
        #expect(try words(of: whole, in: parts.joined()) == ["One", "two", "three", "Four", "five", "six"])
        let positions = try #require(whole.wordMarkers).map(\.framePosition)
        #expect(zip(positions, positions.dropFirst()).allSatisfy { $0 < $1 }, "\(positions)")
        #expect(positions.last.map { $0 < position } == true)
        // The fourth word is where it is in the second sentence alone, after the first sentence.
        let alone = try #require(second.wordMarkers?.first?.framePosition)
        #expect(positions.dropFirst(3).first == AVAudioFramePosition(first.samples.frameCount) + alone)
    }

    @Test func markersAfterASkippedSentenceSelectTheirWords() async throws {
        let parts = ["One two. \u{1F600}", "! Three four."]
        let text = AsyncStream<String> { continuation in
            for part in parts { continuation.yield(part) }
            continuation.finish()
        }
        let voice = try await englishVoice()
        let pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: text, voice: voice))
        // The speech has no audio for the emoji: it is as long as the two sentences.
        let first = try await synthesizer.synthesize("One two. ", voice: voice)
        let second = try await synthesizer.synthesize("Three four.", voice: voice)
        #expect(
            pieces.reduce(0) { $0 + $1.samples.frameCount } == first.samples.frameCount + second.samples.frameCount
        )
        let whole = SynthesizedAudio(
            samples: try #require(pieces.first?.samples),
            framePosition: 0,
            wordMarkers: markers(of: pieces)
        )
        guard !systemGaveNoMarkers(whole.wordMarkers) else { return }
        #expect(try words(of: whole, in: parts.joined()) == ["One", "two", "Three", "four"])
    }

    @Test func aDirectCallChecksTheRequestAsTheSynthesizerDoes() async throws {
        let model = SystemSpeechSynthesisModel()
        func refuse(_ kind: SpeechSynthesisError.Kind, _ request: SpeechSynthesisRequest) async {
            await expectError(kind) { _ = try await model.makeExecutor(for: request) }
        }
        await refuse(.invalidText, SpeechSynthesisRequest(text: SpeechText("  ")))
        await refuse(.unsupportedMarkup, SpeechSynthesisRequest(text: SpeechText("Hi.", markup: .init(rawValue: "x"))))
        for options in [
            SynthesisOptions(rate: 0), SynthesisOptions(rate: .nan), SynthesisOptions(pitch: -1),
            SynthesisOptions(volume: 2), SynthesisOptions(sampleRate: 0),
        ] {
            await refuse(.unsupportedConfiguration, SpeechSynthesisRequest(text: SpeechText("Hi."), options: options))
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
            frames += AVAudioFramePosition(audio.samples.frameCount)
            sampleRate = audio.samples.sampleRate
            if frames > 20_000 { break }
        }
        #expect(frames > 20_000)
        // The loop ended with seconds of speech, and the text has minutes.
        #expect(Double(frames) / sampleRate < 30)
        // A new run after the early exit works.
        expectSpeech(try await synthesizer.synthesize(Self.sentence))
    }

    /// Makes an executor of the system model for a text.
    func makeExecutor(for text: String) async throws -> SystemSpeechExecutor {
        let request = SpeechSynthesisRequest(text: SpeechText(text))
        let voiceCount = AVSpeechSynthesisVoice.speechVoices().count
        return try SystemSpeechSynthesisModel().makeExecutor(for: request, systemVoiceCount: voiceCount)
    }

    /// Requires that the system delivers no buffer during an interval.
    func expectNoCallbacks(
        on queue: SystemSpeechQueue,
        sourceLocation: SourceLocation = #_sourceLocation
    ) async throws {
        // A callback that was on its way when the synthesizer was released can still arrive.
        try await Task.sleep(for: .milliseconds(200))
        let count = queue.callbackCount
        try await Task.sleep(for: .milliseconds(500))
        #expect(queue.callbackCount == count, sourceLocation: sourceLocation)
    }

    @Test func theSynthesizerLivesFromTheFirstCallToTheEnd() async throws {
        let executor = try await makeExecutor(for: Self.sentence)
        // The executor does no work before the first call.
        #expect(!executor.isWriting)
        try await Task.sleep(for: .milliseconds(200))
        #expect(executor.queue.callbackCount == 0)

        #expect(try await executor.next() != nil)
        #expect(executor.isWriting)
        while try await executor.next() != nil {}
        #expect(!executor.isWriting)
        #expect(try await executor.next() == nil)
    }

    @Test func cancellationReleasesTheSynthesizerAndStopsTheCallbacks() async throws {
        let executor = try await makeExecutor(for: Self.longText)
        let task = Task {
            var frameCount = 0
            while let piece = try await executor.next() { frameCount += piece.frameCount }
            return frameCount
        }
        try await TestAudio.wait(for: .seconds(30)) { executor.queue.callbackCount > 0 }
        #expect(executor.isWriting)
        task.cancel()
        await #expect(throws: CancellationError.self) {
            _ = try await TestAudio.result(of: task).get()
        }
        #expect(!executor.isWriting)
        try await expectNoCallbacks(on: executor.queue)
        // The cancelled executor has no audio left.
        await #expect(throws: CancellationError.self) {
            _ = try await executor.next()
        }
    }

    @Test func releasingTheExecutorStopsTheCallbacks() async throws {
        var executor: SystemSpeechExecutor? = try await makeExecutor(for: Self.longText)
        let queue = try #require(executor?.queue)
        #expect(try await executor?.next() != nil)
        executor = nil
        try await expectNoCallbacks(on: queue)
    }

    @Test func twoReadersOfOneExecutorBothFinish() async throws {
        let executor = try await makeExecutor(for: Self.sentence)
        let readers = (0 ..< 2).map { _ in
            Task {
                var frameCount = 0
                while let piece = try await executor.next() { frameCount += piece.frameCount }
                return frameCount
            }
        }
        var frameCount = 0
        for reader in readers { frameCount += try await TestAudio.result(of: reader, within: .seconds(60)).get() }
        // The readers share the audio of one utterance.
        #expect(frameCount > 8_000)
        #expect(!executor.isWriting)
    }

    @Test func twoTextsAtTheSameTimeBothFinish() async throws {
        async let first = synthesizer.synthesize(Self.sentence)
        async let second = synthesizer.synthesize("A second sentence, spoken at the same time as the first.")
        expectSpeech(try await first)
        expectSpeech(try await second)
    }
}

/// Tests of the system model's rules, which need no voice and no synthesis.
struct SystemSpeechSynthesisModelRuleTests {
    typealias Model = SystemSpeechSynthesisModel

    @Test func theModelIsAvailableWhenTheSystemListsAVoice() async throws {
        let systemVoices = AVSpeechSynthesisVoice.speechVoices()
        #expect(Model().isAvailable == !systemVoices.isEmpty)
        #expect(Model().availability == (systemVoices.isEmpty ? .unavailable(.noVoicesInstalled) : .available))
        #expect(try await Model().voices().map(\.id) == systemVoices.map(\.identifier))
        #expect(try await Model().assetInstallationRequest() == nil)
    }

    @Test func aSystemWithNoVoiceIsAnErrorAndNotSilence() throws {
        let request = SpeechSynthesisRequest(text: SpeechText("Hello."))
        #expect(throws: Never.self) {
            _ = try Model().makeExecutor(for: request, systemVoiceCount: 1)
        }
        do {
            _ = try Model().makeExecutor(for: request, systemVoiceCount: 0)
            Issue.record("No error was thrown.")
        } catch let error as SpeechSynthesisError {
            #expect(error.kind == .unavailableModel)
        }
        // The checks of the request come first.
        do {
            _ = try Model().makeExecutor(for: SpeechSynthesisRequest(text: SpeechText(" ")), systemVoiceCount: 0)
            Issue.record("No error was thrown.")
        } catch let error as SpeechSynthesisError {
            #expect(error.kind == .invalidText)
        }
    }

    @Test func customOptionsOutOfRangeAreErrors() {
        let refused: [Model.CustomSynthesisOptions] = [
            .init(rate: .nan), .init(rate: .infinity), .init(rate: -0.1), .init(rate: 1.1),
            .init(pitchMultiplier: .nan), .init(pitchMultiplier: 0.4), .init(pitchMultiplier: 2.1),
        ]
        for custom in refused {
            var options = SynthesisOptions()
            options[custom: Model.self] = custom
            do {
                _ = try Model.utterance(for: SpeechSynthesisRequest(text: SpeechText("Hello."), options: options))
                Issue.record("\(custom) was accepted.")
            } catch let error as SpeechSynthesisError {
                #expect(error.kind == .unsupportedConfiguration)
            } catch {
                Issue.record("The error is \(error).")
            }
        }
        var options = SynthesisOptions()
        options[custom: Model.self] = .init(rate: 0, pitchMultiplier: 2)
        #expect(throws: Never.self) {
            _ = try Model.utterance(for: SpeechSynthesisRequest(text: SpeechText("Hello."), options: options))
        }
    }

    @Test func onlyPlainTextIsSpokenAsItIs() throws {
        // A markup that the model does not know is never spoken as plain text.
        let text = SpeechText("Hello <p:500> world", markup: SpeechText.Markup(rawValue: "caramel"))
        do {
            _ = try Model.utterance(for: SpeechSynthesisRequest(text: text))
            Issue.record("No error was thrown.")
        } catch let error as SpeechSynthesisError {
            #expect(error.kind == .unsupportedMarkup)
        }
        let plain = try Model.utterance(for: SpeechSynthesisRequest(text: SpeechText("Hello <p:500> world")))
        #expect(plain.speechString == "Hello <p:500> world")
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

/// Tests of the queue between the system's callbacks and an executor's readers.
/// They give the queue its audio, so they need no voice and no synthesis.
@Suite(.timeLimit(.minutes(1)))
struct SystemSpeechQueueTests {
    @Test func aCancellationFromTheSystemIsACancellation() async throws {
        // The delegate's `didCancel` is not the end of the speech.
        let queue = SystemSpeechQueue()
        queue.append(try TestAudio.buffer([0.1, 0.2], sampleRate: 22_050))
        queue.speechSynthesizer(AVSpeechSynthesizer(), didCancel: AVSpeechUtterance(string: "Hello."))
        await #expect(throws: CancellationError.self) {
            _ = try await queue.next(maximumLength: 100)
        }
        // The normal end returns the audio, then `nil`.
        let finished = SystemSpeechQueue()
        finished.append(try TestAudio.buffer([0.1, 0.2], sampleRate: 22_050))
        finished.speechSynthesizer(AVSpeechSynthesizer(), didFinish: AVSpeechUtterance(string: "Hello."))
        #expect(try await finished.next(maximumLength: 100) == AudioSamples([0.1, 0.2], sampleRate: 22_050))
        #expect(try await finished.next(maximumLength: 100) == nil)
        // A cancellation after the end does not change the end.
        finished.close(with: .cancelled)
        #expect(try await finished.next(maximumLength: 100) == nil)
    }

    @Test func theQueueReturnsPiecesOfOneRateUpToTheLimit() async throws {
        let queue = SystemSpeechQueue()
        for value in [Float(0.1), 0.2, 0.3] {
            queue.append(try TestAudio.buffer([value, value], sampleRate: 22_050))
        }
        queue.append(try TestAudio.buffer([0.4], sampleRate: 16_000))
        // A buffer with no frames is not the end.
        queue.append(try TestAudio.buffer([], sampleRate: 16_000))
        queue.append(try TestAudio.buffer([0.5], sampleRate: 16_000))
        queue.close(with: .finished)
        #expect(queue.callbackCount == 6)

        #expect(try await queue.next(maximumLength: 4) == AudioSamples([0.1, 0.1, 0.2, 0.2], sampleRate: 22_050))
        #expect(try await queue.next(maximumLength: 4) == AudioSamples([0.3, 0.3], sampleRate: 22_050))
        #expect(try await queue.next(maximumLength: 4) == AudioSamples([0.4, 0.5], sampleRate: 16_000))
        #expect(try await queue.next(maximumLength: 4) == nil)

        // Many buffers are read in order, also after the queue removes the read ones.
        let long = SystemSpeechQueue()
        for index in 0 ..< 5_000 { long.append(try TestAudio.buffer([Float(index)], sampleRate: 22_050)) }
        long.close(with: .finished)
        var values: [Float] = []
        while let piece = try await long.next(maximumLength: 3) { values += piece.channels[0] }
        #expect(values == (0 ..< 5_000).map { Float($0) })
    }

    @Test func aSpeechForWhichTheSystemReportsNoMarkersHasNone() async throws {
        // The system does not report markers for every utterance. The speech then has `nil`, not an empty array.
        let executor = SystemSpeechExecutor(utterance: nil)
        executor.queue.append(try TestAudio.buffer([0.1, 0.2], sampleRate: 10_000))
        executor.queue.append(try TestAudio.buffer([0.3], sampleRate: 10_000))
        executor.queue.close(with: .finished)
        let synthesizer = SpeechSynthesizer(model: ExecutorModel(executor: executor))
        let pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: "One two."))
        #expect(pieces.flatMap { $0.samples.channels[0] } == [0.1, 0.2, 0.3])
        #expect(pieces.allSatisfy { $0.wordMarkers == nil })
    }

    @Test func aSpeechHasTheFirstMarkerThatTheSystemReportsAfterItsAudio() async throws {
        func marker(_ location: Int, bytes: Int) -> AVSpeechSynthesisMarker {
            AVSpeechSynthesisMarker(
                markerType: .word,
                forTextRange: NSRange(location: location, length: 3),
                atByteSampleOffset: bytes
            )
        }
        let executor = SystemSpeechExecutor(utterance: nil)
        #expect(executor.mayReportWordMarkers)
        let stream = SpeechSynthesizer(model: ExecutorModel(executor: executor)).streamSynthesis(of: "One two.")
        executor.queue.append(try TestAudio.buffer([Float](repeating: 0.1, count: 100), sampleRate: 10_000))
        let reader = Task { try await TestAudio.collect(stream) }
        // The system can report the first marker just after the audio of its word.
        // So the synthesizer keeps the first piece until the executor's next call returns.
        try await TestAudio.wait { executor.queue.waiterCount == 1 }
        executor.queue.append([marker(0, bytes: 0), marker(4, bytes: 600)])
        executor.queue.append(try TestAudio.buffer([Float](repeating: 0.1, count: 100), sampleRate: 10_000))
        executor.queue.close(with: .finished)
        let pieces = try await TestAudio.result(of: reader).get()
        #expect(pieces.map(\.samples.frameCount) == [100, 100])
        #expect(
            pieces.map(\.wordMarkers) == [
                [SynthesizedAudio.WordMarker(textRange: 0 ..< 3, framePosition: 0)],
                [SynthesizedAudio.WordMarker(textRange: 4 ..< 7, framePosition: 150)],
            ]
        )
    }

    @Test func theQueueCountsAMarkersOffsetFromTheStartOfItsPart() async throws {
        func marker(_ location: Int, _ length: Int, bytes: Int, _ mark: AVSpeechSynthesisMarker.Mark = .word)
            -> AVSpeechSynthesisMarker
        {
            AVSpeechSynthesisMarker(
                markerType: mark,
                forTextRange: NSRange(location: location, length: length),
                atByteSampleOffset: bytes
            )
        }
        let queue = SystemSpeechQueue()
        // Before the system's first call with markers, the queue has none to give, which is not an empty array.
        #expect(queue.takeMarkers() == nil)
        // A marker at the start needs no audio. A later marker waits for the rate of its part.
        queue.append([marker(0, 3, bytes: 0), marker(4, 3, bytes: 400)])
        #expect(queue.takeMarkers() == [SpeechSynthesisWordMarker(textRange: 0 ..< 3, time: 0)])
        queue.append(try TestAudio.buffer([Float](repeating: 0.1, count: 1_000), sampleRate: 10_000))
        #expect(queue.takeMarkers() == [SpeechSynthesisWordMarker(textRange: 4 ..< 7, time: 0.01)])
        // A marker for a sentence is not a word. A second marker with the same range is not a second word.
        queue.append([marker(0, 7, bytes: 0, .sentence), marker(8, 5, bytes: 2_000), marker(8, 5, bytes: 2_400)])
        #expect(queue.takeMarkers() == [SpeechSynthesisWordMarker(textRange: 8 ..< 13, time: 0.05)])
        // A buffer with no frames ends the part. The next part's offsets start from 0, at its own rate.
        queue.append(try TestAudio.buffer([], sampleRate: 10_000))
        queue.append([marker(14, 4, bytes: 800)])
        #expect(queue.takeMarkers() == [])
        queue.append(try TestAudio.buffer([Float](repeating: 0.1, count: 2_000), sampleRate: 20_000))
        queue.append([marker(19, 3, bytes: 4_000)])
        #expect(
            queue.takeMarkers() == [
                SpeechSynthesisWordMarker(textRange: 14 ..< 18, time: 0.1 + 0.01),
                SpeechSynthesisWordMarker(textRange: 19 ..< 22, time: 0.1 + 0.05),
            ]
        )
        // A change of rate without an empty buffer also starts a part.
        queue.append(try TestAudio.buffer([Float](repeating: 0.1, count: 1_000), sampleRate: 10_000))
        queue.append([marker(23, 2, bytes: 40)])
        #expect(queue.takeMarkers() == [SpeechSynthesisWordMarker(textRange: 23 ..< 25, time: 0.2 + 0.001)])
        // A marker whose part has no audio is at the end of the audio before it.
        queue.append(try TestAudio.buffer([], sampleRate: 10_000))
        queue.append([marker(26, 2, bytes: 40)])
        queue.close(with: .finished)
        let last = try #require(queue.takeMarkers())
        #expect(last.map(\.textRange) == [26 ..< 28])
        #expect(last.first.map { abs($0.time - 0.3) < 1e-9 } == true)
    }

    @Test func twoReadersBeforeTheFirstAudioBothReturn() async throws {
        // The end with no audio: both readers get the end.
        var queue = SystemSpeechQueue()
        var readers = [queue, queue].map { queue in Task { try await queue.next(maximumLength: 100) } }
        try await TestAudio.wait { queue.waiterCount == 2 }
        queue.close(with: .finished)
        for reader in readers { #expect(try await TestAudio.result(of: reader).get() == nil) }

        // One buffer, then the end: one reader gets the audio, and the other gets the end.
        queue = SystemSpeechQueue()
        readers = [queue, queue].map { queue in Task { try await queue.next(maximumLength: 100) } }
        try await TestAudio.wait { queue.waiterCount == 2 }
        queue.append(try TestAudio.buffer([0.1, 0.2], sampleRate: 22_050))
        try await TestAudio.wait { queue.waiterCount == 1 }
        queue.close(with: .finished)
        var results: [AudioSamples?] = []
        for reader in readers { results.append(try await TestAudio.result(of: reader).get()) }
        #expect(results.compactMap { $0 } == [AudioSamples([0.1, 0.2], sampleRate: 22_050)])

        // A cancellation: both readers throw.
        queue = SystemSpeechQueue()
        readers = [queue, queue].map { queue in Task { try await queue.next(maximumLength: 100) } }
        try await TestAudio.wait { queue.waiterCount == 2 }
        queue.close(with: .cancelled)
        for reader in readers {
            await #expect(throws: CancellationError.self) { _ = try await TestAudio.result(of: reader).get() }
        }
    }

    @Test func aCancellationAfterTheEndArrivesIsStillACancellation() async throws {
        // The executor has no utterance, so the test gives the queue its audio.
        let executor = SystemSpeechExecutor(utterance: nil)
        // The reader's task runs only on this queue, so it cannot continue while the test uses the queue.
        let serial = SerialTaskExecutor()
        let task = Task(executorPreference: serial) { try await executor.next() }
        try await TestAudio.wait { executor.queue.waiterCount == 1 }

        // The speech ends, and the task is cancelled before the reader continues.
        try serial.queue.sync {
            executor.queue.append(try TestAudio.buffer([0.1, 0.2], sampleRate: 22_050))
            executor.queue.close(with: .finished)
            task.cancel()
        }
        await #expect(throws: CancellationError.self) {
            _ = try await TestAudio.result(of: task).get()
        }
        // The cancelled reader took the audio. Another reader gets the normal end, and not a cancellation.
        #expect(try await executor.queue.next(maximumLength: 100) == nil)
    }
}

/// A model that returns an executor that a test controls.
private struct ExecutorModel: SpeechSynthesisModel {
    let executor: SystemSpeechExecutor

    var availability: Availability<Never> { .available }

    func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
        executor
    }
}

/// Speaks one text with an `AVSpeechSynthesizer` and counts the system's callbacks, also after the end.
private final class SystemCallbackProbe: NSObject, AVSpeechSynthesizerDelegate, @unchecked Sendable {
    struct Counts {
        var bufferCallbacks = 0
        var bufferCallbacksOffMainThread = 0
        var markerCallbacks = 0
        var markerCallbacksOffMainThread = 0
        /// The markers for words that arrived before the delegate's `didFinish`.
        var wordMarkers = 0
        /// The markers for words that arrived after the delegate's `didFinish`.
        var lateWordMarkers = 0
        var isFinished = false
    }

    private let state = Mutex(Counts())
    /// The synthesizer, which lives as long as the probe, so that the system can call back after the end.
    private let synthesizer = AVSpeechSynthesizer()

    var counts: Counts { state.withLock { $0 } }

    init(text: String, voiceIdentifier: String) {
        super.init()
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(identifier: voiceIdentifier)
        synthesizer.delegate = self
        synthesizer.write(utterance) { [weak self] _ in
            let isMain = Thread.isMainThread
            self?.state.withLock { counts in
                counts.bufferCallbacks += 1
                if !isMain { counts.bufferCallbacksOffMainThread += 1 }
            }
        } toMarkerCallback: { [weak self] markers in
            let isMain = Thread.isMainThread
            let words = markers.count { $0.mark == .word }
            self?.state.withLock { counts in
                counts.markerCallbacks += 1
                if !isMain { counts.markerCallbacksOffMainThread += 1 }
                if counts.isFinished { counts.lateWordMarkers += words } else { counts.wordMarkers += words }
            }
        }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        state.withLock { $0.isFinished = true }
    }
}
