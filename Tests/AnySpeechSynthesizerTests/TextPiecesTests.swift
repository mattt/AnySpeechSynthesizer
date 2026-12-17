import AVFoundation
import Foundation
import Synchronization
import Testing

@testable import AnySpeechSynthesizer

/// An error that only a test's text throws.
private struct TextError: Error, Equatable {}

/// Tests of how a text that arrives in pieces is cut.
@Suite struct SentenceSplitterTests {
    typealias Segment = SentenceSplitter.Segment

    /// Gives a text to a splitter in pieces, and returns every segment.
    func segments(of pieces: [String]) -> [Segment] {
        var splitter = SentenceSplitter()
        let segments = pieces.flatMap { splitter.add($0) }
        return segments + splitter.finish()
    }

    @Test func aSentenceIsCompleteWhenTheNextOneStarts() {
        var splitter = SentenceSplitter()
        #expect(splitter.add("Hello world.").isEmpty)
        // Whitespace after a sentence is not the start of the next sentence.
        #expect(splitter.add(" ").isEmpty)
        #expect(splitter.add("How are") == [Segment(text: "Hello world. ", offset: 0)])
        #expect(splitter.add(" you? Fine") == [Segment(text: "How are you? ", offset: 13)])
        #expect(splitter.finish() == [Segment(text: "Fine", offset: 26)])
        #expect(splitter.finish().isEmpty)
    }

    @Test func aNumberThatGrowsIsNotCut() {
        #expect(
            segments(of: ["It costs 3.", "50 today. ", "Buy it."]) == [
                Segment(text: "It costs 3.50 today. ", offset: 0),
                Segment(text: "Buy it.", offset: 21),
            ]
        )
    }

    @Test func theSegmentsAreTheSameForAnyPieces() {
        let text = "One two three. Four five six! Seven? Eight nine\nten. \u{1F600} Eleven."
        let whole = segments(of: [text])
        #expect(whole.map(\.text).joined() == text)
        #expect(whole.count == 6, "\(whole)")
        // The offsets count UTF-16 code units of the text.
        for segment in whole {
            let start = String.Index(utf16Offset: segment.offset, in: text)
            #expect(text[start...].hasPrefix(segment.text))
        }
        #expect(segments(of: text.map { String($0) }) == whole)
        #expect(
            segments(of: text.split(separator: " ", omittingEmptySubsequences: false).map { $0 + " " }).dropLast()
                == whole.dropLast()
        )
    }

    @Test func textThatDoesNotEndASentenceIsCutAtASpace() {
        let words = (0 ..< 200).map { "word\($0)" }
        var splitter = SentenceSplitter()
        var segments: [Segment] = []
        for word in words {
            segments += splitter.add(word + " ")
            // The splitter never keeps more than the limit.
        }
        #expect(segments.count >= 4)
        #expect(segments.allSatisfy { $0.text.count <= SentenceSplitter.maximumLength })
        #expect(segments.allSatisfy { $0.text.count > SentenceSplitter.maximumLength - 10 })
        #expect(segments.allSatisfy { $0.text.hasSuffix(" ") && $0.text.hasPrefix("word") })
        segments += splitter.finish()
        #expect(segments.map(\.text).joined() == words.map { $0 + " " }.joined())
        #expect(zip(segments, segments.dropFirst()).allSatisfy { $0.offset + $0.text.utf16.count == $1.offset })
    }

    @Test func aLongSentenceHasTheSameCutsWhenItArrivesWhole() {
        let letters = String(repeating: "a", count: 650)
        let whole = segments(of: [letters + ". Next"])
        #expect(whole.map(\.text.count) == [300, 300, 52, 4])
        #expect(segments(of: [letters, ". Next"]) == whole)

        // A sentence with spaces is cut at a space, in every sentence of an element.
        let words = (0 ..< 80).map { "word\($0)" }.joined(separator: " ")
        let text = "Short one. \(words). \(words)! Last."
        let cut = segments(of: [text])
        #expect(cut.map(\.text).joined() == text)
        #expect(cut.allSatisfy { $0.text.count <= SentenceSplitter.maximumLength })
        #expect(cut.map(\.text.count) == [295, 297, 296, 225, 5])
        #expect(segments(of: text.map { String($0) }) == cut)
    }

    @Test func theEndOfASentenceWaitsForTheLetterThatFollows() {
        // After an opening bracket, a small letter continues the sentence and a capital letter starts one.
        #expect(segments(of: ["One. (two)."]) == [Segment(text: "One. (two).", offset: 0)])
        #expect(segments(of: ["One. (", "two)."]) == [Segment(text: "One. (two).", offset: 0)])
        let two = [Segment(text: "One. ", offset: 0), Segment(text: "(Two).", offset: 5)]
        #expect(segments(of: ["One. (Two)."]) == two)
        #expect(segments(of: ["One. (", "Two)."]) == two)

        var splitter = SentenceSplitter()
        #expect(splitter.add("One. (").isEmpty)
        #expect(splitter.add("\"").isEmpty)
        #expect(splitter.add("T") == [Segment(text: "One. ", offset: 0)])
        // The end of a line is the end of a sentence, whatever follows.
        #expect(splitter.add("wo.\n") == [])
        #expect(splitter.add("(") == [Segment(text: "(\"Two.\n", offset: 5)])
        // A bracket alone has nothing to speak.
        #expect(splitter.finish().isEmpty)
    }

    @Test(arguments: [
        "One. (two). Three? \"Four,\" he said. It costs 3. 50 or 4.5 dollars. Dr. Smith is here.",
        "First line\nsecond line.\n\n- A list. - Another.\n(end)",
        "Wait... what? Yes! \u{1F600}! No. 3 apples. 4 Pears. \u{4F60}\u{597D}\u{3002}\u{4E16}\u{754C}\u{3002}",
        "A " + String(repeating: "very ", count: 70) + "long sentence. (And) " + String(repeating: "b", count: 310)
            + ". End",
    ])
    func everyCutOfATextInTwoPiecesGivesTheSameSegments(text: String) {
        let whole = segments(of: [text])
        // Each segment is at its offset in the text. A sentence with no letter and no digit is in no segment.
        for segment in whole {
            #expect(text[String.Index(utf16Offset: segment.offset, in: text)...].hasPrefix(segment.text))
        }
        func words(_ text: String) -> String { text.filter { $0.isLetter || $0.isNumber } }
        #expect(words(whole.map(\.text).joined()) == words(text))
        for index in text.indices {
            let parts = [String(text[..<index]), String(text[index...])]
            #expect(segments(of: parts) == whole, "\(parts)")
        }
        #expect(segments(of: text.map { String($0) }) == whole)
    }

    @Test func textWithoutASpaceIsCutAtTheLimit() {
        let segments = segments(of: [String(repeating: "a", count: 650)])
        #expect(segments.map(\.text.count) == [300, 300, 50])
        #expect(segments.map(\.offset) == [0, 300, 600])
    }

    @Test func aSentenceWithNoLetterAndNoDigitIsNotASegment() {
        // The emoji is two UTF-16 code units, so the last sentence starts at offset 9.
        let text = "One. \u{1F600}! Two."
        let expected = [Segment(text: "One. ", offset: 0), Segment(text: "Two.", offset: 9)]
        #expect(segments(of: [text]) == expected)
        #expect(segments(of: text.map { String($0) }) == expected)
        #expect(segments(of: ["\u{1F600}"]).isEmpty)
        #expect(segments(of: ["\u{1F600}! ", "... ", "\u{2014}\n", "?!"]).isEmpty)
        // A digit is spoken, in any script.
        #expect(segments(of: ["7"]) == [Segment(text: "7", offset: 0)])
        #expect(segments(of: ["\u{0663}"]) == [Segment(text: "\u{0663}", offset: 0)])
    }

    @Test func whitespaceIsNotASegment() {
        #expect(segments(of: ["  ", "\n", " "]).isEmpty)
        #expect(segments(of: []).isEmpty)
        // A line with only whitespace is not spoken, and the offset of the text after it counts the line.
        #expect(segments(of: ["  \n One."]) == [Segment(text: " One.", offset: 3)])
    }
}

/// Tests of what the synthesizer does with a text that arrives in pieces, for any model.
@Suite(.timeLimit(.minutes(1)))
struct TextPiecesTests {
    typealias Marker = SynthesizedAudio.WordMarker

    /// A text that a test gives in pieces.
    func text(_ pieces: [String]) -> AsyncStream<String> {
        AsyncStream { continuation in
            for piece in pieces { continuation.yield(piece) }
            continuation.finish()
        }
    }

    /// A model that speaks each text as 100 frames for each UTF-16 code unit, in pieces of 250 frames,
    /// with a marker for the whole text at its first frame.
    func model(sampleRate: Double = 10_000, markers: Bool = true) -> FakeModel {
        var model = FakeModel()
        model.speech = { request in
            let count = request.text.string.utf16.count
            let tone = TestAudio.tone(frameCount: count * 100, sampleRate: sampleRate)
            let pieces = stride(from: 0, to: tone.count, by: 250).map { start in
                AudioSamples(Array(tone[start ..< min(start + 250, tone.count)]), sampleRate: sampleRate)
            }
            return (pieces, markers ? [[SpeechSynthesisWordMarker(textRange: 0 ..< count, time: 0)]] : nil)
        }
        return model
    }

    @Test func eachSentenceIsOneRunWithTheSameVoiceAndOptions() async throws {
        let model = model()
        let options = SynthesisOptions(rate: 1.5, volume: 0.5)
        let voice = SpeechSynthesizer.Voice(id: "two")
        let stream = SpeechSynthesizer(model: model)
            .streamSynthesis(of: text(["One t", "wo. Thr", "ee four.", " Five"]), voice: voice, options: options)
        _ = try await TestAudio.collect(stream)

        #expect(model.log.requests.map(\.text.string) == ["One two. ", "Three four. ", "Five"])
        #expect(model.log.requests.allSatisfy { $0.voice == voice && $0.options == options })
        #expect(model.log.requests.allSatisfy { $0.delivery == .incremental })
        #expect(model.log.released == 3)
    }

    /// A model as ``model(sampleRate:markers:)`` that speaks up to a number of waiting sentences in one run.
    struct JoiningModel: SpeechSynthesisModel, SentenceJoiningModel {
        var base: FakeModel
        var maximumSentencesPerRun: Int

        var availability: Availability<FakeModel.UnavailableReason> { base.availability }
        var capabilities: SpeechSynthesisCapabilities { base.capabilities }
        var attribution: String? { base.attribution }
        func assetInstallationRequest() async throws -> AssetInstallationRequest? {
            try await base.assetInstallationRequest()
        }
        func voices() async throws -> [SpeechSynthesizer.Voice] { try await base.voices() }
        func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
            try await base.makeExecutor(for: request)
        }
    }

    @Test func sentencesThatWaitTogetherAreOneRunUpToTheLimitOfTheModel() async throws {
        let base = model()
        let joining = JoiningModel(base: base, maximumSentencesPerRun: 3)
        // The first element has four complete sentences and the start of a fifth.
        let pieces = ["One. Two. Three. Four. Fi", "ve. Six."]
        _ = try await TestAudio.collect(SpeechSynthesizer(model: joining).streamSynthesis(of: text(pieces)))
        // "Five." is complete only when "Six" starts, so it is alone in its run: the run does not wait for "Six.".
        #expect(base.log.requests.map(\.text.string) == ["One. Two. Three. ", "Four. ", "Five. ", "Six."])
        #expect(base.log.requests.allSatisfy { $0.delivery == .incremental })

        // A model that does not join gets one sentence in each run, as before.
        let plain = model()
        _ = try await TestAudio.collect(SpeechSynthesizer(model: plain).streamSynthesis(of: text(pieces)))
        #expect(
            plain.log.requests.map(\.text.string) == ["One. ", "Two. ", "Three. ", "Four. ", "Five. ", "Six."]
        )
    }

    @Test func aRunDoesNotWaitForASentenceThatHasNotArrived() async throws {
        let base = model(markers: false)
        let (text, continuation) = AsyncStream.makeStream(of: String.self)
        let stream = SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 3))
            .streamSynthesis(of: text)
        let (audio, audioContinuation) = AsyncStream.makeStream(of: SynthesizedAudio.self)
        let reader = Task {
            for try await piece in stream { audioContinuation.yield(piece) }
            audioContinuation.finish()
        }
        continuation.yield("One. Two. Th")

        // The two complete sentences are one run, and all of its audio arrives while the text is open:
        // 10 code units are 1000 frames.
        let first = Task<Int, any Error> {
            var count = 0
            for await piece in audio {
                count += piece.samples.frameCount
                if count >= 1_000 { break }
            }
            return count
        }
        #expect(try await TestAudio.result(of: first).get() == 1_000)
        #expect(base.log.requests.map(\.text.string) == ["One. Two. "])

        continuation.yield("ree.")
        continuation.finish()
        _ = try await TestAudio.result(of: reader).get()
        #expect(base.log.requests.map(\.text.string) == ["One. Two. ", "Three."])
    }

    @Test func joinedSentencesHaveNoMoreCharactersThanOneSegment() async throws {
        let base = model(markers: false)
        let long = "Word " + String(repeating: "word ", count: 38) + "end. "
        #expect(long.count == 200)
        let pieces = ["Short. " + long + long + "Last one. Then. Done."]
        _ = try await TestAudio.collect(
            SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 3))
                .streamSynthesis(of: text(pieces))
        )
        let texts = base.log.requests.map(\.text.string)
        #expect(texts == ["Short. " + long, long + "Last one. Then. ", "Done."])
        #expect(texts.allSatisfy { $0.count <= SentenceSplitter.maximumLength })
    }

    @Test(arguments: [nil, 48_000.0])
    func joinedSentencesKeepTheTimelineAndThePlacesOfTheMarkers(sampleRate: Double?) async throws {
        let base = model()
        // The emoji sentence is not spoken, so "Three." does not follow "Two. " in the text and starts a run.
        let whole = "One. Two. \u{1F600}! Three. Four. Five. Six. Seven."
        let stream = SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 3)).streamSynthesis(
            of: text([whole]),
            options: SynthesisOptions(sampleRate: sampleRate)
        )
        let pieces = try await TestAudio.collect(stream)
        // The last sentence is complete only when the text ends, so the run of "Six. " does not wait for it.
        let runs = ["One. Two. ", "Three. Four. Five. ", "Six. ", "Seven."]
        #expect(base.log.requests.map(\.text.string) == runs)

        let rate = sampleRate ?? 10_000
        var position: AVAudioFramePosition = 0
        for piece in pieces {
            #expect(piece.framePosition == position)
            position += AVAudioFramePosition(piece.samples.frameCount)
        }
        // 40 code units are spoken, at 100 frames of the model for each.
        #expect(position == AVAudioFramePosition(0.4 * rate))

        // The marker of each run has the range of the run in the whole text and the frame where the run starts.
        let markers = pieces.flatMap { $0.wordMarkers ?? [] }
        #expect(markers.map { $0.range(in: whole).map { String(whole[$0]) } } == runs)
        #expect(markers.map(\.textRange) == [0 ..< 10, 14 ..< 33, 33 ..< 38, 38 ..< 44])
        #expect(
            markers.map(\.framePosition)
                == [0, 0.1, 0.29, 0.34].map { AVAudioFramePosition(($0 * rate).rounded()) }
        )
    }

    @Test(arguments: [nil, 48_000.0, 8_000.0])
    func theSpeechIsOneTimeline(sampleRate: Double?) async throws {
        let model = model()
        let stream = SpeechSynthesizer(model: model).streamSynthesis(
            of: text(["One two. ", "Three four. Five"]),
            options: SynthesisOptions(sampleRate: sampleRate)
        )
        let pieces = try await TestAudio.collect(stream)
        let rate = sampleRate ?? 10_000

        // The pieces follow each other, at one rate, for the length of the three runs: 25 code units.
        #expect(pieces.allSatisfy { $0.samples.sampleRate == rate })
        var position: AVAudioFramePosition = 0
        for piece in pieces {
            #expect(piece.framePosition == position)
            position += AVAudioFramePosition(piece.samples.frameCount)
        }
        #expect(position == AVAudioFramePosition(0.25 * rate))

        // A marker's range is in the whole text, and its frame is where its run starts in the whole speech.
        let expected = [(0 ..< 9, 0.0), (9 ..< 21, 0.09), (21 ..< 25, 0.21)].map { range, time in
            Marker(textRange: range, framePosition: AVAudioFramePosition((time * rate).rounded()))
        }
        #expect(pieces.flatMap { $0.wordMarkers ?? [] } == expected)
        let whole = "One two. Three four. Five"
        #expect(
            expected.map { $0.range(in: whole).map { String(whole[$0]) } } == ["One two. ", "Three four. ", "Five"]
        )
        // The model reports no marker late, so each marker is in the piece that has its frame.
        for piece in pieces {
            let frames = piece.framePosition ..< piece.framePosition + AVAudioFramePosition(piece.samples.frameCount)
            #expect((piece.wordMarkers ?? []).allSatisfy { frames.contains($0.framePosition) })
        }
    }

    @Test func theAudioIsTheAudioOfTheRunsInOrder() async throws {
        let model = model(markers: false)
        let pieces = try await TestAudio.collect(
            SpeechSynthesizer(model: model).streamSynthesis(of: text(["One. Two. ", "Three."]))
        )
        #expect(pieces.allSatisfy { $0.wordMarkers == nil })
        let expected = [5, 5, 6].flatMap { TestAudio.tone(frameCount: $0 * 100, sampleRate: 10_000) }
        #expect(pieces.flatMap { $0.samples.channels[0] } == expected)
    }

    @Test(arguments: [true, false])
    func aSentenceIsSpokenBeforeTheTextEnds(markers: Bool) async throws {
        let (text, continuation) = AsyncStream.makeStream(of: String.self)
        let stream = SpeechSynthesizer(model: model(markers: markers)).streamSynthesis(of: text)
        let (audio, audioContinuation) = AsyncStream.makeStream(of: SynthesizedAudio.self)
        let reader = Task {
            for try await piece in stream { audioContinuation.yield(piece) }
            audioContinuation.finish()
        }
        continuation.yield("One. Tw")

        // All the audio of the first sentence arrives while the text is open: 5 code units are 500 frames.
        let first = Task<Int, any Error> {
            var count = 0
            for await piece in audio {
                count += piece.samples.frameCount
                if count >= 500 { break }
            }
            return count
        }
        #expect(try await TestAudio.result(of: first).get() == 500)

        continuation.yield("o.")
        continuation.finish()
        _ = try await TestAudio.result(of: reader).get()
    }

    @Test func aSentenceWithNoWordIsSkippedAndTheMarkersAfterItKeepTheirPlaces() async throws {
        let model = model()
        let whole = "One. \u{1F600}! Two."
        let stream = SpeechSynthesizer(model: model).streamSynthesis(of: text(["One. \u{1F600}", "! Two."]))
        let pieces = try await TestAudio.collect(stream)
        #expect(model.log.requests.map(\.text.string) == ["One. ", "Two."])
        // The speech is the two sentences, one after the other: 9 code units are 900 frames.
        #expect(pieces.reduce(0) { $0 + $1.samples.frameCount } == 900)
        let markers = pieces.flatMap { $0.wordMarkers ?? [] }
        #expect(markers.map(\.framePosition) == [0, 500])
        #expect(markers.map { $0.range(in: whole).map { String(whole[$0]) } } == ["One. ", "Two."])
    }

    @Test(arguments: [[], ["  ", "\n"], ["\u{1F600}"], ["\u{1F600}! ", "... \u{1F600}", "\n?"]])
    func aTextWithNothingToSpeakIsAnError(pieces: [String]) async throws {
        let model = model()
        let stream = SpeechSynthesizer(model: model).streamSynthesis(of: text(pieces))
        await TestAudio.expectError(.invalidText, from: Task { try await TestAudio.collect(stream) })
        #expect(model.log.requests.isEmpty)
    }

    @Test func anErrorOfTheTextEndsTheStreamAfterTheAudioBeforeIt() async throws {
        let text = AsyncThrowingStream<String, any Error> { continuation in
            continuation.yield("One. Two")
            continuation.finish(throwing: TextError())
        }
        let model = model()
        var iterator = SpeechSynthesizer(model: model).streamSynthesis(of: text).makeAsyncIterator()
        var frameCount = 0
        let error = await #expect(throws: TextError.self) {
            while let piece = try await iterator.next() { frameCount += piece.samples.frameCount }
        }
        #expect(error == TextError())
        #expect(frameCount == 500)
        #expect(model.log.requests.map(\.text.string) == ["One. "])
        #expect(try await iterator.next() == nil)
    }

    /// A model as ``model(sampleRate:markers:)``, which reports a second marker for each text,
    /// 0.1 ms before the end of the text's audio, with the end of the audio.
    func modelWithLateMarkers() -> FakeModel {
        var model = FakeModel()
        model.speech = { request in
            let count = request.text.string.utf16.count
            let tone = TestAudio.tone(frameCount: count * 100, sampleRate: 10_000)
            let pieces = stride(from: 0, to: tone.count, by: 250).map { start in
                AudioSamples(Array(tone[start ..< min(start + 250, tone.count)]), sampleRate: 10_000)
            }
            var markers = [[SpeechSynthesisWordMarker]](repeating: [], count: pieces.count + 1)
            markers[0] = [SpeechSynthesisWordMarker(textRange: 0 ..< 1, time: 0)]
            markers[pieces.count] = [
                SpeechSynthesisWordMarker(textRange: 1 ..< 2, time: Double(count) / 100 - 0.0001)
            ]
            return (pieces, markers)
        }
        return model
    }

    @Test(arguments: [10_000.0, 48_000.0, 8_000.0])
    func allTheAudioOfASentenceArrivesBeforeAnErrorOfTheText(sampleRate: Double) async throws {
        let text = AsyncThrowingStream<String, any Error> { continuation in
            continuation.yield("One. Two")
            continuation.finish(throwing: TextError())
        }
        let stream = SpeechSynthesizer(model: modelWithLateMarkers())
            .streamSynthesis(of: text, options: SynthesisOptions(sampleRate: sampleRate))
        var iterator = stream.makeAsyncIterator()
        var frameCount = 0
        var markers: [Marker] = []
        await #expect(throws: TextError.self) {
            while let piece = try await iterator.next() {
                frameCount += piece.samples.frameCount
                markers += piece.wordMarkers ?? []
            }
        }
        // The sentence is 0.05 s. A converter keeps none of it for the text that follows.
        #expect(frameCount == Int(0.05 * sampleRate))
        #expect(markers.map(\.framePosition) == [0, AVAudioFramePosition((0.0499 * sampleRate).rounded())])
    }

    @Test(arguments: [10_000.0, 48_000.0, 8_000.0])
    func aMarkerAtTheEndOfASentenceKeepsItsTime(sampleRate: Double) async throws {
        let stream = SpeechSynthesizer(model: modelWithLateMarkers())
            .streamSynthesis(of: text(["One. ", "Two. "]), options: SynthesisOptions(sampleRate: sampleRate))
        let pieces = try await TestAudio.collect(stream)
        let expected = [0, 0.0499, 0.05, 0.0999].map { AVAudioFramePosition(($0 * sampleRate).rounded()) }
        #expect(pieces.flatMap { $0.wordMarkers ?? [] }.map(\.framePosition) == expected)
        #expect(pieces.reduce(0) { $0 + $1.samples.frameCount } == Int(0.1 * sampleRate))
        // Each marker is in the piece that has its frame.
        for piece in pieces {
            let range = piece.framePosition ..< piece.framePosition + AVAudioFramePosition(piece.samples.frameCount)
            #expect((piece.wordMarkers ?? []).allSatisfy { range.contains($0.framePosition) })
        }
    }

    @Test func aSentenceWithNoAudioIsAnError() async throws {
        var model = model()
        let speech = try #require(model.speech)
        model.speech = { request in request.text.string.hasPrefix("Two") ? ([], nil) : speech(request) }
        var iterator = SpeechSynthesizer(model: model).streamSynthesis(of: text(["One. Two. Three."]))
            .makeAsyncIterator()
        var frameCount = 0
        let error = await #expect(throws: SpeechSynthesisError.self) {
            while let piece = try await iterator.next() { frameCount += piece.samples.frameCount }
        }
        #expect(error?.kind == .invalidResult)
        #expect(frameCount == 500)
        #expect(model.log.requests.count == 2)
    }

    @Test func eachSentenceSaysWhetherItHasMarkers() async throws {
        var model = model()
        let speech = try #require(model.speech)
        model.speech = { request in
            let marked = speech(request)
            return request.text.string.hasPrefix("Two") ? (marked.pieces, nil) : marked
        }
        let pieces = try await TestAudio.collect(
            SpeechSynthesizer(model: model).streamSynthesis(of: text(["One. Two. Three."]))
        )
        // The sentences are 500, 500, and 600 frames, in pieces of 250 frames.
        #expect(pieces.map { $0.wordMarkers?.count } == [1, 0, nil, nil, 1, 0, 0])
        #expect(pieces.flatMap { $0.wordMarkers ?? [] }.map(\.textRange) == [0 ..< 5, 10 ..< 16])
    }

    @Test func anErrorOfTheModelEndsTheStream() async throws {
        let model = model()
        let stream = SpeechSynthesizer(model: model)
            .streamSynthesis(of: text(["One. Two."]), voice: SpeechSynthesizer.Voice(id: "nobody"))
        await TestAudio.expectError(.voiceNotFound, from: Task { try await TestAudio.collect(stream) })
        #expect(model.log.requests.count == 1)
    }

    @Test func cancellationEndsAWaitForText() async throws {
        let (text, continuation) = AsyncStream.makeStream(of: String.self)
        let model = model()
        let stream = SpeechSynthesizer(model: model).streamSynthesis(of: text)
        let (audio, audioContinuation) = AsyncStream.makeStream(of: SynthesizedAudio.self)
        let reader = Task {
            for try await piece in stream { audioContinuation.yield(piece) }
        }
        continuation.yield("One. Tw")
        // Wait for the audio of the first sentence, so that the stream waits for more text.
        let first = Task<Int, any Error> {
            var count = 0
            for await piece in audio {
                count += piece.samples.frameCount
                if count >= 500 { break }
            }
            return count
        }
        _ = await TestAudio.result(of: first)
        try await TestAudio.wait { model.log.released == 1 }

        reader.cancel()
        let result = await TestAudio.result(of: reader)
        #expect(throws: CancellationError.self) { try result.get() }
        #expect(model.log.requests.count == 1)
        continuation.finish()
    }

    @Test func aCancelledStreamThrowsCancellationWhateverTheTextThrows() async throws {
        let text = CancelledURLText()
        let stream = SpeechSynthesizer(model: model()).streamSynthesis(of: text)
        let reader = Task { try await TestAudio.collect(stream) }
        try await TestAudio.wait { text.waits.value.withLock { $0 } == 1 }
        reader.cancel()
        let result = await TestAudio.result(of: reader)
        #expect(throws: CancellationError.self) { try result.get() }
    }

    @Test func eachIterationReadsTheTextAgain() async throws {
        let model = model()
        let stream = SpeechSynthesizer(model: model).streamSynthesis(of: ["One. ", "Two."].async)
        let first = try await TestAudio.collect(stream)
        let second = try await TestAudio.collect(stream)
        #expect(first == second)
        #expect(model.log.requests.map(\.text.string) == ["One. ", "Two.", "One. ", "Two."])
    }

    @Test func playbackPlaysEveryFrameOfATextInPieces() async throws {
        let stream = SpeechSynthesizer(model: model()).streamSynthesis(of: text(["One. ", "Two. Three."]))
        let output = FakeOutput(.plays)
        let play = Task { try await SpeechPlayer.play(stream, through: output) }
        _ = try await TestAudio.result(of: play).get()
        #expect(output.scheduled.reduce(0, +) == 1_600)
        #expect(output.sampleRate == 10_000)
    }
}

/// A text that never arrives, and that throws `URLError.cancelled` when its task is cancelled, as a network read does.
private struct CancelledURLText: AsyncSequence, Sendable {
    typealias Element = String
    final class Counter: Sendable {
        let value = Mutex(0)
    }

    let waits = Counter()

    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(waits: waits) }

    struct AsyncIterator: AsyncIteratorProtocol {
        let waits: Counter

        mutating func next() async throws -> String? {
            waits.value.withLock { $0 += 1 }
            do {
                try await Task.sleep(for: .seconds(3_600))
            } catch {
                throw URLError(.cancelled)
            }
            return nil
        }
    }
}

/// A sequence that can be iterated more than once, for a test.
private struct ArraySequence: AsyncSequence, Sendable {
    typealias Element = String
    let elements: [String]

    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(elements: elements[...]) }

    struct AsyncIterator: AsyncIteratorProtocol {
        var elements: ArraySlice<String>
        mutating func next() async -> String? { elements.popFirst() }
    }
}

extension Array where Element == String {
    /// The elements as an asynchronous sequence that each iteration reads from its start.
    fileprivate var async: ArraySequence { ArraySequence(elements: self) }
}
