import AVFoundation
import Foundation
import Testing

@testable import AnySpeechSynthesizer

/// Tests of what the synthesizer does with the word markers of any model.
@Suite(.timeLimit(.minutes(1)))
struct WordMarkerTests {
    typealias Marker = SynthesizedAudio.WordMarker

    /// A model with three pieces of 1,000 frames at 24 kHz, and a marker for each of three words.
    func model(times: [Double] = [0, 0.05, 0.1]) -> FakeModel {
        var model = FakeModel(pieceCount: 3, pieceLength: 1_000, sampleRate: 24_000)
        let ranges = [0 ..< 3, 4 ..< 7, 8 ..< 13]
        let markers = zip(ranges, times).map { SpeechSynthesisWordMarker(textRange: $0, time: $1) }
        // The model reports the second word before the audio of the word.
        model.markers = [[markers[0], markers[1]], [], [markers[2]]]
        return model
    }

    @Test func aModelWithoutMarkersGivesNone() async throws {
        let synthesizer = SpeechSynthesizer(model: FakeModel())
        let pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: "One two three."))
        #expect(pieces.count == 3)
        #expect(pieces.allSatisfy { $0.wordMarkers == nil })
        #expect(try await synthesizer.synthesize("One two three.").wordMarkers == nil)
    }

    @Test func aModelWithMarkersGivesAnArrayForEveryPiece() async throws {
        var model = FakeModel()
        model.markers = []
        let synthesizer = SpeechSynthesizer(model: model)
        let pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: "One two three."))
        #expect(pieces.map(\.wordMarkers) == [[], [], []])
        #expect(pieces.flatMap { $0.samples.channels[0] } == model.samples)
        #expect(try await synthesizer.synthesize("One two three.").wordMarkers == [])
    }

    @Test func aMarkerIsInThePieceThatHasItsFrame() async throws {
        let model = model()
        let pieces = try await TestAudio.collect(SpeechSynthesizer(model: model).streamSynthesis(of: "One two three."))
        #expect(pieces.map(\.framePosition) == [0, 1_000, 2_000])
        #expect(pieces.flatMap { $0.samples.channels[0] } == model.samples)
        #expect(
            pieces.map(\.wordMarkers) == [
                [Marker(textRange: 0 ..< 3, framePosition: 0)],
                [Marker(textRange: 4 ..< 7, framePosition: 1_200)],
                [Marker(textRange: 8 ..< 13, framePosition: 2_400)],
            ]
        )
    }

    @Test func oneValueHasAllTheMarkers() async throws {
        let text = "One two three."
        let audio = try await SpeechSynthesizer(model: model()).synthesize(text)
        let markers = try #require(audio.wordMarkers)
        #expect(markers.map(\.framePosition) == [0, 1_200, 2_400])
        #expect(markers.map { $0.range(in: text).map { String(text[$0]) } } == ["One", "two", "three"])
    }

    @Test(arguments: [48_000.0, 16_000.0, 44_100.0])
    func markersKeepTheirTimesAfterResampling(sampleRate: Double) async throws {
        let options = SynthesisOptions(sampleRate: sampleRate)
        let synthesizer = SpeechSynthesizer(model: model())
        let pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: "One two three.", options: options))
        let expected = [0, 0.05, 0.1].map { AVAudioFramePosition(($0 * sampleRate).rounded()) }
        #expect(pieces.flatMap { $0.wordMarkers ?? [] }.map(\.framePosition) == expected)
        // The positions of the markers and of the pieces count the same frames.
        let end = try #require(pieces.last.map { $0.framePosition + AVAudioFramePosition($0.samples.frameCount) })
        #expect(end == AVAudioFramePosition((0.125 * sampleRate).rounded()))
        // The model reports no marker late, so each marker is in the piece that has its frame.
        for piece in pieces {
            let frames = piece.framePosition ..< piece.framePosition + AVAudioFramePosition(piece.samples.frameCount)
            #expect((piece.wordMarkers ?? []).allSatisfy { frames.contains($0.framePosition) })
        }
    }

    @Test(arguments: [nil, 48_000.0])
    func markersKeepTheirTimesWhenTheModelChangesItsRate(sampleRate: Double?) async throws {
        // 0.05 s at 24 kHz, 0.1 s at 12 kHz, and 0.05 s at 24 kHz.
        var model = FakeModel()
        model.pieces = [
            AudioSamples(TestAudio.tone(frameCount: 1_200, sampleRate: 24_000), sampleRate: 24_000),
            AudioSamples(TestAudio.tone(frameCount: 1_200, sampleRate: 12_000), sampleRate: 12_000),
            AudioSamples(TestAudio.tone(frameCount: 1_200, sampleRate: 24_000), sampleRate: 24_000),
        ]
        model.markers = [
            [SpeechSynthesisWordMarker(textRange: 0 ..< 3, time: 0.01)],
            [
                SpeechSynthesisWordMarker(textRange: 4 ..< 7, time: 0.05),
                SpeechSynthesisWordMarker(textRange: 8 ..< 9, time: 0.12),
            ],
            [SpeechSynthesisWordMarker(textRange: 10 ..< 13, time: 0.16)],
        ]
        let options = SynthesisOptions(sampleRate: sampleRate)
        let audio = try await SpeechSynthesizer(model: model).synthesize("One two a six.", options: options)
        let rate = sampleRate ?? 24_000
        #expect(audio.samples.sampleRate == rate)
        #expect(audio.samples.frameCount == Int(0.2 * rate))
        let expected = [0.01, 0.05, 0.12, 0.16].map { AVAudioFramePosition(($0 * rate).rounded()) }
        #expect(audio.wordMarkers?.map(\.framePosition) == expected)
    }

    @Test func aMarkerThatTheModelReportsLateIsNotLost() async throws {
        var model = FakeModel(pieceCount: 3, pieceLength: 1_000, sampleRate: 24_000)
        // The model reports the first word after the second piece, and the last word with the end.
        model.markers = [
            [],
            [SpeechSynthesisWordMarker(textRange: 0 ..< 3, time: 0)],
            [],
            [SpeechSynthesisWordMarker(textRange: 4 ..< 7, time: 0.1)],
        ]
        let pieces = try await TestAudio.collect(SpeechSynthesizer(model: model).streamSynthesis(of: "One two."))
        #expect(pieces.flatMap { $0.samples.channels[0] } == model.samples)
        #expect(
            pieces.map(\.wordMarkers) == [
                [Marker(textRange: 0 ..< 3, framePosition: 0)],
                [],
                [Marker(textRange: 4 ..< 7, framePosition: 2_400)],
            ]
        )
    }

    /// An engine can report its first marker after the audio of the word,
    /// when the executor has said until then that it has no markers.
    @Test(arguments: [1, 2, 3])
    func theFirstMarkerThatTheModelReportsLateIsNotLost(pieceCount: Int) async throws {
        var model = FakeModel(pieceCount: pieceCount, pieceLength: 1_000, sampleRate: 24_000)
        // The executor returns `nil` for the markers after its first call, and the first word after its second,
        // which is the call that returns the end when the model has one piece.
        model.markers = [[], [SpeechSynthesisWordMarker(textRange: 0 ..< 3, time: 0)]]
        model.callsWithoutMarkers = 1
        let synthesizer = SpeechSynthesizer(model: model)
        let pieces = try await TestAudio.collect(synthesizer.streamSynthesis(of: "One two."))
        #expect(pieces.flatMap { $0.samples.channels[0] } == model.samples)
        let expected: [[Marker]] = [[Marker(textRange: 0 ..< 3, framePosition: 0)]]
        #expect(pieces.map(\.wordMarkers) == expected + [[Marker]](repeating: [], count: pieceCount - 1))
        #expect(try await synthesizer.synthesize("One two.").wordMarkers == expected[0])
    }

    /// The converter returns the audio of one long piece in several blocks.
    /// The first block does not leave before the call that can report the marker of its first word.
    @Test(arguments: [0, 1])
    func aMarkerThatTheModelReportsOneCallLateIsInThePieceOfItsFrameAtAnotherRate(
        callsWithoutMarkers: Int
    ) async throws {
        var model = FakeModel(pieceCount: 1, pieceLength: 96_000, sampleRate: 24_000)
        model.markers = [
            [],
            [
                SpeechSynthesisWordMarker(textRange: 0 ..< 3, time: 0),
                SpeechSynthesisWordMarker(textRange: 4 ..< 7, time: 3.5),
            ],
        ]
        model.callsWithoutMarkers = callsWithoutMarkers
        var options = SynthesisOptions()
        options.sampleRate = 48_000
        let stream = SpeechSynthesizer(model: model).streamSynthesis(of: "One two.", options: options)
        let pieces = try await TestAudio.collect(stream)
        #expect(pieces.count > 2)
        let markers = pieces.flatMap { $0.wordMarkers ?? [] }
        #expect(markers.map(\.framePosition) == [0, 168_000])
        for piece in pieces {
            let frames = piece.framePosition ..< piece.framePosition + Int64(piece.samples.frameCount)
            #expect(piece.wordMarkers?.allSatisfy { frames.contains($0.framePosition) } == true)
        }
    }

    /// A call that returns no frames can report the marker of the audio before it.
    /// That audio does not wait for a later call, which can take a long time.
    @Test(arguments: [0, 1])
    func aPieceDoesNotWaitForMoreAudioAfterTheCallThatCanReportItsMarker(
        callsWithoutMarkers: Int
    ) async throws {
        var model = FakeModel(pieceCount: 2, pieceLength: 1_000, sampleRate: 24_000)
        model.pieces.insert(AudioSamples([], sampleRate: 24_000), at: 1)
        model.markers = [[], [SpeechSynthesisWordMarker(textRange: 0 ..< 3, time: 0)]]
        model.callsWithoutMarkers = callsWithoutMarkers
        // The third call does not return.
        model.blocksAfter = 2
        let synthesizer = SpeechSynthesizer(model: model)
        let task = Task {
            var iterator = synthesizer.streamSynthesis(of: "One two.").makeAsyncIterator()
            return try await iterator.next()
        }
        let first = try await TestAudio.result(of: task).get()
        #expect(first?.samples.frameCount == 1_000)
        #expect(first?.wordMarkers == [Marker(textRange: 0 ..< 3, framePosition: 0)])
    }

    /// An executor that can report markers later, and reports none, gives the audio with no markers.
    @Test func anExecutorThatReportsNoMarkerAfterAllGivesNone() async throws {
        var model = FakeModel()
        model.markers = []
        model.callsWithoutMarkers = 10
        let pieces = try await TestAudio.collect(SpeechSynthesizer(model: model).streamSynthesis(of: "One two."))
        #expect(pieces.map(\.framePosition) == [0, 1_000, 2_000])
        #expect(pieces.flatMap { $0.samples.channels[0] } == model.samples)
        #expect(pieces.allSatisfy { $0.wordMarkers == nil })
    }

    @Test func aMarkerAfterTheEndOfTheAudioGetsTheLastFrame() async throws {
        var model = FakeModel(pieceCount: 2, pieceLength: 1_000, sampleRate: 24_000)
        model.markers = [
            [
                SpeechSynthesisWordMarker(textRange: 0 ..< 3, time: 5),
                SpeechSynthesisWordMarker(textRange: 4 ..< 5, time: -1),
            ]
        ]
        let pieces = try await TestAudio.collect(SpeechSynthesizer(model: model).streamSynthesis(of: "One a."))
        #expect(
            pieces.map(\.wordMarkers) == [
                [Marker(textRange: 4 ..< 5, framePosition: 0)],
                [Marker(textRange: 0 ..< 3, framePosition: 1_999)],
            ]
        )
    }

    @Test(arguments: [
        SpeechSynthesisWordMarker(textRange: 0 ..< 3, time: .infinity),
        SpeechSynthesisWordMarker(textRange: 0 ..< 3, time: .nan),
        SpeechSynthesisWordMarker(textRange: 0 ..< Int.max, time: 0),
        SpeechSynthesisWordMarker(textRange: 5 ..< 7, time: 0),
        SpeechSynthesisWordMarker(textRange: -2 ..< 3, time: 0),
    ])
    func aMarkerWithNoPlaceIsAnErrorAndNotACrash(marker: SpeechSynthesisWordMarker) async throws {
        var model = FakeModel()
        model.markers = [[marker]]
        // The text has six UTF-16 code units. In pieces, the second sentence has an offset.
        let synthesizer = SpeechSynthesizer(model: model)
        await TestAudio.expectError(.invalidResult, from: Task { try await synthesizer.synthesize("Hello.") })
        let text = AsyncStream<String> { continuation in
            continuation.yield("One. Hello.")
            continuation.finish()
        }
        let stream = synthesizer.streamSynthesis(of: text)
        await TestAudio.expectError(.invalidResult, from: Task { try await TestAudio.collect(stream) })
    }

    @Test func aTimeTooLargeForAFramePositionGetsTheLastFrame() async throws {
        var model = FakeModel(pieceCount: 2, pieceLength: 1_000, sampleRate: 24_000)
        model.markers = [[SpeechSynthesisWordMarker(textRange: 0 ..< 3, time: 1e300)]]
        let audio = try await SpeechSynthesizer(model: model).synthesize("One.")
        #expect(audio.wordMarkers == [Marker(textRange: 0 ..< 3, framePosition: 1_999)])
    }

    @Test func aRangeInComposedTextBecomesARangeInTheOriginalText() {
        // "Cafe" with a combining accent, an emoji, a Hangul syllable in three jamo, and a word.
        let original = "Cafe\u{301} \u{1F600}\u{1112}\u{1161}\u{11AB} one"
        let text = NormalizedText(original)
        #expect(text.string.utf16.elementsEqual("Caf\u{E9} \u{1F600}\u{D55C} one".utf16))
        func word(_ range: Range<Int>) -> String? {
            Marker(textRange: text.originalRange(of: range), framePosition: 0).range(in: original)
                .map { String(original[$0]) }
        }
        #expect(text.originalRange(of: 0 ..< 4) == 0 ..< 5)
        #expect(word(0 ..< 4) == "Cafe\u{301}")
        #expect(word(5 ..< 7) == "\u{1F600}")
        #expect(word(7 ..< 8) == "\u{1112}\u{1161}\u{11AB}")
        #expect(word(9 ..< 12) == "one")
        #expect(word(5 ..< 12) == "\u{1F600}\u{1112}\u{1161}\u{11AB} one")
        // A range inside a character grows to the character. An empty range stays empty.
        #expect(text.originalRange(of: 6 ..< 7) == 6 ..< 8)
        #expect(text.originalRange(of: 9 ..< 9) == 12 ..< 12)
        #expect(text.originalRange(of: 12 ..< 40) == 15 ..< 15)

        // A text that is composed already keeps its ranges.
        let composed = NormalizedText("Caf\u{E9} one")
        #expect(composed.string == "Caf\u{E9} one")
        #expect(composed.originalRange(of: 5 ..< 8) == 5 ..< 8)
    }

    @Test func aMarkersRangeIsInUTF16CodeUnits() {
        let text = "Caf\u{E9} \u{1F600} one"
        // The emoji is two code units, so "one" starts at offset 8.
        let marker = Marker(textRange: 8 ..< 11, framePosition: 0)
        #expect(marker.range(in: text).map { String(text[$0]) } == "one")
        #expect(Marker(textRange: 5 ..< 7, framePosition: 0).range(in: text).map { String(text[$0]) } == "\u{1F600}")
        // A range that ends inside the emoji, or after the text, has no range in the string.
        #expect(Marker(textRange: 5 ..< 6, framePosition: 0).range(in: text) == nil)
        #expect(Marker(textRange: 8 ..< 12, framePosition: 0).range(in: text) == nil)
        #expect(Marker(textRange: 20 ..< 21, framePosition: 0).range(in: text) == nil)
    }

    @Test(arguments: [-1 ..< 0, -2 ..< 3, Int.min ..< 0, Int.min ..< Int.max, Int.min ..< Int.min + 1])
    func aMarkerWithANegativeOffsetHasNoRangeAndDoesNotCrash(textRange: Range<Int>) {
        // Anyone can make a marker, so its range can have any values.
        let marker = Marker(textRange: textRange, framePosition: 0)
        #expect(marker.range(in: "a") == nil)
        #expect(marker.range(in: "") == nil)
    }
}
