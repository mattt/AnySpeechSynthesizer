import AVFoundation
import Foundation
import Synchronization
import Testing

@testable import AnySpeechSynthesizer

/// An error that only a test's text throws.
private struct TextError: Error, Equatable {}

/// A gate that holds the calls to an executor until a test opens it.
private final class Gate: Sendable {
    private let isOpen = Mutex(false)
    private let signals: AsyncStream<Void>
    private let continuation: AsyncStream<Void>.Continuation

    init() {
        (signals, continuation) = AsyncStream.makeStream(of: Void.self)
    }

    /// Returns when the gate is open, or throws when the task is cancelled.
    func pass() async throws {
        if isOpen.withLock({ $0 }) { return }
        for await _ in signals { break }
        try Task.checkCancellation()
    }

    func open() {
        isOpen.withLock { $0 = true }
        continuation.yield()
    }
}

/// An executor whose calls wait at a gate.
private final class GatedExecutor: SpeechSynthesisExecutor {
    let base: any SpeechSynthesisExecutor
    let gate: Gate

    init(base: any SpeechSynthesisExecutor, gate: Gate) {
        self.base = base
        self.gate = gate
    }

    func next() async throws -> AudioSamples? {
        try await gate.pass()
        return try await base.next()
    }

    func takeWordMarkers() -> [SpeechSynthesisWordMarker]? { base.takeWordMarkers() }
}

/// A text whose reader gets no element and no end until a test releases it, also when its task is cancelled.
private struct StubbornText: AsyncSequence, Sendable {
    typealias Element = String

    let requests = Shared(0)
    let isReleased = Shared(false)

    struct AsyncIterator: AsyncIteratorProtocol {
        let requests: Shared<Int>
        let isReleased: Shared<Bool>

        mutating func next() async throws -> String? {
            requests.add(1)
            while !isReleased.value { try? await Task.sleep(for: .milliseconds(5)) }
            return nil
        }
    }

    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(requests: requests, isReleased: isReleased) }
}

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

    @Test func sentencesWithNoLetterAreCompleteBeforeTheTextEnds() {
        // After "!", a digit starts the next sentence as a letter does.
        let piece = String(repeating: "1! ", count: 100)
        var splitter = SentenceSplitter()
        var segments: [Segment] = []
        for _ in 0 ..< 10 {
            let new = splitter.add(piece)
            #expect(new.count >= 99)
            segments += new
        }
        segments += splitter.finish()
        #expect(segments.count == 1_000)
        #expect(segments.dropLast().allSatisfy { $0.text == "1! " })
        #expect(segments.map(\.offset) == Array(stride(from: 0, to: 3_000, by: 3)))
        #expect(self.segments(of: [String(repeating: piece, count: 10)]) == segments)

        // After a full stop, a number can still continue the sentence, until the next full stop shows that it did not.
        #expect(splitter.add("1. 2").isEmpty)
        #expect(splitter.add(". 3") == [Segment(text: "1. ", offset: 3_000)])
        // The end of the text makes the ends of the sentences that remain certain.
        #expect(splitter.finish() == [Segment(text: "2. ", offset: 3_003), Segment(text: "3", offset: 3_006)])
    }

    @Test func textThatWaitsForTheEndOfASentenceHasALimit() {
        // No letter follows the full stop, so its sentence never becomes certain.
        let pieces = ["One. "] + (0 ..< 2_000).map { "\($0) " }
        var splitter = SentenceSplitter()
        var segments: [Segment] = []
        for piece in pieces {
            segments += splitter.add(piece)
            #expect(splitter.waitingUnitCount <= SentenceSplitter.maximumLength)
        }
        #expect(segments.count >= 25)
        #expect(segments.first?.text.hasPrefix("One. 0 1 2 ") == true)
        #expect(segments.allSatisfy { $0.text.count <= SentenceSplitter.maximumLength && $0.text.hasSuffix(" ") })
        segments += splitter.finish()
        #expect(segments.map(\.text).joined() == pieces.joined())
        #expect(self.segments(of: [pieces.joined()]) == segments)
        #expect(self.segments(of: pieces.joined().map { String($0) }) == segments)
    }

    @Test func aCharacterWithoutEndDoesNotMakeTheTextThatWaitsLonger() {
        // One letter with 10,000 combining marks is one character.
        let marks = String(repeating: "\u{301}", count: 10_000)
        let text = "Go. a" + marks + " End."
        #expect(text.count < 20)
        var splitter = SentenceSplitter()
        var segments: [Segment] = []
        for scalar in text.unicodeScalars {
            segments += splitter.add(String(scalar))
            #expect(splitter.waitingUnitCount <= SentenceSplitter.maximumUnitCount + 2)
        }
        segments += splitter.finish()
        // The splitter stops at the character, and returns no part of it and no text after it.
        #expect(segments == [Segment(text: "Go. ", offset: 0)])
        #expect(splitter.failure?.kind == .invalidText)
        #expect(self.segments(of: [text]) == segments)
    }

    @Test func aCutAtTheLimitIsNotInsideAWholeString() {
        let tokens = ["<s>", "<|im_end|>"]
        func segments(of pieces: [String]) -> [Segment] {
            var splitter = SentenceSplitter(wholeStrings: tokens)
            let segments = pieces.flatMap { splitter.add($0) }
            return segments + splitter.finish()
        }
        // The case of the review: the limit of 300 characters is inside the token.
        let text = String(repeating: "a", count: 298) + "<s>" + "bbb"
        #expect(self.segments(of: [text]).map(\.text.count) == [300, 4])
        #expect(segments(of: [text]).map(\.text.count) == [301, 3])
        #expect(segments(of: [text]).map(\.offset) == [0, 301])

        // The limit is at each place before a token, inside it, and after it, and the text arrives in any two pieces.
        for token in tokens {
            for count in 288 ... 301 {
                let text = String(repeating: "a", count: count) + token + String(repeating: "b", count: 310)
                let whole = segments(of: [text])
                #expect(whole.map(\.text).joined() == text)
                #expect(whole.count { $0.text.contains(token) } == 1, "\(count) \(token)")
                #expect(whole.allSatisfy { $0.text.count < SentenceSplitter.maximumLength + token.count })
                let isSame = text.indices.allSatisfy { index in
                    segments(of: [String(text[..<index]), String(text[index...])]) == whole
                }
                #expect(isSame, "\(count) \(token)")
                #expect(segments(of: text.map { String($0) }) == whole)
            }
        }
        // A cut after whitespace is never inside a token, so it does not wait for the text after it.
        var splitter = SentenceSplitter(wholeStrings: tokens)
        #expect(splitter.add(String(repeating: "word ", count: 60) + "x").count == 1)
        // The start of a token at the end of the text is not a token.
        #expect(segments(of: [String(repeating: "a", count: 299) + "<s"]).map(\.text.count) == [300, 1])
    }

    @Test func aCutAtTheLimitWaitsOnlyForTextThatCanCompleteAWholeString() {
        let tokens = ["<s>", "<|im_end|>", "<|execute_start|>"]
        // No token can be across the cut, so the cut does not wait for more text.
        var digits = SentenceSplitter(wholeStrings: tokens)
        #expect(digits.add(String(repeating: "1", count: 301)).map(\.text.count) == [300])
        var bracket = SentenceSplitter(wholeStrings: tokens)
        #expect(bracket.add(String(repeating: "a", count: 298) + "<x>").map(\.text.count) == [300])

        // The start of a token before the cut waits for the text that completes the token or does not.
        var splitter = SentenceSplitter(wholeStrings: tokens)
        #expect(splitter.add(String(repeating: "a", count: 299) + "<|e").isEmpty)
        #expect(splitter.add("xecute_star").isEmpty)
        // The character after the token shows that the token's end is the end of a character.
        #expect(splitter.add("t|>").isEmpty)
        #expect(splitter.add("b").map(\.text.count) == [299 + 17])
        var other = SentenceSplitter(wholeStrings: tokens)
        #expect(other.add(String(repeating: "a", count: 299) + "<|e").isEmpty)
        #expect(other.add("n").map(\.text.count) == [300])
    }

    /// Whether each segment starts and ends between two characters of the text,
    /// so that a word marker for all of a segment has a range in the text.
    func areBetweenCharacters(_ segments: [Segment], of text: String) -> Bool {
        segments.allSatisfy { segment in
            let range = segment.offset ..< segment.offset + segment.text.utf16.count
            return SynthesizedAudio.WordMarker(textRange: range, framePosition: 0).range(in: text) != nil
        }
    }

    @Test func aCharacterThatIsLongerThanTheLimitIsNotCut() {
        // One letter with 2,400 combining marks is one character of 2,401 UTF-16 code units.
        let text = "Go. a" + String(repeating: "\u{301}", count: SentenceSplitter.maximumUnitCount) + " end."
        var splitter = SentenceSplitter()
        let segments = splitter.add(text) + splitter.finish()
        #expect(areBetweenCharacters(segments, of: text))
        #expect(segments == [Segment(text: "Go. ", offset: 0)])
        #expect(splitter.failure?.kind == .invalidText)

        // The limit itself is not too long.
        let longest = "Go. a" + String(repeating: "\u{301}", count: SentenceSplitter.maximumUnitCount - 1) + " end."
        var other = SentenceSplitter()
        let all = other.add(longest) + other.finish()
        #expect(all.map(\.text).joined() == longest)
        #expect(other.failure == nil)
    }

    @Test func aCutAfterAWholeStringIsNotInsideACharacter() {
        func segments(of pieces: [String]) -> [Segment] {
            var splitter = SentenceSplitter(wholeStrings: ["<s>"])
            let segments = pieces.flatMap { splitter.add($0) }
            return segments + splitter.finish()
        }
        // The mark after the token makes one character with the last character of the token.
        for tail in ["", "b", " b", String(repeating: "b", count: 310)] {
            let text = String(repeating: "a", count: 298) + "<s>\u{301}" + tail
            let whole = segments(of: [text])
            #expect(areBetweenCharacters(whole, of: text))
            #expect(whole.map(\.text).joined() == text)
            #expect(segments(of: text.unicodeScalars.map { String($0) }) == whole)
        }
        // The token is complete at the end of the text that has arrived. The next piece can still have a mark.
        var splitter = SentenceSplitter(wholeStrings: ["<s>"])
        #expect(splitter.add(String(repeating: "a", count: 298) + "<s>").isEmpty)
        #expect(splitter.add("b").map(\.text.count) == [301])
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
        /// A gate at which every call to an executor waits, or `nil` for calls that do not wait.
        fileprivate var gate: Gate?

        var availability: Availability<FakeModel.UnavailableReason> { base.availability }
        var capabilities: SpeechSynthesisCapabilities { base.capabilities }
        var attribution: String? { base.attribution }
        func assetInstallationRequest() async throws -> AssetInstallationRequest? {
            try await base.assetInstallationRequest()
        }
        func voices() async throws -> [SpeechSynthesizer.Voice] { try await base.voices() }
        func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
            let executor = try await base.makeExecutor(for: request)
            return gate.map { GatedExecutor(base: executor, gate: $0) } ?? executor
        }
    }

    /// A model that makes a state for each stream, and records the state that each executor gets.
    struct StatefulModel: SpeechSynthesisModel, StreamStateModel {
        final class State: Sendable {}

        var base: FakeModel
        /// The states that the model made, and the state of each executor, in order.
        let made = Shared<[State]>([])
        let given = Shared<[State?]>([])

        var availability: Availability<FakeModel.UnavailableReason> { base.availability }
        var capabilities: SpeechSynthesisCapabilities { base.capabilities }
        var attribution: String? { base.attribution }
        func assetInstallationRequest() async throws -> AssetInstallationRequest? {
            try await base.assetInstallationRequest()
        }
        func voices() async throws -> [SpeechSynthesizer.Voice] { try await base.voices() }
        func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
            given.update { $0.append(nil) }
            return try await base.makeExecutor(for: request)
        }
        func makeStreamState() -> any Sendable {
            let state = State()
            made.update { $0.append(state) }
            return state
        }
        func makeExecutor(
            for request: SpeechSynthesisRequest,
            streamState: any Sendable
        ) async throws -> any SpeechSynthesisExecutor {
            given.update { $0.append(streamState as? State) }
            return try await base.makeExecutor(for: request)
        }
    }

    /// The executors of one stream get one state, and another stream gets another state.
    @Test func executorsOfOneStreamShareTheStateOfTheModel() async throws {
        let model = StatefulModel(base: model())
        let synthesizer = SpeechSynthesizer(model: model)
        let text = AsyncStream<String> { continuation in
            for piece in ["One. Two. ", "Three."] { continuation.yield(piece) }
            continuation.finish()
        }
        _ = try await TestAudio.collect(synthesizer.streamSynthesis(of: text))
        #expect(model.base.log.requests.map(\.text.string) == ["One. ", "Two. ", "Three."])
        #expect(model.made.value.count == 1)
        #expect(model.given.value.count == 3)
        #expect(model.given.value.allSatisfy { $0 === model.made.value[0] })

        // A text that the caller gives whole is a stream of one executor, with a state of its own.
        _ = try await TestAudio.collect(synthesizer.streamSynthesis(of: "Four."))
        #expect(model.made.value.count == 2)
        #expect(model.given.value.count == 4)
        #expect(model.given.value[3] === model.made.value[1])
        #expect(model.made.value[0] !== model.made.value[1])
    }

    @Test func sentencesThatWaitTogetherAreOneRunUpToTheLimitOfTheModel() async throws {
        let base = model()
        let joining = JoiningModel(base: base, maximumSentencesPerRun: 3)
        // The first element has four complete sentences and the start of a fifth.
        let pieces = ["One. Two. Three. Four. Fi", "ve. Six."]
        let (open, continuation) = AsyncStream.makeStream(of: String.self)
        let stream = SpeechSynthesizer(model: joining).streamSynthesis(of: open)
        let reader = Task { try await TestAudio.collect(stream) }
        continuation.yield(pieces[0])
        try await TestAudio.wait { base.log.requests.count == 2 }
        continuation.yield(pieces[1])
        try await TestAudio.wait { base.log.requests.count == 3 }
        continuation.finish()
        _ = try await TestAudio.result(of: reader).get()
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
        let (open, continuation) = AsyncStream.makeStream(of: String.self)
        let stream = SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 3)).streamSynthesis(
            of: open,
            options: SynthesisOptions(sampleRate: sampleRate)
        )
        let reader = Task { try await TestAudio.collect(stream) }
        continuation.yield(whole)
        try await TestAudio.wait { base.log.requests.count == 3 }
        continuation.finish()
        let pieces = try await TestAudio.result(of: reader).get()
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

    // MARK: Text that is read during a run

    /// A text that a test gives in pieces, with the count of the elements that the synthesizer asked for.
    private func countingText() -> (
        text: CountingText, continuation: AsyncThrowingStream<String, any Error>.Continuation
    ) {
        let (base, continuation) = AsyncThrowingStream.makeStream(of: String.self)
        return (CountingText(base: base), continuation)
    }

    /// Starts a task whose readers of text report their events.
    private func observed<Success: Sendable>(
        _ events: Shared<[TextReadAhead.Event]>,
        _ body: @escaping @Sendable () async throws -> Success
    ) -> Task<Success, any Error> {
        TextReadAhead.$observer.withValue({ event in events.update { $0.append(event) } }) {
            Task { try await body() }
        }
    }

    @Test func emptyElementsDuringARunAreNotKeptAndDoNotKeepTheReaderBusy() async throws {
        let base = model(markers: false)
        let gate = Gate()
        // The text gives a sentence, then empty elements without end until the test lets it go on,
        // then two sentences, and then it fails.
        // The first empty element comes when the first run has taken its text and waits at the gate.
        // So the number of elements that the reader asks for does not depend on which task is faster.
        let step = Shared(0)
        let goesOn = Shared(false)
        let log = base.log
        let text = CountingText(
            base: AsyncThrowingStream(unfolding: {
                if step.value == 0 {
                    step.value = 1
                    return "One. T"
                }
                while log.requests.isEmpty { try await Task.sleep(for: .milliseconds(1)) }
                guard goesOn.value else { return "" }
                guard step.value == 1 else { throw TextError() }
                step.value = 2
                return "wo. Three. Fo"
            })
        )
        let stream = SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 3, gate: gate))
            .streamSynthesis(of: text)
        let events = Shared<[TextReadAhead.Event]>([])
        let reader = observed(events) { try await TestAudio.collect(stream) }

        // During the first run, the reader asks for a few elements that are empty, and then it waits.
        // It has read the 6 code units of the first element only.
        // The wait has no short limit of time: the reader comes to this state however slow the machine is.
        let limit = TextReadAhead.maximumEmptyReads
        try await TestAudio.wait(for: .seconds(60)) {
            text.requests.value == 1 + limit && events.value.last == .suspended(read: 6)
        }
        let asked = text.requests.value
        #expect(base.log.requests.count == 1)
        #expect(asked == 1 + limit, "\(asked)")
        #expect(events.value == [.suspended(read: 6)])

        // The run ends, and the pipeline waits for text. The reader then reads until it has text.
        goesOn.value = true
        gate.open()
        let result = await TestAudio.result(of: reader)
        #expect(throws: TextError.self) { try result.get() }
        #expect(base.log.requests.map(\.text.string) == ["One. ", "Two. Three. "])
        // One more request gave the text, and the last one threw.
        #expect(text.requests.value == asked + 2)
    }

    @Test func emptyElementsDoNotEndAWaitForText() async throws {
        let base = model(markers: false)
        let pieces = [String](repeating: "", count: 3 * TextReadAhead.maximumEmptyReads) + ["One."]
        let stream = SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 3))
            .streamSynthesis(of: text(pieces))
        let audio = try await TestAudio.collect(stream)
        #expect(base.log.requests.map(\.text.string) == ["One."])
        #expect(audio.reduce(0) { $0 + $1.samples.frameCount } == 400)
    }

    @Test func textThatArrivesDuringARunJoinsTheNextRun() async throws {
        let base = model()
        let gate = Gate()
        let (text, continuation) = countingText()
        let stream = SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 3, gate: gate))
            .streamSynthesis(of: text)
        let reader = Task { try await TestAudio.collect(stream) }
        continuation.yield("One. T")
        // The first run starts with the only complete sentence, and waits at the gate.
        try await TestAudio.wait { base.log.requests.count == 1 }
        #expect(base.log.requests.map(\.text.string) == ["One. "])

        // Two sentences become complete while the model speaks. The third request says that the reader has them.
        continuation.yield("wo. Three. Fo")
        try await TestAudio.wait(for: .seconds(60)) { text.requests.value == 3 }
        #expect(base.log.requests.count == 1)
        gate.open()
        try await TestAudio.wait { base.log.requests.count >= 2 }
        continuation.yield("ur.")
        continuation.finish()
        let pieces = try await TestAudio.result(of: reader).get()
        // "Four." was not complete when the second run started, so that run did not wait for it.
        #expect(base.log.requests.map(\.text.string) == ["One. ", "Two. Three. ", "Four."])

        // The speech is one timeline, and each marker has the range of its run in the whole text.
        var position: AVAudioFramePosition = 0
        for piece in pieces {
            #expect(piece.framePosition == position)
            position += AVAudioFramePosition(piece.samples.frameCount)
        }
        #expect(position == 2_200)
        let markers = pieces.flatMap { $0.wordMarkers ?? [] }
        #expect(markers.map(\.textRange) == [0 ..< 5, 5 ..< 17, 17 ..< 22])
        #expect(markers.map(\.framePosition) == [0, 500, 1_700])
    }

    @Test func textThatIsReadDuringARunHasALimit() async throws {
        let base = model(markers: false)
        let gate = Gate()
        // A text without an end, in elements of one sentence of 100 UTF-16 code units.
        let element = "Word " + String(repeating: "word ", count: 18) + "end. "
        #expect(element.utf16.count == 100)
        let text = CountingText(base: AsyncThrowingStream(unfolding: { element }))
        let stream = SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 3, gate: gate))
            .streamSynthesis(of: text)
        let events = Shared<[TextReadAhead.Event]>([])
        let reader = observed(events) {
            var frameCount = 0
            for try await piece in stream {
                frameCount += piece.samples.frameCount
                // A run is 300 code units at most, so this audio is of two runs or more.
                if frameCount >= 40_000 { break }
            }
        }
        /// The code units that the runs have taken, and those that the text was asked for.
        func counts() -> (taken: Int, asked: Int) {
            (base.log.requests.reduce(0) { $0 + $1.text.string.utf16.count }, text.requests.value * 100)
        }
        // The text gives its elements at once, so the first run has one to three of them.
        // During the run, the reader stops when it has 600 code units after the text of the run.
        // The reader then waits, so it asks for no more text.
        try await TestAudio.wait(for: .seconds(60)) {
            counts().taken > 0 && events.value.last == .suspended(read: counts().taken + 600)
        }
        #expect(base.log.requests.count == 1)
        #expect(counts().asked == counts().taken + 600)

        // The next runs take the text that the reader has, and the reader keeps to its limit.
        gate.open()
        _ = try await TestAudio.result(of: reader).get()
        let texts = base.log.requests.map(\.text.string)
        #expect(texts.count >= 2)
        #expect(texts.dropFirst().allSatisfy { $0 == element + element + element }, "\(texts.map(\.count))")
        #expect(counts().asked <= counts().taken + 600)
    }

    @Test func aModelThatDoesNotJoinReadsNoTextDuringARun() async throws {
        let base = model(markers: false)
        let gate = Gate()
        let (text, continuation) = countingText()
        let stream = SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 1, gate: gate))
            .streamSynthesis(of: text)
        let events = Shared<[TextReadAhead.Event]>([])
        let reader = observed(events) { try await TestAudio.collect(stream) }
        continuation.yield("One. T")
        continuation.yield("wo. Three.")
        continuation.finish()
        // The reader waits after the first element, and the first run has started.
        try await TestAudio.wait { base.log.requests.count == 1 && events.value.last == .suspended(read: 6) }
        // The stream asked for the element that completed the first sentence, and for no other.
        #expect(text.requests.value == 1)
        gate.open()
        _ = try await TestAudio.result(of: reader).get()
        #expect(base.log.requests.map(\.text.string) == ["One. ", "Two. ", "Three."])
    }

    @Test func anErrorOfTextThatWasReadDuringARunComesAfterTheSentencesBeforeIt() async throws {
        let base = model(markers: false)
        let gate = Gate()
        let (text, continuation) = countingText()
        let stream = SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 3, gate: gate))
            .streamSynthesis(of: text)
        let frameCount = Shared(0)
        let events = Shared<[TextReadAhead.Event]>([])
        let reader = observed(events) {
            for try await piece in stream { frameCount.add(piece.samples.frameCount) }
        }
        continuation.yield("One. T")
        try await TestAudio.wait { base.log.requests.count == 1 }
        // The text fails while the model speaks the first run, and the reader keeps the error.
        continuation.yield("wo. Three. Fo")
        continuation.finish(throwing: TextError())
        try await TestAudio.wait(for: .seconds(60)) { events.value.last == .ended }
        #expect(text.requests.value == 3)
        gate.open()
        let result = await TestAudio.result(of: reader)
        #expect(throws: TextError.self) { try result.get() }
        // The complete sentences from before the error are spoken, and the sentence that it cut is not.
        #expect(base.log.requests.map(\.text.string) == ["One. ", "Two. Three. "])
        #expect(frameCount.value == 1_700)
    }

    @Test func cancellationStopsTheReadingOfTheText() async throws {
        let base = model(markers: false)
        let (text, continuation) = countingText()
        let isTerminated = Shared(false)
        continuation.onTermination = { _ in isTerminated.value = true }
        // The gate stays closed, so the model speaks the first run until the task is cancelled.
        let stream = SpeechSynthesizer(model: JoiningModel(base: base, maximumSentencesPerRun: 3, gate: Gate()))
            .streamSynthesis(of: text)
        let reader = Task { try await TestAudio.collect(stream) }
        continuation.yield("One. T")
        // The first run has started, and the reader waits for the second element of the text.
        try await TestAudio.wait { base.log.requests.count == 1 && text.requests.value == 2 }
        #expect(!isTerminated.value)
        reader.cancel()
        let result = await TestAudio.result(of: reader)
        #expect(throws: CancellationError.self) { try result.get() }
        // The wait for the next element ends, because the task that reads the text is cancelled too.
        try await TestAudio.wait(for: .seconds(60)) { isTerminated.value }
    }

    @Test func cancellationEndsAWaitForTextThatDoesNotEndForIt() async throws {
        let text = StubbornText()
        let stream = SpeechSynthesizer(model: model()).streamSynthesis(of: text)
        let reader = Task { try await TestAudio.collect(stream) }
        try await TestAudio.wait { text.requests.value == 1 }
        // The text is released after 3 seconds at the latest, so that a stream that waits for it ends too.
        let release = Task {
            try await Task.sleep(for: .seconds(3))
            text.isReleased.value = true
        }
        reader.cancel()
        let result = await TestAudio.result(of: reader)
        #expect(throws: CancellationError.self) { try result.get() }
        #expect(!text.isReleased.value, "The stream ended only when the text was released.")
        release.cancel()
        text.isReleased.value = true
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

    /// Text with no letter does not wait for the end of the text:
    /// numbers after "!" are sentences, and numbers after a full stop are cut at the limit of a segment.
    @Test(arguments: [
        ["1! 2! 3! "],
        ["One. "] + [String](repeating: "12 ", count: 200),
    ])
    func textWithNoLetterIsSpokenBeforeTheTextEnds(pieces: [String]) async throws {
        let (text, continuation) = AsyncStream.makeStream(of: String.self)
        let stream = SpeechSynthesizer(model: model()).streamSynthesis(of: text)
        for piece in pieces { continuation.yield(piece) }

        // The text stays open, and the first audio arrives.
        let first = Task<Int, any Error> {
            for try await piece in stream { return piece.samples.frameCount }
            return 0
        }
        #expect(try await TestAudio.result(of: first).get() > 0)
        continuation.finish()
    }

    /// The system model checks its own options too before the stream reads the text.
    @Test func aCustomOptionOfTheSystemModelOutOfRangeIsAnErrorBeforeTheTextIsRead() async throws {
        let (base, continuation) = AsyncThrowingStream.makeStream(of: String.self)
        defer { continuation.finish() }
        let text = CountingText(base: base)
        for custom in [
            SystemSpeechSynthesisModel.CustomSynthesisOptions(pitchMultiplier: 3),
            SystemSpeechSynthesisModel.CustomSynthesisOptions(rate: 2),
        ] {
            var options = SynthesisOptions()
            options[custom: SystemSpeechSynthesisModel.self] = custom
            let stream = SpeechSynthesizer().streamSynthesis(of: text, options: options)
            await TestAudio.expectError(.unsupportedConfiguration, from: Task { try await TestAudio.collect(stream) })
        }
        #expect(text.requests.value == 0)
    }

    /// A text in pieces is plain, and the options are known before the text: the stream checks them
    /// before it asks the text for an element, so a text that stays open and silent does not hide the error.
    @Test func aRequestThatIsRefusedIsAnErrorBeforeTheTextIsRead() async throws {
        let (base, continuation) = AsyncThrowingStream.makeStream(of: String.self)
        defer { continuation.finish() }
        let text = CountingText(base: base)

        var ssmlOnly = model()
        ssmlOnly.capabilities = SpeechSynthesisCapabilities(markup: [.ssml])
        let refused = SpeechSynthesizer(model: ssmlOnly).streamSynthesis(of: text)
        await TestAudio.expectError(.unsupportedMarkup, from: Task { try await TestAudio.collect(refused) })
        #expect(text.requests.value == 0)

        for options in [SynthesisOptions(sampleRate: 0), SynthesisOptions(volume: 2), SynthesisOptions(rate: -1)] {
            let stream = SpeechSynthesizer(model: model()).streamSynthesis(of: text, options: options)
            await TestAudio.expectError(.unsupportedConfiguration, from: Task { try await TestAudio.collect(stream) })
        }
        #expect(text.requests.value == 0)
    }

    /// A model whose text has a control token. The pipeline gives it each token whole.
    private struct TokenModel: SpeechSynthesisModel, WholeStringModel {
        var base: FakeModel
        var wholeStrings: [String] { ["<s>"] }

        func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
            try await base.makeExecutor(for: request)
        }
    }

    @Test func aRunOfTextInPiecesHasAModelsWholeStringWhole() async throws {
        let text = String(repeating: "a", count: 298) + "<s>" + String(repeating: "b", count: 40)
        for index in [text.startIndex, text.index(text.startIndex, offsetBy: 299), text.endIndex] {
            let model = TokenModel(base: model(markers: false))
            let pieces = [String(text[..<index]), String(text[index...])]
            _ = try await TestAudio.collect(SpeechSynthesizer(model: model).streamSynthesis(of: self.text(pieces)))
            #expect(model.base.log.requests.map(\.text.string.count) == [301, 40])
        }
        // A model without such strings gets the cut at the limit.
        let plain = model(markers: false)
        _ = try await TestAudio.collect(SpeechSynthesizer(model: plain).streamSynthesis(of: self.text([text])))
        #expect(plain.log.requests.map(\.text.string.count) == [300, 41])
    }

    /// A model with whole strings gets a cut at the limit at once when no such string can be across the cut.
    @Test func aCutAtTheLimitDoesNotWaitForTextOfAModelWithWholeStrings() async throws {
        let (text, continuation) = AsyncStream.makeStream(of: String.self)
        let model = TokenModel(base: model(markers: false))
        let stream = SpeechSynthesizer(model: model).streamSynthesis(of: text)
        continuation.yield(String(repeating: "1", count: 301))

        // The text stays open, and the audio of the first 300 digits arrives.
        let first = Task<Int, any Error> {
            for try await piece in stream { return piece.samples.frameCount }
            return 0
        }
        #expect(try await TestAudio.result(of: first).get() > 0)
        #expect(model.base.log.requests.map(\.text.string.count) == [300])
        continuation.finish()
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

    /// A character of more than 2,400 UTF-16 code units has no place for a cut between two characters.
    @Test func aCharacterThatIsLongerThanTheLimitIsAnErrorAfterTheSentencesBeforeIt() async throws {
        let model = model()
        let (text, continuation) = AsyncStream.makeStream(of: String.self)
        let character = "a" + String(repeating: "\u{301}", count: SentenceSplitter.maximumUnitCount)
        // The text stays open after the character.
        continuation.yield("One. " + character)
        let stream = SpeechSynthesizer(model: model).streamSynthesis(of: text)
        let task = Task {
            var pieces: [SynthesizedAudio] = []
            do {
                for try await piece in stream { pieces.append(piece) }
            } catch let error as SpeechSynthesisError {
                return (pieces, error.kind)
            }
            throw CancellationError()
        }
        let (pieces, kind) = try await TestAudio.result(of: task).get()
        continuation.finish()
        #expect(kind == .invalidText)
        #expect(model.log.requests.map(\.text.string) == ["One. "])
        let whole = "One. " + character
        let markers = pieces.flatMap { $0.wordMarkers ?? [] }
        #expect(markers.map { $0.range(in: whole).map { String(whole[$0]) } } == ["One. "])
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
