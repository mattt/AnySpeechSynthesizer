#if ZONOS3
    import Testing

    @testable import AnySpeechSynthesizer

    @Suite struct Zonos3SentenceSplitterTests {
        private typealias Segment = SentenceSplitter.Segment
        private let model = Zonos3SpeechSynthesisModel()

        private func segments(of pieces: [String]) -> [Segment] {
            var splitter = model.makeSentenceSplitter()
            let segments = pieces.flatMap { splitter.add($0) }
            return segments + splitter.finish()
        }

        @Test(arguments: [
            "[bursts out laughing]", "[shhh. quietly]", "[pause:1.5]",
            "[shhh! Quietly]", "[" + String(repeating: "a", count: 80) + "]",
        ])
        func aCutAtTheLimitKeepsEachCueWhole(cue: String) {
            let limit = SentenceSplitter.maximumLength
            for count in (limit - cue.count + 1) ..< limit {
                let prefix = String(repeating: "a", count: count)
                let text = prefix + cue + " Hello."
                let whole = segments(of: [text])
                #expect(whole.map(\.text) == [prefix, cue + " Hello."])
                #expect(segments(of: [prefix, String(cue.prefix(3)), String(cue.dropFirst(3)), " Hello."]) == whole)
            }
        }

        @Test func aCueCanContainSentencePunctuationAndUnicode() {
            let first = "Speak [shhh. Quietly! 🤫] [pause:1.5] now. "
            let text = first + "Again!"
            let expected = [Segment(text: first, offset: 0), Segment(text: "Again!", offset: first.utf16.count)]
            #expect(segments(of: [text]) == expected)
            #expect(segments(of: text.map(String.init)) == expected)
        }

        @Test func anUnclosedCueDoesNotHoldTheStream() {
            var splitter = model.makeSentenceSplitter()
            #expect(splitter.add("Hello [quiet! Next").isEmpty)
            let tail = String(repeating: "a", count: 80)
            #expect(splitter.add(tail).map(\.text) == ["Hello [quiet! "])
            #expect(splitter.finish().map(\.text) == ["Next" + tail])
            #expect(segments(of: ["Hello [quiet! Next"]).map(\.text) == ["Hello [quiet! ", "Next"])
            #expect(segments(of: ["Hello [quiet\nNext"]).map(\.text) == ["Hello [quiet\n", "Next"])
        }

        @Test func anUnclosedCueAtTheStartCanFillTheUTF16Limit() {
            var splitter = model.makeSentenceSplitter()
            let prefix = "[a" + String(repeating: "\u{301}", count: SentenceSplitter.maximumUnitCount - 2)
            #expect(splitter.add(prefix).isEmpty)
            #expect(splitter.add("end").map(\.text) == [prefix])
            #expect(splitter.finish() == [Segment(text: "end", offset: prefix.utf16.count)])
        }

        @Test func anotherModelStillCutsAtTheLastSpace() {
            let prefix = String(repeating: "a", count: 290)
            let text = prefix + "[bursts out laughing] Hello."
            var ordinary = SentenceSplitter()
            #expect(ordinary.add(text).map(\.text) == [prefix + "[bursts "])
            #expect(segments(of: text.map(String.init)).map(\.text) == [prefix, "[bursts out laughing] Hello."])
        }
    }
#endif
