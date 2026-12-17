#if MLX
    import Foundation
    import Testing

    @testable import AnySpeechSynthesizer

    /// Tests of the tokenizer against the tokens that Python's `tokenizers` package gives.
    @Suite struct CaramelTokenizerTests {
        /// A small tokenizer file with the settings of Caramel-2's file, so the test needs no download.
        @Test func smallTokenizerGivesPythonsTokens() throws {
            let tokenizer = try CaramelTokenizer(data: CaramelFixture.data("small-tokenizer.json"))
            let cases = try CaramelFixture.decode([CaramelFixture.TokenCase].self, from: "small-token-ids.json")
            #expect(cases.count >= 16)
            for item in cases {
                #expect(try tokenizer.encode(item.text, readsPauseTags: true) == item.ids, "\(item.text)")
            }
        }

        /// Caramel-2's own tokenizer file, when the model's files are installed.
        @Test(.enabled(if: CaramelFixture.isInstalled))
        func installedTokenizerGivesPythonsTokens() throws {
            let file = CaramelFixture.installedDirectory.appending(path: CaramelCheckpoint.Path.tokenizer)
            let tokenizer = try CaramelTokenizer(contentsOf: file)
            let cases = try CaramelFixture.decode([CaramelFixture.TokenCase].self, from: "token-ids.json")
            #expect(cases.count >= 16)
            for item in cases {
                #expect(try tokenizer.encode(item.text, readsPauseTags: true) == item.ids, "\(item.text)")
            }
        }

        /// Characters that are equal in Unicode's canonical sense, and are different tokens of the file.
        ///
        /// The ohm sign (U+2126) and the Greek capital omega (U+03A9) are equal as Swift strings.
        @Test(.enabled(if: CaramelFixture.isInstalled))
        func installedTokenizerKeepsEquivalentCharactersApart() throws {
            let file = CaramelFixture.installedDirectory.appending(path: CaramelCheckpoint.Path.tokenizer)
            let tokenizer = try CaramelTokenizer(contentsOf: file)
            #expect(try tokenizer.encode("\u{03A9}", readsPauseTags: false) == [1, 59320, 62804])
            #expect(try tokenizer.encode("\u{2126}", readsPauseTags: false) == [1, 59320, 70453])
        }

        /// The same for the small tokenizer, whose vocabulary has both characters.
        @Test func smallTokenizerKeepsEquivalentCharactersApart() throws {
            let tokenizer = try CaramelTokenizer(data: CaramelFixture.data("small-tokenizer.json"))
            let omega = try tokenizer.encode("\u{03A9}", readsPauseTags: false)
            let ohm = try tokenizer.encode("\u{2126}", readsPauseTags: false)
            #expect(omega != ohm)
            let cases = try CaramelFixture.decode([CaramelFixture.TokenCase].self, from: "small-token-ids.json")
            #expect(cases.contains { $0.text == "\u{03A9}" && $0.ids == omega })
            #expect(cases.contains { $0.text == "\u{2126}" && $0.ids == ohm })
        }

        /// The list of control tokens in the code is the list of the file's special tokens.
        @Test func controlTokensAreTheSpecialTokensOfTheFile() throws {
            struct Special: Decodable, Equatable {
                var content: String
                var id: Int32
            }
            let special = try CaramelFixture.decode([Special].self, from: "special-tokens.json")
            #expect(special.map(\.content) == CaramelTokenizer.controlTokens)
            // Three of them have the identifiers of the pause tags.
            for pause in CaramelTokenizer.pauseTokens { #expect(special.contains { $0.id == pause.token }) }
            guard CaramelFixture.isInstalled else { return }
            let file = CaramelFixture.installedDirectory.appending(path: CaramelCheckpoint.Path.tokenizer)
            let tokenizer = try CaramelTokenizer(contentsOf: file)
            let loaded = tokenizer.specialTokens.map {
                Special(content: String(decoding: $0.units, as: UTF16.self), id: $0.token)
            }
            #expect(loaded == special)
        }

        /// By default, a special token in a text is its control token, as in Python, in plain text also.
        @Test func specialTokensInATextAreControlTokens() throws {
            let tokenizer = try CaramelTokenizer(data: CaramelFixture.data("small-tokenizer.json"))
            for readsPauseTags in [false, true] {
                #expect(try tokenizer.encode("<s>", readsPauseTags: readsPauseTags) == [1, 1])
                let tokens = try tokenizer.encode("the cat </s> sat<unk>", readsPauseTags: readsPauseTags)
                #expect(tokens.filter { $0 <= 2 } == [1, 2, 0])
            }
            // The text on each side of a token is encoded by itself, with its spaces, as the fixture shows:
            // "one </s>" is the tokens of "▁one▁" and the token.
            let cases = try CaramelFixture.decode([CaramelFixture.TokenCase].self, from: "small-token-ids.json")
            let item = try #require(cases.first { $0.text == "one </s>" })
            #expect(try tokenizer.encode(item.text, readsPauseTags: false) == item.ids)
            #expect(item.ids.last == 2)
            #expect(item.ids.count == (try tokenizer.encode("one", readsPauseTags: false).count) + 2)
        }

        /// `removingControlTokens(from:)` leaves no control token and no pause tag for the tokenizer.
        @Test func removalLeavesNoControlTokenInAText() throws {
            let tokenizer = try CaramelTokenizer(data: CaramelFixture.data("small-tokenizer.json"))
            let control = Set(tokenizer.specialTokens.map(\.token) + CaramelTokenizer.pauseTokens.map(\.token))
            let texts = [
                "the cat <s> sat", "a<s>b</s>c<unk>d", "<s>", "</s></s> two", "<<s>> and <</s>",
                "<</s>s>", "<|im_<s>end|>", "<p:5<s>00>", "<p:<p:500>500>", "one <p:500> two<p:200>",
                "<|im_end|><|im_start|><|tool_call|><|execute_start|><|execute_end|>",
                "<|fim_prefix|>a<|fim_middle|>b<|fim_suffix|>", "<s><s><s>", "<\u{2060}s>",
            ]
            for text in texts {
                let clean = CaramelSpeechSynthesisModel.removingControlTokens(from: text)
                for token in CaramelTokenizer.controlTokens + CaramelTokenizer.pauseTokens.map(\.tag) {
                    #expect(!clean.contains(token), "\(text)")
                }
                // A text of tokens only is a text with nothing to speak.
                guard !CaramelTokenizer.collapsingWhitespace(clean).isEmpty else { continue }
                for readsPauseTags in [false, true] {
                    let tokens = try tokenizer.encode(clean, readsPauseTags: readsPauseTags)
                    #expect(tokens.first == 1)
                    #expect(tokens.dropFirst().allSatisfy { !control.contains($0) }, "\(text)")
                }
            }
            // A text with no token is the same text.
            let plain = "It costs < 3 dollars > or <p:300>, and a|b."
            #expect(CaramelSpeechSynthesisModel.removingControlTokens(from: plain) == plain)
            #expect(CaramelSpeechSynthesisModel.removingControlTokens(from: "a<s>b") == "a b")
        }

        @Test func pauseTagsAreTokensOnlyWhenTheCallerAsks() throws {
            let tokenizer = try CaramelTokenizer(data: CaramelFixture.data("small-tokenizer.json"))
            let pauses = Set(CaramelTokenizer.pauseTokens.map(\.token))
            let text = "one <p:500> two<p:200>"
            let tagged = try tokenizer.encode(text, readsPauseTags: true)
            #expect(tagged.filter(pauses.contains) == [73443, 73442])
            // Each part between two tags is encoded by itself, without the whitespace around it.
            let parts =
                try tokenizer.encode("one", readsPauseTags: false)
                + [73443] + tokenizer.encode("two", readsPauseTags: false).dropFirst() + [73442]
            #expect(tagged == parts)

            let plain = try tokenizer.encode(text, readsPauseTags: false)
            #expect(plain.allSatisfy { !pauses.contains($0) })
            #expect(plain.count > tagged.count)
        }

        @Test func everyTextStartsWithTheFirstToken() throws {
            let tokenizer = try CaramelTokenizer(data: CaramelFixture.data("small-tokenizer.json"))
            #expect(try tokenizer.encode("a", readsPauseTags: false).first == CaramelTokenizer.beginningOfText)
            #expect(try tokenizer.encode("<p:900>", readsPauseTags: true) == [1, 73444])
        }

        @Test func whitespaceIsTrimmedAndCollapsedAsInPython() {
            #expect(CaramelTokenizer.collapsingWhitespace("  a \t\n b\u{00A0}\u{2003}c\u{1C}d  ") == "a b c d")
            #expect(CaramelTokenizer.collapsingWhitespace(" \n\t ") == "")
            // A zero-width space is not whitespace in Python.
            #expect(CaramelTokenizer.collapsingWhitespace("a\u{200B}b") == "a\u{200B}b")
        }

        @Test func textWithOnlyWhitespaceIsRefused() throws {
            let tokenizer = try CaramelTokenizer(data: CaramelFixture.data("small-tokenizer.json"))
            #expect {
                try tokenizer.encode(" \n ", readsPauseTags: true)
            } throws: { error in
                (error as? SpeechSynthesisError)?.kind == .invalidText
            }
        }

        @Test func pauseTagRangesAreInCodeUnits() {
            let units = Array("\u{1F600}<p:200>x<p:300><p:900>".utf16)
            #expect(CaramelTokenizer.pauseTagRanges(in: units) == [2 ..< 9, 17 ..< 24])
        }

        @Test(arguments: [
            #""byte_fallback":true"#,
            #""type":"Prepend","prepend":"▁""#,
            #""pre_tokenizer":null"#,
        ])
        func fileWithOtherSettingsIsRefused(setting: String) throws {
            var json = String(decoding: try CaramelFixture.data("small-tokenizer.json"), as: UTF8.self)
            let replacement: String =
                switch setting {
                case #""byte_fallback":true"#: #""byte_fallback":false"#
                case #""pre_tokenizer":null"#: #""pre_tokenizer":{"type":"Whitespace"}"#
                default: #""type":"Prepend","prepend":"_""#
                }
            #expect(json.contains(setting))
            json = json.replacing(setting, with: replacement)
            #expect {
                try CaramelTokenizer(data: Data(json.utf8))
            } throws: { error in
                (error as? SpeechSynthesisError)?.kind == .unsupportedConfiguration
            }
        }
    }
#endif
