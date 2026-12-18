#if MLX
    import Foundation
    import Testing

    @testable import AnySpeechSynthesizer

    /// Tests of the public model type and of the plan of a request, which compute nothing with MLX.
    @Suite struct CaramelSpeechSynthesisModelTests {
        let model = CaramelSpeechSynthesisModel()

        private func plan(
            _ text: SpeechText,
            voice: SpeechSynthesizer.Voice? = nil,
            options: SynthesisOptions = SynthesisOptions(),
            delivery: SpeechSynthesisRequest.Delivery = .incremental
        ) throws -> CaramelPlan {
            try CaramelPlan(
                request: SpeechSynthesisRequest(text: text, voice: voice, options: options, delivery: delivery),
                capabilities: model.capabilities
            )
        }

        private func options(_ custom: CaramelSpeechSynthesisModel.CustomSynthesisOptions) -> SynthesisOptions {
            var options = SynthesisOptions()
            options[custom: CaramelSpeechSynthesisModel.self] = custom
            return options
        }

        @Test func modelHasTwoEnglishVoices() async throws {
            let voices = try await model.voices()
            #expect(voices.map(\.id) == ["caramel-2-female", "caramel-2-male"])
            let english = voices.allSatisfy { $0.supports(Locale.Language(identifier: "en")) }
            let french = voices.contains { $0.supports(Locale.Language(identifier: "fr")) }
            #expect(english && !french)
        }

        @Test func modelStatesItsMarkupItsSizeAndItsAttribution() throws {
            #expect(model.capabilities.markup == [.plain, .caramel])
            #expect(model.assetByteCount == 2_390_171_130)
            #expect(CaramelCheckpoint.caramel2.files.count == 5)
            #expect(CaramelCheckpoint.caramel2.revision == "c9d3330b16626cbbf49339387c67386326aed792")
            let attribution = try #require(model.attribution)
            // The NOTICE file of Caramel-2 asks for these two statements.
            #expect(attribution.contains("Copyright 2026 Cloudy Softwares Inc."))
            #expect(attribution.contains("Distilled from VoxCPM2 by OpenBMB"))
            #expect(attribution.contains("https://huggingface.co/naklecha/caramel-2"))
        }

        /// The six tones have the descriptions of `STYLES` in Cloudy's code.
        @Test func tonesHaveTheDescriptionsOfPython() throws {
            typealias Tone = CaramelSpeechSynthesisModel.Tone
            #expect(Tone.normal.description.isEmpty)
            #expect(Tone.thinking.description == "thoughtful and warm, speaking clearly with little pauses")
            #expect(Tone.happy.description == "warm, smiling, cheerful tone")
            #expect(Tone.excited.description == "joyful, warm and animated, speaking clearly at an easy pace")
            #expect(Tone.serious.description == "serious, lower pitched, slow and restrained")
            #expect(Tone.shout.description == "shouting loudly, projecting the voice over a long distance")
            // The token fixtures have two of the descriptions, as Python read them.
            let cases = try CaramelFixture.decode([CaramelFixture.TokenCase].self, from: "token-ids.json")
            #expect(cases.contains { $0.text.hasPrefix("(\(Tone.happy.description))") })
            #expect(cases.contains { $0.text.hasPrefix("(\(Tone.serious.description))") })
        }

        @Test func planHasTheSettingsOfPythonByDefault() throws {
            var plan = try plan(SpeechText("Hello there."))
            #expect(plan.voice == "caramel-2-female")
            #expect(plan.tone.isEmpty)
            #expect(plan.seed == 697)
            #expect(plan.steps == 7)
            #expect(!plan.readsPauseTags)
            #expect(plan.segments == ["Hello there."])

            plan = try self.plan(SpeechText("Hello there."), delivery: .whole)
            #expect(plan.steps == 16)

            plan = try self.plan(
                .caramel("Hello there."),
                voice: SpeechSynthesizer.Voice(id: "caramel-2-male"),
                options: options(.init(tone: .happy, seed: 11, steps: 10)),
                delivery: .whole
            )
            #expect(plan.voice == "caramel-2-male")
            #expect(plan.tone == "warm, smiling, cheerful tone")
            #expect(plan.seed == 11)
            #expect(plan.steps == 10)
            #expect(plan.readsPauseTags)
        }

        @Test func planRefusesWhatTheModelCannotDo() async throws {
            await expectError(.voiceNotFound) {
                _ = try plan(SpeechText("Hello."), voice: SpeechSynthesizer.Voice(id: "other"))
            }
            await expectError(.unsupportedLanguage) {
                var options = SynthesisOptions()
                options.language = Locale.Language(identifier: "fr")
                _ = try plan(SpeechText("Bonjour."), options: options)
            }
            // English of any region is English. The voices have one accent each.
            for identifier in ["en", "en-GB", "en-US"] {
                var options = SynthesisOptions()
                options.language = Locale.Language(identifier: identifier)
                #expect(try plan(SpeechText("Hello."), options: options).voice == "caramel-2-female")
            }
            for steps in [-1, 0, 1, 65] {
                await expectError(.unsupportedConfiguration) {
                    _ = try plan(SpeechText("Hello."), options: options(.init(steps: steps)))
                }
            }
            for steps in [2, 64] {
                #expect(try plan(SpeechText("Hello."), options: options(.init(steps: steps))).steps == steps)
            }
            #expect(
                try plan(SpeechText("Hello."), options: options(.init(tone: .serious))).tone
                    == "serious, lower pitched, slow and restrained"
            )
        }

        /// A text with no letter and no digit has no run, so the plan refuses it as a text in pieces is refused,
        /// before the model looks for its files.
        @Test(arguments: ["!", "\u{1F600}", "... ?!", "<>"])
        func planRefusesATextWithNothingToSpeak(text: String) async throws {
            for delivery in [SpeechSynthesisRequest.Delivery.incremental, .whole] {
                await expectError(.invalidText) { _ = try plan(SpeechText(text), delivery: delivery) }
                await expectError(.invalidText) { _ = try plan(.caramel(text), delivery: delivery) }
            }
            await expectError(.invalidText) {
                _ = try await model.makeExecutor(for: SpeechSynthesisRequest(text: SpeechText(text)))
            }
        }

        /// A character that is longer than the splitter's limit has no place for a cut,
        /// so the plan refuses the text before any run, also when sentences are before the character.
        @Test func planRefusesACharacterThatIsLongerThanTheLimit() async throws {
            let marks = String(repeating: "\u{301}", count: SentenceSplitter.maximumUnitCount)
            for delivery in [SpeechSynthesisRequest.Delivery.incremental, .whole] {
                await expectError(.invalidText) { _ = try plan(SpeechText("One. a" + marks), delivery: delivery) }
            }
            // The limit itself is not too long.
            let longest = "One. a" + marks.dropLast()
            #expect(try plan(SpeechText(longest)).segments.joined() == longest)
        }

        /// A file or one value has four takes of each run by default, and a stream has one.
        @Test func planMastersOnlyAWholeDeliveryUnlessTheOptionIsOff() throws {
            func plan(_ delivery: SpeechSynthesisRequest.Delivery, masters: Bool? = nil) throws -> CaramelPlan {
                try CaramelPlan(
                    request: SpeechSynthesisRequest(
                        text: SpeechText("Hello."),
                        options: options(.init(mastersLoudness: masters)),
                        delivery: delivery
                    ),
                    capabilities: model.capabilities
                )
            }
            #expect(try plan(.whole).mastersLoudness)
            #expect(try plan(.whole, masters: true).mastersLoudness)
            #expect(try !plan(.whole, masters: false).mastersLoudness)
            // The option does not change the takes of a file.
            #expect(try plan(.whole, masters: false).takes == 4)
            // A stream is never mastered, whatever the value.
            #expect(try !plan(.incremental).mastersLoudness)
            #expect(try !plan(.incremental, masters: true).mastersLoudness)
            // A stream has the fixed gain in place of the mastering, and the same option turns it off.
            #expect(try plan(.incremental).appliesStreamGain)
            #expect(try plan(.incremental, masters: true).appliesStreamGain)
            #expect(try !plan(.incremental, masters: false).appliesStreamGain)
            // A file never has the gain of a stream.
            #expect(try !plan(.whole).appliesStreamGain)
            #expect(try !plan(.whole, masters: false).appliesStreamGain)
        }

        /// The synthesizer joins the sentences that wait in a text in pieces, up to the limit of a whole text.
        @Test func modelJoinsUpToThreeWaitingSentences() throws {
            let joining: any SentenceJoiningModel = model
            #expect(joining.maximumSentencesPerRun == CaramelPlan.maximumSentencesPerRun)
            #expect(joining.maximumSentencesPerRun == 3)
        }

        @Test func planHasTakesOnlyForAWholeDelivery() async throws {
            func plan(_ delivery: SpeechSynthesisRequest.Delivery, takes: Int? = nil) throws -> CaramelPlan {
                try CaramelPlan(
                    request: SpeechSynthesisRequest(
                        text: SpeechText("Hello."),
                        options: options(.init(takes: takes)),
                        delivery: delivery
                    ),
                    capabilities: model.capabilities
                )
            }
            #expect(try plan(.whole).takes == 4)
            #expect(try plan(.whole).isWhole)
            #expect(try plan(.whole).steps == 16)
            #expect(try plan(.incremental).takes == 1)
            #expect(try !plan(.incremental).isWhole)
            for takes in 1 ... 4 {
                #expect(try plan(.whole, takes: takes).takes == takes)
                // A stream has one take, whatever the value.
                #expect(try plan(.incremental, takes: takes).takes == 1)
            }
            for takes in [-1, 0, 5] {
                for delivery in [SpeechSynthesisRequest.Delivery.whole, .incremental] {
                    await expectError(.unsupportedConfiguration) { _ = try plan(delivery, takes: takes) }
                }
            }
        }

        /// The model has the six tones of Cloudy's code and no other.
        @Test func toneHasOnlyTheSixNamesOfPython() throws {
            typealias Tone = CaramelSpeechSynthesisModel.Tone
            #expect(Tone.allCases.map(\.name) == ["normal", "thinking", "happy", "excited", "serious", "shout"])
            #expect(Tone.allCases == [.normal, .thinking, .happy, .excited, .serious, .shout])
            for tone in Tone.allCases { #expect(Tone(named: tone.name) == tone) }
            for name in ["", "calm", "Happy", "happy ", "warm, smiling, cheerful tone", "shout)(", "normal\n"] {
                #expect(Tone(named: name) == nil, "\(name)")
            }
        }

        /// A run with the longest tone still has to fit the model.
        @Test func longestToneCountsInTheLengthOfARun() throws {
            let tokenizer = try CaramelTokenizer(data: CaramelFixture.data("small-tokenizer.json"))
            let text = "The cat sat."
            let plain = try tokenizer.encode(text, readsPauseTags: false).count
            for tone in CaramelSpeechSynthesisModel.Tone.allCases where tone != .normal {
                let count = try tokenizer.encode("(\(tone.description))\(text)", readsPauseTags: false).count
                #expect(count > plain)
                // The limit is for the tokens of the tone and the text together.
                #expect(throws: SpeechSynthesisError.self) {
                    try CaramelAcousticModel.plan(tokenCount: count, voiceLength: 61, maximumLength: 61 + count)
                }
                _ = try CaramelAcousticModel.plan(tokenCount: count, voiceLength: 61, maximumLength: 62 + count)
            }
        }

        /// Short sentences share a run, up to three of them, as Cloudy's model card asks.
        @Test func planGroupsUpToThreeSentencesInARun() throws {
            let text = "Hey, I'm Caramel. This is actually my voice! Is it?"
            #expect(try plan(SpeechText(text)).segments == [text])

            let seven = (1 ... 7).map { "Sentence number \($0) is here. " }
            let runs = try plan(SpeechText(seven.joined())).segments
            #expect(runs == [seven[0 ..< 3].joined(), seven[3 ..< 6].joined(), seven[6]])
            #expect(CaramelPlan.maximumSentencesPerRun == 3)
        }

        /// A run has no more characters than the splitter's limit for one sentence.
        @Test func planKeepsTheLengthLimitOfARun() throws {
            let limit = SentenceSplitter.maximumLength
            func sentence(_ count: Int, _ letter: Character) -> String {
                "A" + String(repeating: letter, count: count - 3) + ". "
            }
            // Two sentences that fill the limit exactly share a run. One more character makes two runs.
            let (first, second) = (sentence(150, "b"), sentence(150, "c"))
            #expect(CaramelPlan.segments(of: first + second, keepingPauseTags: false) == [first + second])
            let longer = sentence(151, "c")
            #expect(CaramelPlan.segments(of: first + longer, keepingPauseTags: false) == [first, longer])
            // A sentence at the limit is alone, and the short sentences after it share the next run.
            let long = sentence(limit, "d")
            let short = ["One is here. ", "Two is here. ", "Three is here. ", "Four is here."]
            let runs = CaramelPlan.segments(of: long + short.joined(), keepingPauseTags: false)
            #expect(runs == [long, short[0 ..< 3].joined(), short[3]])
            #expect(runs.allSatisfy { $0.count <= limit })
            // The parts of a sentence that is longer than the limit are whole parts of the runs, in order.
            let words = String(repeating: "word ", count: 150) + "end. Then this. And this."
            let cut = CaramelPlan.segments(of: words, keepingPauseTags: false)
            #expect(cut.joined() == words)
            #expect(cut.count == 3)
            #expect(cut.allSatisfy { $0.count <= limit })
        }

        /// A cut of a long run of characters does not divide a control token, in plain text also.
        @Test func planKeepsControlTokensWhole() throws {
            for token in CaramelTokenizer.controlTokens {
                for count in 290 ... 301 {
                    let text = String(repeating: "a", count: count) + token + "b"
                    for keeping in [false, true] {
                        let runs = CaramelPlan.segments(of: text, keepingPauseTags: keeping)
                        #expect(runs.joined() == text)
                        #expect(runs.count { $0.contains(token) } == 1, "\(count) \(token)")
                    }
                }
            }
        }

        /// A text that arrives in pieces has each control token whole in one run, as the plan of the whole text has,
        /// wherever its elements end.
        @Test func textInPiecesHasTheRunsOfTheWholeText() throws {
            let model = CaramelSpeechSynthesisModel()
            #expect(model.wholeStrings == CaramelTokenizer.controlTokens)
            /// The runs of a text in pieces: the segments of the synthesizer's splitter, each as the plan cuts it.
            func runs(of pieces: [String]) -> [String] {
                var splitter = SentenceSplitter(wholeStrings: model.wholeStrings)
                let segments = pieces.flatMap { splitter.add($0) } + splitter.finish()
                return segments.flatMap { CaramelPlan.segments(of: $0.text, keepingPauseTags: false) }
            }
            for token in CaramelTokenizer.controlTokens {
                // The limit of 300 characters is before the last character of the token. Neither part can join another.
                let text = String(repeating: "a", count: 301 - token.count) + token + String(repeating: "b", count: 310)
                let whole = CaramelPlan.segments(of: text, keepingPauseTags: false)
                #expect(whole.first?.hasSuffix(token) == true, "\(token)")
                let isSame = text.indices.allSatisfy { runs(of: [String(text[..<$0]), String(text[$0...])]) == whole }
                #expect(isSame, "\(token)")
                #expect(runs(of: text.map { String($0) }) == whole, "\(token)")
            }
        }

        /// A pause tag stays whole, and it stays in the text only with the model's markup.
        @Test func planKeepsPauseTagsWhole() throws {
            let text = "I did. <p:500> I still can't believe it."
            let segments = try plan(.caramel(text)).segments
            #expect(segments.joined() == text)
            #expect(segments.count { $0.contains("<p:500>") } == 1)
            #expect(try plan(.caramel(text)).readsPauseTags)
            #expect(try !plan(SpeechText(text)).readsPauseTags)
            // A long run of tags with no white space is cut between tags, not inside one.
            let long = String(repeating: "<p:900>", count: 400)
            let cut = CaramelPlan.segments(of: long, keepingPauseTags: true)
            #expect(cut.joined() == long)
            #expect(cut.allSatisfy { $0.hasPrefix("<p:900>") && $0.hasSuffix("<p:900>") && $0.count.isMultiple(of: 7) })
        }

        /// A cut of a long run of characters never divides a pause tag, also when the tag ends the text.
        @Test func planKeepsAFinalPauseTagAtEveryCut() throws {
            let tokenizer = try CaramelTokenizer(data: CaramelFixture.data("small-tokenizer.json"))
            // The splitter cuts a run with no whitespace at 300 characters, so each count puts the cut
            // at another place in the tag, before it, or after it.
            for count in 290 ... 301 {
                for tag in ["<p:200>", "<p:500>", "<p:900>"] {
                    let text = String(repeating: "a", count: count) + tag
                    let segments = CaramelPlan.segments(of: text, keepingPauseTags: true)
                    #expect(segments.joined() == text, "\(count) characters")
                    #expect(segments.count { $0.contains(tag) } == 1, "\(count) characters")
                    let last = try tokenizer.encode(try #require(segments.last), readsPauseTags: true)
                    let token = CaramelTokenizer.pauseTokens.first { $0.tag == tag }?.token
                    #expect(last.last == token, "\(count) characters and \(tag)")
                }
            }
            // The case of the review: 294 characters, and then a tag that the cut divides before its last character.
            let segments = CaramelPlan.segments(
                of: String(repeating: "a", count: 294) + "<p:500>",
                keepingPauseTags: true
            )
            #expect(try tokenizer.encode(try #require(segments.last), readsPauseTags: true).last == 73443)
            // A tag in the middle of a long run, at each place of the cut.
            for count in 290 ... 301 {
                let text = String(repeating: "a", count: count) + "<p:900>" + String(repeating: "b", count: 20)
                let segments = CaramelPlan.segments(of: text, keepingPauseTags: true)
                #expect(segments.joined() == text)
                #expect(segments.count { $0.contains("<p:900>") } == 1)
            }
        }

        /// A text that arrives in pieces can stay open with no element.
        /// The stream checks the model's own options, and the voice, before it reads the text.
        @Test func streamRefusesOptionsOutOfRangeBeforeItReadsTheText() async throws {
            let (base, continuation) = AsyncThrowingStream.makeStream(of: String.self)
            defer { continuation.finish() }
            let text = CountingText(base: base)
            let synthesizer = SpeechSynthesizer(model: model)
            for custom in [
                CaramelSpeechSynthesisModel.CustomSynthesisOptions(steps: 1),
                CaramelSpeechSynthesisModel.CustomSynthesisOptions(takes: 5),
            ] {
                let stream = synthesizer.streamSynthesis(of: text, options: options(custom))
                await TestAudio.expectError(
                    .unsupportedConfiguration,
                    from: Task { try await TestAudio.collect(stream) }
                )
            }
            let other = synthesizer.streamSynthesis(of: text, voice: SpeechSynthesizer.Voice(id: "other"))
            await TestAudio.expectError(.voiceNotFound, from: Task { try await TestAudio.collect(other) })
            #expect(text.requests.value == 0)
        }

        #if os(macOS) && arch(arm64)
            /// A model whose files are not in the cache is unavailable, makes no executor, and downloads nothing.
            @Test func modelWithoutFilesMakesNoExecutor() async throws {
                try await withTemporaryDirectory { root in
                    let files = ["config.json": CaramelTiny.bytes(100, seed: 1)]
                    let server = StubModelServer(files: files)
                    let model = CaramelSpeechSynthesisModel(
                        checkpoint: CaramelTiny.checkpoint(for: files),
                        store: server.makeStore(root: root)
                    )
                    #expect(model.availability == .unavailable(.assetsNotInstalled))
                    #expect(!model.isAvailable)
                    await expectError(.missingAssets) {
                        _ = try await model.makeExecutor(for: SpeechSynthesisRequest(text: SpeechText("Hello.")))
                    }
                    // The request is checked before the files, so a bad request has its own error.
                    await expectError(.voiceNotFound) {
                        _ = try await model.makeExecutor(
                            for: SpeechSynthesisRequest(
                                text: SpeechText("Hello."),
                                voice: SpeechSynthesizer.Voice(id: "other")
                            )
                        )
                    }
                    #expect(server.requests.isEmpty)
                }
            }
        #endif
    }

    /// Tests of the installation of the model's files with a stub server, which use no network.
    @Suite struct CaramelAssetTests {
        let files: [String: Data] = [
            "config.json": CaramelTiny.bytes(300, seed: 1),
            "tokenizer.json": CaramelTiny.bytes(5_000, seed: 2),
            "voices.safetensors": CaramelTiny.bytes(20_000, seed: 3),
            "vocoder.safetensors": CaramelTiny.bytes(40_000, seed: 4),
            "model.safetensors": CaramelTiny.bytes(70_000, seed: 5),
        ]

        var byteCount: Int64 { Int64(files.values.reduce(0) { $0 + $1.count }) }

        #if os(macOS) && arch(arm64)
            @Test func installationDownloadsVerifiesAndRecordsEachFile() async throws {
                try await withTemporaryDirectory { root in
                    let server = StubModelServer(files: files)
                    let store = server.makeStore(root: root)
                    let checkpoint = CaramelTiny.checkpoint(for: files)
                    let model = CaramelSpeechSynthesisModel(checkpoint: checkpoint, store: store)
                    #expect(model.assetByteCount == byteCount)

                    #expect(model.availability == .unavailable(.assetsNotInstalled))
                    let request = try #require(try await model.assetInstallationRequest())
                    #expect(request.progress.totalUnitCount == byteCount)
                    // A request does not download until the caller asks.
                    #expect(server.requests.isEmpty)

                    try await request.downloadAndInstall()
                    for file in checkpoint.files {
                        #expect(server.downloadCount(of: file.path) == 1)
                        #expect(try Data(contentsOf: store.fileURL(for: file, of: checkpoint)) == files[file.path])
                    }
                    #expect(request.progress.completedUnitCount == byteCount)
                    #expect(store.status(of: checkpoint) == .installed)
                    #expect(model.availability == .available)
                    #expect(try await model.assetInstallationRequest() == nil)

                    // A second installation uses the marker: no request and no digest.
                    let requests = server.requests.count
                    try await store.install(checkpoint)
                    #expect(server.requests.count == requests)
                }
            }
        #endif

        @Test func fileWithAWrongDigestIsRefusedAndRemoved() async throws {
            try await withTemporaryDirectory { root in
                var served = files
                served["vocoder.safetensors"]![100] ^= 0xFF
                let server = StubModelServer(files: served)
                let store = server.makeStore(root: root)
                let checkpoint = CaramelTiny.checkpoint(for: files)
                let vocoder = try #require(checkpoint.files.first { $0.path == "vocoder.safetensors" })

                await #expect {
                    try await store.install(checkpoint)
                } throws: { error in
                    guard let error = error as? SpeechSynthesisError else { return false }
                    return error.kind == .assetVerificationFailed && error.message.contains("vocoder.safetensors")
                }
                #expect(store.status(of: checkpoint) == .missing)
                #expect(!FileManager.default.fileExists(atPath: store.fileURL(for: vocoder, of: checkpoint).path))

                // After the server has the right file, a new installation downloads that file only.
                server.setFile("vocoder.safetensors", files["vocoder.safetensors"]!)
                try await store.install(checkpoint)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(server.downloadCount(of: "vocoder.safetensors") == 2)
                #expect(server.downloadCount(of: "model.safetensors") == 1)
            }
        }

        /// A snapshot whose link names the blob of another file loses the link only.
        /// The blob stays, and another snapshot that links to it can still read its file.
        @Test func brokenLinkIsRemovedWithoutTheBlobOfAnotherFile() async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: files)
                let store = server.makeStore(root: root)
                let good = CaramelTiny.checkpoint(for: files)
                try await store.install(good)
                let model = try #require(good.files.first { $0.path == "model.safetensors" })
                let modelBlob = store.fileURL(for: model, of: good).resolvingSymlinksInPath()

                // A second revision, whose entry for the configuration links to the blob of the weights.
                var broken = good
                broken.revision = "89abcdef0123456789abcdef0123456789abcdef"
                let configuration = try #require(broken.files.first { $0.path == "config.json" })
                let link = store.fileURL(for: configuration, of: broken)
                try FileManager.default.createDirectory(
                    at: link.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try FileManager.default.createSymbolicLink(at: link, withDestinationURL: modelBlob)

                await #expect {
                    try await store.install(broken)
                } throws: { error in
                    (error as? SpeechSynthesisError)?.kind == .assetVerificationFailed
                }
                #expect((try? FileManager.default.destinationOfSymbolicLink(atPath: link.path)) == nil)
                #expect(FileManager.default.fileExists(atPath: modelBlob.path))
                #expect(store.status(of: good) == .installed)
                #expect(try Data(contentsOf: store.fileURL(for: model, of: good)) == files["model.safetensors"])

                // The next installation downloads the configuration, and both revisions are installed.
                try await store.install(broken)
                #expect(store.status(of: broken) == .installed)
                #expect(store.status(of: good) == .installed)
            }
        }

        /// A blob with the right name and wrong contents is removed with its link, and downloaded again.
        @Test func blobWithWrongContentsIsRemovedAndDownloadedAgain() async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: files)
                let store = server.makeStore(root: root)
                let checkpoint = CaramelTiny.checkpoint(for: files)
                try await store.install(checkpoint)
                let voices = try #require(checkpoint.files.first { $0.path == "voices.safetensors" })
                let blob = store.fileURL(for: voices, of: checkpoint).resolvingSymlinksInPath()
                #expect(blob.lastPathComponent == voices.sha256)
                var contents = try Data(contentsOf: blob)
                contents[7] ^= 0xFF
                try contents.write(to: blob)
                #expect(store.status(of: checkpoint) == .missing)

                await #expect(throws: SpeechSynthesisError.self) { try await store.install(checkpoint) }
                #expect(!FileManager.default.fileExists(atPath: blob.path))
                try await store.install(checkpoint)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(server.downloadCount(of: "voices.safetensors") == 2)
            }
        }

        /// A file that is replaced after its digest, while the store hashes the other files, is not recorded.
        @Test(arguments: ["config.json", "voices.safetensors", "model.safetensors"])
        func fileReplacedDuringVerificationIsNotRecorded(path: String) async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: files)
                let store = server.makeStore(root: root, markers: "other-markers")
                let checkpoint = CaramelTiny.checkpoint(for: files)
                // Another store downloads the files, so this one has files to verify and no record of them.
                try await server.makeStore(root: root).install(checkpoint)
                let file = try #require(checkpoint.files.first { $0.path == path })
                let location = store.fileURL(for: file, of: checkpoint)
                await #expect {
                    try await store.verifyAndRecord(checkpoint) {
                        // A file with the same bytes, but not the file that was hashed.
                        let copy = root.appending(path: "copy")
                        try Data(contentsOf: location).write(to: copy)
                        try FileManager.default.removeItem(at: location)
                        try FileManager.default.moveItem(at: copy, to: location)
                    }
                } throws: { error in
                    (error as? SpeechSynthesisError)?.kind == .assetVerificationFailed
                }
                #expect(store.status(of: checkpoint) == .missing)
                #expect(store.verifiedIdentities(of: checkpoint) == nil)
                // The files are good, so a second verification records them.
                try await store.verifyAndRecord(checkpoint)
                #expect(store.verifiedIdentities(of: checkpoint)?.count == checkpoint.files.count)
            }
        }

        @Test func filesThatAnotherToolCachedAreVerifiedWithoutADownload() async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: files)
                let checkpoint = CaramelTiny.checkpoint(for: files)
                // One store downloads, as another tool would. A store with other markers sees unverified files.
                try await server.makeStore(root: root).install(checkpoint)
                let other = StubModelServer(files: [:])
                let store = other.makeStore(root: root, markers: "other-markers")
                #expect(store.status(of: checkpoint) == .missing)
                try await store.install(checkpoint)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(other.requests.isEmpty)
            }
        }

        @Test func replacedFileReadsAsNotInstalled() async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: files)
                let store = server.makeStore(root: root)
                let checkpoint = CaramelTiny.checkpoint(for: files)
                try await store.install(checkpoint)
                #expect(store.status(of: checkpoint) == .installed)

                // Another file of the same size at the location is not the file that was verified.
                let file = try #require(checkpoint.files.first { $0.path == "tokenizer.json" })
                let location = store.fileURL(for: file, of: checkpoint).resolvingSymlinksInPath()
                try FileManager.default.removeItem(at: location)
                try CaramelTiny.bytes(5_000, seed: 9).write(to: location)
                #expect(store.status(of: checkpoint) == .missing)
            }
        }

        @Test func cacheDirectoryFollowsTheEnvironment() {
            let home = URL(fileURLWithPath: "/Users/test", isDirectory: true)
            let support = URL(fileURLWithPath: "/Users/test/Library/Application Support", isDirectory: true)
            func directory(_ environment: [String: String]) -> String {
                CaramelAssetStore.defaultCacheDirectory(
                    environment: environment,
                    applicationSupport: support,
                    home: home
                ).path
            }
            #expect(directory(["HF_HUB_CACHE": "/tmp/hub", "HF_HOME": "/tmp/home"]) == "/tmp/hub")
            #expect(directory(["HF_HOME": "/tmp/home"]) == "/tmp/home/hub")
            #if os(macOS)
                #expect(directory([:]) == "/Users/test/.cache/huggingface/hub")
            #endif
            #expect(
                directory(["APP_SANDBOX_CONTAINER_ID": "com.example.app"])
                    == "/Users/test/Library/Application Support/AnySpeechSynthesizer/HuggingFace/hub"
            )
        }
    }
#endif
