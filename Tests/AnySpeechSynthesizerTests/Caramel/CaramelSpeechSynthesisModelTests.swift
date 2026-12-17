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
            for description in ["calm (very)", "calm\nquiet"] {
                await expectError(.unsupportedConfiguration) {
                    _ = try plan(SpeechText("Hello."), options: options(.init(tone: .init(description: description))))
                }
            }
            #expect(
                try plan(SpeechText("Hello."), options: options(.init(tone: .init(description: " calm and quiet "))))
                    .tone == "calm and quiet"
            )
        }

        /// The model makes one run for each sentence.
        @Test func planCutsATextIntoSentences() throws {
            let text = "Hey, I'm Caramel. This is actually my voice! Is it?"
            let segments = try plan(SpeechText(text)).segments
            #expect(segments.count == 3)
            #expect(segments.joined() == text)
            #expect(segments[0].hasPrefix("Hey"))
            #expect(segments[2].hasPrefix("Is it?"))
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
