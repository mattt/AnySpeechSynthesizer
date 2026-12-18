// This file is adapted from Caramel-2 (https://huggingface.co/naklecha/caramel-2,
// revision c9d3330b16626cbbf49339387c67386326aed792),
// Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), licensed under the Apache License, Version 2.0.
// It copies the descriptions of the six tones in `STYLES`, the default seed, and the default numbers of steps
// of `stream` and `generate` in `caramel.py`.
// This file was changed from the original:
// the model type, its options, and the plan that cuts a text into runs of sentences are new code in Swift.
// See the NOTICE file.

#if MLX
    import Foundation

    /// A model that speaks English with Caramel-2, which runs on the GPU with MLX.
    ///
    /// The type exists when the package is built with the `MLX` trait.
    /// Caramel-2 is a text-to-speech model by Cloudy, distilled from VoxCPM2 by OpenBMB.
    /// It has 1.1 billion parameters, two voices, and six tones, and it gives mono audio at 48 kHz.
    /// The package runs a Swift port of Cloudy's `caramel.py`.
    ///
    /// The model needs five files (2.4 GB), which synthesis never downloads.
    /// Install them first:
    ///
    /// ```swift
    /// let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
    /// if let request = try await synthesizer.assetInstallationRequest() {
    ///     try await request.downloadAndInstall()
    /// }
    /// try await synthesizer.speak("Hey, um... I'm Caramel. This is actually my voice.")
    /// ```
    ///
    /// ## Voices and tones
    ///
    /// ``voices()`` returns two English voices, `caramel-2-female` and `caramel-2-male`.
    /// With no voice, the model speaks with `caramel-2-female`.
    /// A voice is a stored prefix of the model, so the model cannot copy another voice.
    ///
    /// A tone is a description that the model reads before the text.
    /// The model has the six tones of Cloudy's code and no other.
    /// Set one in the custom options:
    ///
    /// ```swift
    /// var options = SynthesisOptions()
    /// options[custom: CaramelSpeechSynthesisModel.self] = .init(tone: .happy)
    /// ```
    ///
    /// ## Text
    ///
    /// The model reads the text as it is written, so write numbers and abbreviations as words.
    /// It makes more mistakes in a long text, so the model speaks a text in runs of up to three sentences,
    /// as Cloudy's model card asks, and of no more than 300 characters.
    /// A run can be longer to keep a pause tag or a control token whole.
    /// A longer sentence has the same cuts as in a text that arrives in pieces.
    /// Each run is new, with the same seed. Intonation does not carry from one run to the next.
    /// For a text that arrives in pieces, a run starts when one or more sentences are ready,
    /// as ``SpeechSynthesizer/streamSynthesis(of:voice:options:)-(Text,_,_)`` defines it.
    /// It has the sentences that are ready then and follow each other in the text, with the same limits,
    /// and it does not wait for further text to fill the run.
    /// The last sentence so far is not ready until the next sentence starts
    /// or the text ends, so it does wait for one of these.
    /// The synthesizer reads further text while the model speaks,
    /// so the sentences that become ready during a run share the next run.
    ///
    /// With the markup ``SpeechText/Markup/caramel``,
    /// the tags `<p:200>`, `<p:500>`, and `<p:900>` ask for a short, a medium, or a long pause.
    /// The model treats a tag as a hint, and the length of the pause varies.
    /// The length changes with ``CustomSynthesisOptions/seed``:
    /// with one take, a `<p:900>` tag gave a longest gap of 50 to 1,070 ms over the seeds 1 through 6.
    /// If you need a longer pause, try another seed.
    /// In plain text, the model does not read these characters as tags.
    ///
    /// ## Control tokens
    ///
    /// The model's tokenizer finds eleven special tokens in a text, such as `<s>` and `<|im_end|>`,
    /// and gives the model one control token for each, as Cloudy's code does. It does so in plain text also.
    /// Three of them, `<|tool_call|>`, `<|execute_start|>`, and `<|execute_end|>`, are the tokens of the pause tags.
    /// The model was not trained to speak these tokens, so a text that has them can change the speech.
    /// For a text from a source that you do not control, call ``removingControlTokens(from:)`` first.
    ///
    /// The model has one speed and one pitch, so it ignores ``SynthesisOptions/rate`` and ``SynthesisOptions/pitch``.
    ///
    /// ## Audio
    ///
    /// The audio is mono at 48 kHz. The model makes it in patches of 160 milliseconds.
    /// In a stream or playback, a piece is two patches,
    /// and the last piece of a run has one patch when the run has an odd number of them.
    /// The model makes each such piece when the synthesizer asks for it,
    /// so a stream starts to play before the text is spoken, and a slow reader holds no audio back.
    /// A file or one value has one piece for each run.
    /// A stream or playback uses 7 sampling steps for each patch, and a file or one value uses 16,
    /// as `stream` and `generate` do in Cloudy's code.
    /// Set ``CustomSynthesisOptions/steps`` to choose.
    /// The model reports no word timing, so the audio has no word markers.
    ///
    /// ## Takes and loudness
    ///
    /// For a file or one value, the model makes four takes of each run in one batch, each from other noise,
    /// keeps the take that scores best, and masters its loudness to about -16 LUFS,
    /// as `generate` does in Cloudy's code.
    /// The score prefers a clear voice that is near the stored voice and has a usual length.
    /// The model returns the audio of such a run as one piece, when the run is complete.
    /// Set ``CustomSynthesisOptions/takes`` to make fewer takes, which uses less time,
    /// and ``CustomSynthesisOptions/mastersLoudness`` to `false` for the chosen take without the mastering.
    ///
    /// A stream or playback has one take, and the model cannot master it,
    /// because the mastering measures the loudness of the whole run.
    /// The vocoder's own level is low, and it differs from run to run:
    /// 72 measured streams of one run each were from -37.6 to -19.0 LUFS, with a median of -23.9.
    /// So the model gives a stream a gain and limits the peaks to -1.35 dB.
    /// Each run starts with a gain of 9 dB. The model then estimates the loudness of the run so far
    /// and moves the gain toward the loudness of a mastered file, by 3 dB in a second at most,
    /// and within 3 to 21 dB.
    /// The estimate reads blocks of 5 ms and leaves out a pause after about its first half second.
    /// It is not the measurement of the mastering, which reads blocks of 400 ms, so the two can differ.
    /// A pause does not stop the gain: the gain goes on toward the value that the estimate asks for.
    /// Neither the gain nor the limiter reads a sample ahead, so the first audio is not later.
    /// The limiter carries on through every run of one stream, also when the text arrives in pieces.
    /// The limit is for the model's samples at 48 kHz: the synthesizer applies the volume
    /// and converts to another sample rate after the limiter, and a conversion can give peaks a little over the limit.
    /// With them, those streams were from -25.6 to -14.2 LUFS, with a median of -16.4.
    /// The gain makes runs more alike, but not equal, and not as alike as the mastering of files makes them:
    /// it is slow, so that a listener does not hear the level move, and a short run ends before the gain arrives.
    /// Cloudy's `stream` has no such gain, and an earlier version of this model had none.
    /// With ``CustomSynthesisOptions/mastersLoudness`` set to `false`,
    /// a stream or playback also has the vocoder's own level, as in that version.
    ///
    /// ## What this version does not do
    ///
    /// When the `ffmpeg` program is installed, Cloudy's `generate` also encodes the mastered audio with Opus
    /// and decodes it again; this version does not.
    /// It also does not expand numbers, and it does not run on iOS.
    ///
    /// ## Memory
    ///
    /// The weights use about 2.3 GB of memory.
    /// Runs share the loaded weights, and the model admits one request at a time.
    /// A request takes its turn when the synthesizer asks for its first piece, and it keeps the turn
    /// until the model reports no more pieces, throws an error, or is released.
    /// The model makes a piece only when it is read, so a stream iterator that an app holds and does not read
    /// keeps the other requests waiting.
    /// The weights stay loaded for 30 seconds after the last request is released,
    /// which can be later than the end of its audio,
    /// so that the sentences of a text that arrives in pieces do not each load them.
    ///
    /// ### The cache limit of MLX
    ///
    /// MLX keeps the GPU buffers that a computation frees, up to `Memory.cacheLimit`.
    /// The limit is one setting for the whole process, and the model changes it:
    ///
    /// - When the weights load, the model reads the limit. If the limit is over 256 MiB,
    ///   the model remembers it and sets 256 MiB, as Cloudy's code does. A limit of 256 MiB or less stays.
    /// - When the weights are released, the model puts back the limit that it remembered,
    ///   but only if the limit is still exactly 256 MiB. Then it clears the cache.
    ///
    /// So the limit of 256 MiB also applies to the other MLX code of the process while the weights are loaded,
    /// which is until 30 seconds after the last request is released. The model also clears the cache after each request,
    /// which frees the cached buffers of other MLX code. That code then allocates them again; its results are the same.
    ///
    /// The app, or another package, can change the same setting, and nothing coordinates the changes.
    /// The cases below are for a limit that was over 256 MiB when the weights loaded.
    /// Only then does the model remember a limit and put it back; with a limit of 256 MiB or less at that time,
    /// the model sets nothing at the load and at the release.
    /// The limit after the release then depends on the order of the changes:
    ///
    /// - A limit that the app sets while the weights are loaded stays after the release,
    ///   unless it is exactly 256 MiB. The model takes that value for its own and replaces it
    ///   with the limit that it remembered.
    /// - When another package lowers the limit after this model, and this model's weights are released first,
    ///   the model changes nothing. A package that puts back the limit that it found then sets 256 MiB,
    ///   and the limit from before both is lost. It comes back only when the two release in the reverse order.
    /// - When another package also holds the limit at 256 MiB, this model's release puts the earlier limit back
    ///   while the other package still computes.
    ///
    /// An app that needs one limit for its own MLX code has two safe choices.
    /// It can set a limit under 256 MiB, which the model never changes.
    /// Or it can set its limit again when its own work starts, and not expect the value to stay.
    ///
    /// ## License
    ///
    /// Caramel-2's code and weights have the Apache License, Version 2.0.
    /// An app that is built with the `MLX` trait contains this port of Caramel-2's code in compiled form,
    /// so it distributes a work derived from that code, also when its users download the weights.
    /// Include this package's complete `NOTICE` file and its `LICENSE` file,
    /// which is the Apache License, Version 2.0, with the app, for example in its acknowledgments.
    /// The `NOTICE` file has Caramel-2's attribution and the MIT license of pyloudnorm,
    /// whose loudness meter the port contains.
    /// ``attribution`` is the credit of the model only, and it does not replace the `NOTICE` file.
    ///
    /// The package downloads the weights from Hugging Face and does not contain them.
    /// An app that contains the weights, or hosts a copy of them, also distributes the weights,
    /// and must include Caramel-2's `LICENSE` and `NOTICE` files with them.
    public struct CaramelSpeechSynthesisModel: SpeechSynthesisModel {
        /// A reason for which the model is unavailable.
        public enum UnavailableReason: Sendable, Hashable {
            /// The model's files are not installed.
            /// Install them with ``CaramelSpeechSynthesisModel/assetInstallationRequest()``.
            case assetsNotInstalled

            /// An installation of the model's files is running.
            case assetsInstalling

            /// The Mac does not have Apple silicon, which MLX needs.
            case unsupportedHardware

            /// The system is not macOS. The model runs on macOS only.
            case unsupportedPlatform
        }

        /// A way of speaking, which the model reads as a description before the text.
        ///
        /// The tones are the six of Cloudy's code, the only ones that Cloudy states results for.
        /// The type has no other value, so a request cannot have a tone that the model was not made for.
        public struct Tone: Sendable, Hashable, CaseIterable {
            /// The name of the tone in Cloudy's code, such as "happy".
            public let name: String

            /// The description that the model reads, or an empty string for the normal tone.
            public let description: String

            private init(name: String, description: String) {
                self.name = name
                self.description = description
            }

            /// Creates the tone with a name of Cloudy's code:
            /// "normal", "thinking", "happy", "excited", "serious", or "shout".
            ///
            /// - Parameter name: The name of the tone.
            /// - Returns: `nil` for another name.
            public init?(named name: String) {
                guard let tone = Self.allCases.first(where: { $0.name == name }) else { return nil }
                self = tone
            }

            /// The six tones.
            public static let allCases: [Tone] = [normal, thinking, happy, excited, serious, shout]

            /// The voice's own way of speaking, with no description.
            public static let normal = Tone(name: "normal", description: "")
            /// Thoughtful and warm, with little pauses.
            public static let thinking = Tone(
                name: "thinking",
                description: "thoughtful and warm, speaking clearly with little pauses"
            )
            /// Warm and cheerful.
            public static let happy = Tone(name: "happy", description: "warm, smiling, cheerful tone")
            /// Joyful and animated.
            public static let excited = Tone(
                name: "excited",
                description: "joyful, warm and animated, speaking clearly at an easy pace"
            )
            /// Serious, lower, and slow.
            public static let serious = Tone(
                name: "serious",
                description: "serious, lower pitched, slow and restrained"
            )
            /// Shouting over a long distance.
            public static let shout = Tone(
                name: "shout",
                description: "shouting loudly, projecting the voice over a long distance"
            )
        }

        /// Settings of Caramel-2 that other models do not have.
        ///
        /// ```swift
        /// var options = SynthesisOptions()
        /// options[custom: CaramelSpeechSynthesisModel.self] = .init(tone: .serious, seed: 7)
        /// ```
        public struct CustomSynthesisOptions: AnySpeechSynthesizer.CustomSynthesisOptions {
            /// The tone of the speech. The default of `nil` is ``Tone/normal``.
            public var tone: Tone?

            /// The seed of the noise that the model starts each piece of audio from.
            ///
            /// The same text, voice, tone, steps, seed, and number of takes give the same speech on one machine,
            /// when the text has the same runs. The runs of a text that arrives in pieces depend on
            /// when its sentences arrive.
            /// Another seed gives another reading of the text.
            /// The default of `nil` is 697, the seed of Cloudy's code.
            public var seed: UInt64?

            /// The number of sampling steps for each patch of audio, from 2 through 64.
            ///
            /// More steps take more time.
            /// The default of `nil` is 7 for a stream or playback, and 16 for a file or one value.
            /// A value outside the range is an error of the kind
            /// ``SpeechSynthesisError/Kind/unsupportedConfiguration``.
            public var steps: Int?

            /// The number of takes of each run for a file or one value, from 1 through 4.
            ///
            /// The model makes the takes in one batch, each from other noise, and keeps the one that scores best.
            /// More takes take more time.
            /// The default of `nil` is 4, the number of Cloudy's `generate`.
            /// A stream or playback has one take, and it ignores this value.
            /// A value outside the range is an error of the kind
            /// ``SpeechSynthesisError/Kind/unsupportedConfiguration``.
            public var takes: Int?

            /// Whether the model brings the audio to a loudness for listening.
            ///
            /// For a file or one value, the mastering filters the chosen take of each run,
            /// brings it to about -16 LUFS, and limits its peaks to -1.35 dB, as Cloudy's `generate` does.
            /// For a stream or playback, which cannot wait for the whole run,
            /// the model gives each run a gain that starts at 9 dB and follows the loudness of the run slowly,
            /// and it limits the peaks of its samples at 48 kHz to -1.35 dB, before the volume
            /// and before a conversion to another sample rate.
            /// With `false`, the audio has the vocoder's own level in each case:
            /// a file has the chosen take as it is, and a stream has no gain and no limiter,
            /// which was the level of a stream before the model had them.
            /// Use `false` when your app has its own loudness processing.
            /// The default of `nil` is `true`.
            public var mastersLoudness: Bool?

            /// Creates custom options.
            ///
            /// - Parameters:
            ///   - tone: The tone of the speech.
            ///   - seed: The seed of the noise.
            ///   - steps: The number of sampling steps for each patch of audio.
            ///   - takes: The number of takes of each run for a file or one value.
            ///   - mastersLoudness: Whether the model masters the loudness of a file or one value,
            ///     and gives a stream or playback its gain and limiter.
            public init(
                tone: Tone? = nil,
                seed: UInt64? = nil,
                steps: Int? = nil,
                takes: Int? = nil,
                mastersLoudness: Bool? = nil
            ) {
                self.tone = tone
                self.seed = seed
                self.steps = steps
                self.takes = takes
                self.mastersLoudness = mastersLoudness
            }
        }

        let checkpoint: CaramelCheckpoint
        let store: CaramelAssetStore

        /// Creates a model without loading weights, and without file system or network access.
        public init() {
            self.init(checkpoint: .caramel2, store: .shared)
        }

        /// Creates a model with a specific checkpoint and store, for tests.
        init(checkpoint: CaramelCheckpoint, store: CaramelAssetStore) {
            self.checkpoint = checkpoint
            self.store = store
        }

        /// The two voices of the model, which ``voices()`` returns.
        static let voices: [SpeechSynthesizer.Voice] = [
            SpeechSynthesizer.Voice(
                id: "caramel-2-female",
                name: "Caramel-2 Female",
                languages: [Locale.Language(identifier: "en")],
                gender: .female
            ),
            SpeechSynthesizer.Voice(
                id: "caramel-2-male",
                name: "Caramel-2 Male",
                languages: [Locale.Language(identifier: "en")],
                gender: .male
            ),
        ]

        /// The credit of the model and the name of its license, for an app to show.
        ///
        /// The text credits Cloudy and OpenBMB only. An app that is built with the `MLX` trait
        /// must also include the package's complete `NOTICE` file, which has more than this text.
        public var attribution: String? {
            """
            Caramel-2. Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so). \
            This product includes the Caramel-2 model weights and inference code developed by Cloudy \
            (https://cloudy.so). \
            Distilled from VoxCPM2 by OpenBMB (Apache License 2.0). \
            Licensed under the Apache License, Version 2.0. \
            https://huggingface.co/\(checkpoint.repository)
            """
        }

        /// The number of bytes that the request from ``assetInstallationRequest()`` downloads
        /// when none of the model's files is in the cache.
        public var assetByteCount: Int64 { checkpoint.size }

        /// Plain text, and text with Caramel-2's pause tags. The model has one speed and one pitch.
        public var capabilities: SpeechSynthesisCapabilities {
            SpeechSynthesisCapabilities(markup: [.plain, .caramel])
        }

        /// Whether the device can run the model and the model's files are installed.
        ///
        /// The check uses no network and computes no digest.
        /// It reads the small record of the verification and the attributes of the five files.
        public var availability: Availability<UnavailableReason> {
            #if !os(macOS)
                return .unavailable(.unsupportedPlatform)
            #elseif !arch(arm64)
                return .unavailable(.unsupportedHardware)
            #else
                if store.isInstalling(checkpoint) { return .unavailable(.assetsInstalling) }
                return store.status(of: checkpoint) == .installed ? .available : .unavailable(.assetsNotInstalled)
            #endif
        }

        /// Returns a request for the model's files (2.4 GB), or `nil` when the files are installed.
        ///
        /// This method downloads nothing.
        /// The request's ``AssetInstallationRequest/downloadAndInstall()`` downloads the files
        /// into the Hugging Face cache and verifies the size and the SHA-256 digest of each.
        /// The total of the request's progress is the number of bytes of all the files,
        /// so an app can tell the user the most that the request downloads before it starts.
        /// A file that is already in the cache is verified and not downloaded again,
        /// and its bytes count in the progress without a transfer.
        /// Requests that run at the same time share one download.
        ///
        /// The cache is `~/.cache/huggingface/hub`, or the directory that
        /// the `HF_HUB_CACHE` or `HF_HOME` environment variable names.
        /// In a sandboxed app, it is `Application Support/AnySpeechSynthesizer/HuggingFace/hub`
        /// in the app's container, which the package excludes from backups.
        ///
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/unavailableModel``
        ///   when the device cannot run the model.
        public func assetInstallationRequest() async throws -> AssetInstallationRequest? {
            switch availability {
            case .available:
                return nil
            case .unavailable(.unsupportedPlatform), .unavailable(.unsupportedHardware):
                throw unavailableError
            case .unavailable(.assetsNotInstalled), .unavailable(.assetsInstalling):
                break
            }
            let checkpoint = checkpoint
            let store = store
            // The request owns its progress object, which follows the shared installation.
            let mirror = MirroredProgress(following: store.progress(for: checkpoint))
            return AssetInstallationRequest(progress: mirror.progress) {
                try await store.install(checkpoint)
                withExtendedLifetime(mirror) {}
            }
        }

        /// Returns the model's two voices. The method reads no file.
        public func voices() async throws -> [SpeechSynthesizer.Voice] {
            Self.voices
        }

        /// Makes an executor that speaks one text, in runs of up to three sentences.
        ///
        /// The method checks the request as the synthesizer does,
        /// so a direct call gets the same errors for an empty text, unsupported markup, and options out of range.
        /// A text with no letter and no digit, such as "!", is an error of the kind
        /// ``SpeechSynthesisError/Kind/invalidText``, as it is for a text that arrives in pieces.
        /// It loads the weights unless they are loaded, which takes a second or two, and it never downloads.
        ///
        /// - Throws: A ``SpeechSynthesisError`` of the kind
        ///   ``SpeechSynthesisError/Kind/missingAssets`` when the model's files are not installed,
        ///   ``SpeechSynthesisError/Kind/unavailableModel`` when the device cannot run the model,
        ///   ``SpeechSynthesisError/Kind/voiceNotFound`` for a voice that the model does not have,
        ///   ``SpeechSynthesisError/Kind/unsupportedLanguage`` for a request that has no voice
        ///   and a language that is not English,
        ///   or ``SpeechSynthesisError/Kind/unsupportedConfiguration`` for a custom option that is out of range.
        public func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
            try await makeExecutor(for: request, streamState: CaramelStreamState())
        }

        /// Makes an executor that goes on with the limiter of the stream's executor before it.
        func makeExecutor(
            for request: SpeechSynthesisRequest,
            streamState: CaramelStreamState
        ) async throws -> any SpeechSynthesisExecutor {
            let plan = try CaramelPlan(request: request, capabilities: capabilities)
            switch availability {
            case .available:
                break
            case .unavailable(.unsupportedPlatform), .unavailable(.unsupportedHardware):
                throw unavailableError
            case .unavailable(.assetsNotInstalled), .unavailable(.assetsInstalling):
                throw missingAssetsError
            }
            // The identities are those of the files that the store verified. The runtime loads no other file.
            guard let identities = store.verifiedIdentities(of: checkpoint) else { throw missingAssetsError }
            let runtime = try await CaramelRuntime.shared(
                contentsOf: store.directory(for: checkpoint),
                identities: identities
            )
            return CaramelSpeechExecutor(runtime: runtime, plan: plan, streamState: streamState)
        }

        private var missingAssetsError: SpeechSynthesisError {
            .missingAssets("The files of Caramel-2 are not installed. Install them with assetInstallationRequest().")
        }

        private var unavailableError: SpeechSynthesisError {
            #if os(macOS)
                .unavailableModel("Caramel-2 needs a Mac with Apple silicon.")
            #else
                .unavailableModel("Caramel-2 runs on macOS only.")
            #endif
        }
    }

    extension SpeechText.Markup {
        /// Plain text with Caramel-2's pause tags: `<p:200>`, `<p:500>`, and `<p:900>`.
        ///
        /// A tag asks ``CaramelSpeechSynthesisModel`` for a short, a medium, or a long pause.
        /// The model treats a tag as a hint: the number is not a length in milliseconds that the model keeps.
        /// The length of a pause also changes with the seed, so try another seed for a longer pause.
        /// Other characters are text to speak.
        public static let caramel = SpeechText.Markup(rawValue: "caramel")
    }

    extension SpeechText {
        /// Creates a text with Caramel-2's pause tags.
        ///
        /// ```swift
        /// try await synthesizer.speak(.caramel("I did. <p:500> I still can't believe it."))
        /// ```
        ///
        /// - Parameter string: Text with the tags `<p:200>`, `<p:500>`, and `<p:900>`.
        public static func caramel(_ string: String) -> SpeechText {
            SpeechText(string, markup: .caramel)
        }
    }

    /// What one executor speaks: the checked settings of a request, and its text in segments.
    struct CaramelPlan: Sendable, Equatable {
        /// The texts of the runs, in order. Each is up to three sentences, or a part of a long one.
        var segments: [String]
        /// Whether the model reads pause tags in the segments.
        var readsPauseTags: Bool
        /// The identifier of the voice.
        var voice: String
        /// The description of the tone, or an empty string for none.
        var tone: String
        var seed: UInt64
        var steps: Int
        /// The number of takes of each run. A run with several takes keeps the one that scores best.
        var takes: Int
        /// Whether each run is whole before any of it is returned, with its loudness mastered,
        /// as in `generate` of Cloudy's code. Without it, a run is one take in pieces, as in `stream`.
        var isWhole: Bool
        /// Whether the loudness of each whole run is mastered. A run in pieces is never mastered.
        var mastersLoudness: Bool
        /// Whether a run in pieces gets the gain and the limiter of ``CaramelStreamLevel``.
        /// A whole run never gets them. The option that turns the mastering off also turns the gain off.
        var appliesStreamGain: Bool

        /// The seed of Cloudy's code.
        static let defaultSeed: UInt64 = 697
        /// The steps of `stream` in Cloudy's code.
        static let incrementalSteps = 7
        /// The default steps of `generate` in Cloudy's code.
        static let wholeSteps = 16
        static let stepRange = 2 ... 64
        /// The default takes of `generate` in Cloudy's code, which makes at most this number.
        static let wholeTakes = 4
        static let takeRange = 1 ... 4

        /// Checks a request and plans its runs.
        ///
        /// - Throws: A ``SpeechSynthesisError`` for a request that the model refuses.
        init(request: SpeechSynthesisRequest, capabilities: SpeechSynthesisCapabilities) throws {
            try request.validate(for: capabilities)
            let voices = CaramelSpeechSynthesisModel.voices
            if let voice = request.voice {
                guard voices.contains(where: { $0.id == voice.id }) else {
                    throw SpeechSynthesisError.voiceNotFound(
                        "Caramel-2 has no voice with the identifier \(voice.id). "
                            + "Its voices are \(voices.map(\.id).joined(separator: " and "))."
                    )
                }
                self.voice = voice.id
            } else {
                if let language = request.options.language {
                    // The voices have one accent each, so a region in the language selects nothing.
                    guard language.languageCode == Locale.LanguageCode("en") else {
                        throw SpeechSynthesisError.unsupportedLanguage(
                            "Caramel-2 speaks English only; the language is \(language.minimalIdentifier)."
                        )
                    }
                }
                self.voice = voices[0].id
            }

            let custom = request.options[custom: CaramelSpeechSynthesisModel.self]
            tone = custom?.tone?.description ?? ""
            seed = custom?.seed ?? Self.defaultSeed
            if let steps = custom?.steps {
                guard Self.stepRange.contains(steps) else {
                    throw SpeechSynthesisError.unsupportedConfiguration(
                        "The steps must be from \(Self.stepRange.lowerBound) through \(Self.stepRange.upperBound); "
                            + "the value is \(steps)."
                    )
                }
                self.steps = steps
            } else {
                self.steps = request.delivery == .whole ? Self.wholeSteps : Self.incrementalSteps
            }

            if let takes = custom?.takes, !Self.takeRange.contains(takes) {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The takes must be from \(Self.takeRange.lowerBound) through \(Self.takeRange.upperBound); "
                        + "the value is \(takes)."
                )
            }
            isWhole = request.delivery == .whole
            takes = isWhole ? custom?.takes ?? Self.wholeTakes : 1
            mastersLoudness = isWhole && custom?.mastersLoudness ?? true
            appliesStreamGain = !isWhole && custom?.mastersLoudness ?? true

            readsPauseTags = request.text.markup == .caramel
            let runs = Self.runs(of: request.text.string, keepingPauseTags: readsPauseTags)
            // A character that the splitter cannot cut is an error before any audio of the text.
            if let failure = runs.failure { throw failure }
            segments = runs.texts
            // The check of the request passes a text with a character that is not whitespace.
            // A text with no letter and no digit has no run, and the model would return no audio for it.
            guard !segments.isEmpty else {
                throw SpeechSynthesisError.invalidText("The text has no letter and no digit to speak.")
            }
        }

        /// The most sentences of one run.
        ///
        /// Cloudy's model card asks for one to three sentences in a text, because long text causes more mistakes.
        static let maximumSentencesPerRun = 3

        /// Cuts a text into the texts of the runs.
        ///
        /// A ``SentenceSplitter`` gives the sentences, and the parts of a sentence that is longer than its limit.
        /// A run has up to ``maximumSentencesPerRun`` of them, one after the other,
        /// while they have no more characters together than the splitter's limit for one.
        /// So short sentences share a run, and the model reads them with the intonation of one text.
        ///
        /// The splitter cuts a long run of characters with no whitespace at a count of characters.
        /// It does not make that cut inside a pause tag that the model reads, or inside a control token:
        /// the cut is after it, so each is whole in one run, as the tokenizer reads it.
        /// A text that arrives in pieces has the same cuts, because the synthesizer's splitter
        /// has the control tokens from ``CaramelSpeechSynthesisModel/wholeStrings``.
        static func segments(of text: String, keepingPauseTags: Bool) -> [String] {
            runs(of: text, keepingPauseTags: keepingPauseTags).texts
        }

        /// Cuts a text into the texts of the runs, as ``segments(of:keepingPauseTags:)`` does.
        ///
        /// - Returns: The texts, and the splitter's error when one character of the text is longer
        ///   than the splitter's limit of UTF-16 code units. The texts are then of the text before that character.
        static func runs(
            of text: String,
            keepingPauseTags: Bool
        ) -> (texts: [String], failure: SpeechSynthesisError?) {
            var splitter = SentenceSplitter(wholeStrings: CaramelTokenizer.marks(withPauseTags: keepingPauseTags))
            let parts = (splitter.add(text) + splitter.finish()).map(\.text)

            var runs: [String] = []
            var count = 0
            for part in parts {
                if count > 0, count < maximumSentencesPerRun,
                    runs[runs.count - 1].count + part.count <= SentenceSplitter.maximumLength
                {
                    runs[runs.count - 1] += part
                    count += 1
                } else {
                    runs.append(part)
                    count = 1
                }
            }
            return (runs, splitter.failure)
        }
    }

    extension CaramelSpeechSynthesisModel: StreamStateModel {
        /// The gain and the limiter of one stream, which every executor of the stream uses.
        func makeStreamState() -> any Sendable { CaramelStreamState() }

        func makeExecutor(
            for request: SpeechSynthesisRequest,
            streamState: any Sendable
        ) async throws -> any SpeechSynthesisExecutor {
            // The pipeline returns the value that this model made.
            try await makeExecutor(
                for: request,
                streamState: streamState as? CaramelStreamState ?? CaramelStreamState()
            )
        }
    }

    extension CaramelSpeechSynthesisModel: SentenceJoiningModel {
        /// A run of sentences that wait in a text in pieces has the limit of a run of a whole text.
        var maximumSentencesPerRun: Int { CaramelPlan.maximumSentencesPerRun }
    }

    extension CaramelSpeechSynthesisModel: SettingsCheckingModel {
        /// The checks of the plan: the voice, the language, and the ranges of the model's own options.
        func checkSettings(of request: SpeechSynthesisRequest) throws {
            // The plan checks the settings and cuts the text. A text of one letter passes its checks of the text.
            var request = request
            request.text = SpeechText("a", markup: request.text.markup)
            _ = try CaramelPlan(request: request, capabilities: capabilities)
        }
    }

    extension CaramelSpeechSynthesisModel: WholeStringModel {
        /// The control tokens, which the tokenizer finds in plain text.
        /// A text that arrives in pieces is plain, so its pause tags are text, and a cut can divide one.
        var wholeStrings: [String] { CaramelTokenizer.marks(withPauseTags: false) }
    }

    extension CaramelSpeechSynthesisModel {
        /// Returns a text in which no characters are a control token of the model or a pause tag.
        ///
        /// Caramel-2's tokenizer finds eleven special tokens in a text, as Cloudy's code does:
        /// `<unk>`, `<s>`, `</s>`, `<|im_end|>`, `<|im_start|>`, `<|tool_call|>`, `<|execute_start|>`,
        /// `<|execute_end|>`, `<|fim_prefix|>`, `<|fim_middle|>`, and `<|fim_suffix|>`.
        /// The model reads each as one control token and not as its characters, in plain text also.
        /// Three of them are the tokens of the pause tags.
        /// Use this function for a text from a source that you do not control,
        /// such as a web page or the reply of a language model, when it must not give the model such a token.
        ///
        /// ```swift
        /// let text = CaramelSpeechSynthesisModel.removingControlTokens(from: reply)
        /// try await synthesizer.speak(SpeechText(text))
        /// ```
        ///
        /// - Parameter text: The text.
        /// - Returns: The text with a space in place of each control token
        ///   and of each of `<p:200>`, `<p:500>`, and `<p:900>`.
        public static func removingControlTokens(from text: String) -> String {
            CaramelTokenizer.removingControlTokens(from: text)
        }
    }
#endif
