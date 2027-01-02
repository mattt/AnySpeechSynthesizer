import AnySpeechSynthesizer
import ArgumentParser

enum Engine: String, CaseIterable, ExpressibleByArgument {
    case system
    #if MLX
        case caramel
    #endif
    #if ZONOS3
        case zonos3
    #endif
}

/// The markup of the text, for the `--markup` option.
enum Markup: String, CaseIterable, ExpressibleByArgument {
    case plain
    case ssml
    #if MLX
        case caramel
    #endif

    /// The markup of the library with the same name.
    var value: SpeechText.Markup {
        switch self {
        case .plain: .plain
        case .ssml: .ssml
        #if MLX
            case .caramel: .caramel
        #endif
        }
    }
}

/// Options that select a speech synthesis model.
struct ModelOptions: ParsableArguments {
    @Option(help: ArgumentHelp(ModelOptions.modelHelp))
    var model: Engine = .system

    private static var modelHelp: String {
        var help = "The speech synthesis model."
        #if MLX
            help += " Install the caramel model's files with the prepare subcommand."
        #else
            help += " A build with the MLX trait adds the caramel model."
        #endif
        #if ZONOS3
            help += " The zonos3 model uses the server at \(Zonos3SpeechSynthesisModel.defaultBaseURL)."
        #endif
        return help
    }

    func synthesizer() -> SpeechSynthesizer {
        switch model {
        case .system:
            SpeechSynthesizer(model: SystemSpeechSynthesisModel())
        #if MLX
            case .caramel:
                SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
        #endif
        #if ZONOS3
            case .zonos3:
                SpeechSynthesizer(model: Zonos3SpeechSynthesisModel())
        #endif
        }
    }
}

#if MLX
    /// Options of the caramel model. Another model does not read them.
    struct CaramelOptions: ParsableArguments {
        @Option(
            help: ArgumentHelp(
                "The tone of the caramel model: \(CaramelOptions.toneNames.joined(separator: ", ")).",
                valueName: "name"
            )
        )
        var tone: String?

        @Option(
            help: ArgumentHelp(
                """
                The sampling steps of the caramel model for each patch of audio, from 2 through 64. \
                The default is 7 for playback and 16 for a file.
                """
            )
        )
        var steps: Int?

        @Option(
            help: ArgumentHelp(
                """
                The takes of the caramel model for each run of a file, from 1 through 4. \
                The model keeps the take that scores best. The default is 4. Playback has one take.
                """
            )
        )
        var takes: Int?

        @Flag(
            name: .customLong("no-mastering"),
            help: ArgumentHelp(
                """
                Give the audio of the caramel model at the vocoder's own level: a file without \
                the loudness mastering, and playback without its automatic gain and limiter.
                """
            )
        )
        var noMastering = false

        static var toneNames: [String] { CaramelSpeechSynthesisModel.Tone.allCases.map(\.name) }

        func validate() throws {
            if let tone, CaramelSpeechSynthesisModel.Tone(named: tone) == nil {
                throw ValidationError(
                    "The tone \"\(tone)\" is unknown. The tones are \(Self.toneNames.joined(separator: ", "))."
                )
            }
            if let steps, !(2 ... 64).contains(steps) {
                throw ValidationError("The steps must be from 2 through 64.")
            }
            if let takes, !(1 ... 4).contains(takes) {
                throw ValidationError("The takes must be from 1 through 4.")
            }
        }

        /// Sets the options of the caramel model. A model reads only its own custom options.
        func apply(to options: inout SynthesisOptions, seed: UInt64?) {
            guard tone != nil || seed != nil || steps != nil || takes != nil || noMastering else { return }
            options[custom: CaramelSpeechSynthesisModel.self] = .init(
                tone: tone.flatMap { CaramelSpeechSynthesisModel.Tone(named: $0) },
                seed: seed,
                steps: steps,
                takes: takes,
                mastersLoudness: noMastering ? false : nil
            )
        }
    }
#endif

#if ZONOS3
    /// Options that the local ZONOS3 server reads.
    struct Zonos3Options: ParsableArguments {
        @Option(help: "Describe the voice, delivery, or recording.")
        var instructions: String?

        @Option(help: "The sampling temperature, from 0 through 2.")
        var temperature: Double?

        @Option(help: "The limit on speech in seconds, greater than 0 and at most 600.")
        var maximumDuration: Double?

        @Option(help: "The guidance scale for the reference recording, from 1 through 5.")
        var referenceGuidance: Double?

        @Option(help: "The guidance scale for --instructions, from 1 through 5.")
        var instructionGuidance: Double?

        @Option(help: "The guidance scale for cues in brackets, from 1 through 5.")
        var tagGuidance: Double?

        @Option(help: "The cumulative probability threshold, from 0 through 1. Zero selects the most likely token.")
        var topP: Double?

        @Flag(
            help: ArgumentHelp(
                """
                Let the model choose where to pause for 0.35 seconds or longer. \
                A tag for a pause of that length, such as [pause:1.5], overrides this flag \
                and asks for long pauses only where marked.
                """
            )
        )
        var noPauses = false

        func options(seed: UInt64?) -> Zonos3SpeechSynthesisModel.CustomSynthesisOptions {
            .init(
                instructions: instructions,
                seed: seed.flatMap(UInt32.init(exactly:)),
                temperature: temperature,
                maximumDuration: maximumDuration,
                referenceGuidance: referenceGuidance,
                instructionGuidance: instructionGuidance,
                tagGuidance: tagGuidance,
                topP: topP,
                pauses: noPauses ? false : nil
            )
        }

        func validate() throws {
            do {
                try options(seed: nil).validate()
            } catch let error as SpeechSynthesisError {
                throw ValidationError(error.message)
            }
        }
    }
#endif
