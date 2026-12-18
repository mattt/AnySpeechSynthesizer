import AnySpeechSynthesizer
import ArgumentParser

enum Engine: String, CaseIterable, ExpressibleByArgument {
    case system
    #if MLX
        case caramel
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
    #if MLX
        @Option(help: "The speech synthesis model. Install the caramel model's files with the prepare subcommand.")
        var model: Engine = .system
    #else
        @Option(help: "The speech synthesis model. A build with the MLX trait adds the caramel model.")
        var model: Engine = .system
    #endif

    func synthesizer() -> SpeechSynthesizer {
        switch model {
        case .system:
            SpeechSynthesizer(model: SystemSpeechSynthesisModel())
        #if MLX
            case .caramel:
                SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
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

        @Option(help: "The seed of the caramel model's noise. The default is 697.")
        var seed: UInt64?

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
        func apply(to options: inout SynthesisOptions) {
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
