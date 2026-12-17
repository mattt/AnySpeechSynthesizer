import AnySpeechSynthesizer
import ArgumentParser

enum Engine: String, CaseIterable, ExpressibleByArgument {
    case system
    #if MLX
        case caramel
    #endif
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
