import AnySpeechSynthesizer
import ArgumentParser

enum Engine: String, CaseIterable, ExpressibleByArgument {
    case system
}

/// Options that select a speech synthesis model.
struct ModelOptions: ParsableArguments {
    @Option(help: "The speech synthesis model.")
    var model: Engine = .system

    func synthesizer() -> SpeechSynthesizer {
        switch model {
        case .system:
            SpeechSynthesizer(model: SystemSpeechSynthesisModel())
        }
    }
}
