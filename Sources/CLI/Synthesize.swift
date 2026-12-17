import AnySpeechSynthesizer
import ArgumentParser
import Foundation

struct Synthesize: CancellableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Speak a text aloud, or write the speech to a file with --output.",
        discussion: """
            Without a text argument, the command reads the text from standard input. \
            The extension of the output file selects its type: wav is 16-bit, caf is exact Float32, and m4a is AAC. \
            The file has the model's own sample rate unless --sample-rate names another. \
            A model ignores an option that it does not have: the caramel model has one speed and one pitch, \
            and only the caramel model reads --tone, --seed, --steps, --takes, and --no-mastering.
            """
    )

    @Argument(help: "The text to speak. Several arguments are joined with spaces.")
    var text: [String] = []

    @Option(
        name: .shortAndLong,
        help: ArgumentHelp("Write the speech to a file (wav, caf, or m4a).", valueName: "path")
    )
    var output: String?

    @Option(help: ArgumentHelp("The identifier of a voice, from the voices subcommand.", valueName: "id"))
    var voice: String?

    @Option(help: ArgumentHelp("The language of the text, such as en-GB, for the default voice.", valueName: "tag"))
    var language: String?

    @Option(help: "The speed, as a multiple of the voice's normal speed.")
    var rate: Double?

    @Option(help: "The pitch, as a multiple of the voice's normal pitch.")
    var pitch: Double?

    @Option(help: "The gain, from 0 through 1.")
    var volume: Double?

    @Option(help: ArgumentHelp("The sample rate of the audio, in hertz.", valueName: "hertz"))
    var sampleRate: Double?

    @Flag(help: "Read the text as SSML.")
    var ssml = false

    @OptionGroup(title: "Model Options") var model: ModelOptions

    #if MLX
        @OptionGroup(title: "Caramel Options") var caramel: CaramelOptions
    #endif

    @concurrent func execute() async throws {
        var string = text.joined(separator: " ")
        if text.isEmpty {
            string = String(decoding: try await StandardInput.readToEnd(), as: UTF8.self)
        }
        let speech = SpeechText(string, markup: ssml ? .ssml : .plain)
        var options = SynthesisOptions(
            rate: rate,
            pitch: pitch,
            volume: volume,
            language: language.map { Locale.Language(identifier: $0) },
            sampleRate: sampleRate
        )
        #if MLX
            caramel.apply(to: &options)
        #endif
        let voice = voice.map { SpeechSynthesizer.Voice(id: $0) }
        let synthesizer = model.synthesizer()
        if let output {
            try await synthesizer.synthesize(speech, voice: voice, to: URL(fileURLWithPath: output), options: options)
        } else {
            try await synthesizer.speak(speech, voice: voice, options: options)
        }
    }
}
