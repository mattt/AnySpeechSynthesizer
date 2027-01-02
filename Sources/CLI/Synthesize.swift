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
            A model ignores an option that it does not have. \
            \(markupDiscussion)
            """
    )

    /// The part of the help about markup. Only a build with the caramel model has the caramel markup.
    private static var markupDiscussion: String {
        var help = "For --markup, the system model accepts plain and ssml."
        #if MLX
            help += """
                 With MLX, the caramel model accepts plain and caramel. \
                With --markup caramel, the tags <p:200>, <p:500>, and <p:900> ask the caramel model \
                for a short, a medium, or a long pause.
                """
        #endif
        #if ZONOS3
            help += " The zonos3 model accepts only plain text, including cues such as [laughs] and [pause:1.5]."
        #endif
        return help
    }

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

    @Flag(help: "Read the text as SSML. The same as --markup ssml.")
    var ssml = false

    @Option(
        help: ArgumentHelp(
            """
            The markup of the text. The default is plain. \
            A model that does not accept the markup gives an error.
            """,
            valueName: "name"
        )
    )
    var markup: Markup?

    @OptionGroup(title: "Model Options") var model: ModelOptions

    #if MLX || ZONOS3
        @Option(help: ArgumentHelp(Synthesize.seedHelp))
        var seed: UInt64?

        private static var seedHelp: String {
            var help = "The sampling seed."
            #if MLX
                help += " The caramel model uses 697 by default."
            #endif
            #if ZONOS3
                help += " The zonos3 model accepts 0 through \(UInt32.max) and chooses a random seed by default."
            #endif
            return help
        }
    #endif

    #if MLX
        @OptionGroup(title: "Caramel Options") var caramel: CaramelOptions
    #endif
    #if ZONOS3
        @OptionGroup(title: "ZONOS3 Options") var zonos3: Zonos3Options
    #endif

    func validate() throws {
        if ssml, let markup, markup != .ssml {
            throw ValidationError("--ssml and --markup \(markup.rawValue) name different markup.")
        }
        #if ZONOS3
            if model.model == .zonos3, let seed, seed > UInt32.max {
                throw ValidationError("The seed for zonos3 must be from 0 through \(UInt32.max).")
            }
        #endif
    }

    /// The markup that the options name.
    var textMarkup: SpeechText.Markup {
        ssml ? .ssml : markup?.value ?? .plain
    }

    @concurrent func execute() async throws {
        var options = SynthesisOptions(
            rate: rate,
            pitch: pitch,
            volume: volume,
            language: language.map { Locale.Language(identifier: $0) },
            sampleRate: sampleRate
        )
        #if MLX
            caramel.apply(to: &options, seed: seed)
        #endif
        #if ZONOS3
            if model.model == .zonos3 {
                options[custom: Zonos3SpeechSynthesisModel.self] = zonos3.options(seed: seed)
            }
        #endif
        let voice = voice.map { SpeechSynthesizer.Voice(id: $0) }
        let synthesizer = model.synthesizer()
        let destination = output.map { URL(fileURLWithPath: $0) }
        var string = text.joined(separator: " ")
        if text.isEmpty {
            // Standard input can stay open for a long time. The markup, the options, and the file are known now,
            // so the command checks them first, with a text that passes the check of the text.
            let sample = SpeechText("a", markup: textMarkup)
            if let destination {
                try synthesizer.checkFile(sample, to: destination, options: options)
            } else {
                try SpeechSynthesisRequest(text: sample, options: options)
                    .validate(for: synthesizer.model.capabilities)
            }
            string = String(decoding: try await StandardInput.readToEnd(), as: UTF8.self)
        }
        let speech = SpeechText(string, markup: textMarkup)
        if let destination {
            try await synthesizer.synthesize(speech, voice: voice, to: destination, options: options)
        } else {
            try await synthesizer.speak(speech, voice: voice, options: options)
        }
    }
}
