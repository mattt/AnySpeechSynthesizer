import AnySpeechSynthesizer
import ArgumentParser
import Foundation

struct Voices: CancellableCommand {
    static let configuration = CommandConfiguration(
        abstract: "List the model's voices.",
        discussion: """
            Each line has the identifier, the name, the languages, the quality, and the traits of a voice, \
            separated by tabs.
            """
    )

    @Option(help: ArgumentHelp("List only the voices for a language, such as en or en-GB.", valueName: "tag"))
    var language: String?

    @OptionGroup(title: "Model Options") var model: ModelOptions

    @concurrent func execute() async throws {
        let filter = language.map { Locale.Language(identifier: $0) }
        for voice in try await model.synthesizer().voices() {
            if let filter, !voice.supports(filter) { continue }
            let fields = [
                voice.id,
                voice.name,
                voice.languages.map(Self.identifier(of:)).joined(separator: ","),
                voice.quality?.rawValue ?? "",
                voice.traits.map(\.rawValue).sorted().joined(separator: ","),
            ]
            print(fields.joined(separator: "\t"))
        }
    }

    /// Returns the minimal identifier of a language, and its region when the language states one, such as `fr-FR`.
    ///
    /// The minimal identifier leaves out a usual region. For the `fr` that remains, the system chooses a region,
    /// so it can select another voice than the one in the list.
    private static func identifier(of language: Locale.Language) -> String {
        let minimal = language.minimalIdentifier
        guard let region = language.region, Locale.Language(identifier: minimal).region == nil else { return minimal }
        return "\(minimal)-\(region.identifier)"
    }
}
