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
            if let filter {
                guard
                    voice.languages.contains(where: { candidate in
                        candidate.languageCode == filter.languageCode
                            && (filter.region == nil || candidate.region == filter.region)
                    })
                else { continue }
            }
            let fields = [
                voice.id,
                voice.name,
                voice.languages.map(\.minimalIdentifier).joined(separator: ","),
                voice.quality?.rawValue ?? "",
                voice.traits.map(\.rawValue).sorted().joined(separator: ","),
            ]
            print(fields.joined(separator: "\t"))
        }
    }
}
