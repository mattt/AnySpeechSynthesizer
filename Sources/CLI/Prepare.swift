import AnySpeechSynthesizer
import ArgumentParser

struct Prepare: CancellableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Download and install the model's assets.",
        discussion: "The system model needs no assets, so the command has nothing to install for it."
    )

    @OptionGroup(title: "Model Options") var model: ModelOptions

    @concurrent func execute() async throws {
        let synthesizer = model.synthesizer()
        guard let request = try await synthesizer.assetInstallationRequest() else {
            print("nothing to install")
            return
        }
        try await request.downloadAndInstall()
        print("installed")
    }
}
