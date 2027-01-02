import AnySpeechSynthesizer
import ArgumentParser

struct Status: CancellableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Check that the model can run and has its assets, without downloading."
    )

    @OptionGroup(title: "Model Options") var model: ModelOptions

    @concurrent func execute() async throws {
        let synthesizer = model.synthesizer()
        #if ZONOS3
            // The model's synchronous availability check cannot contact the server.
            if model.model == .zonos3 {
                do {
                    _ = try await synthesizer.voices()
                    print("available")
                } catch is SpeechSynthesisError {
                    print("unavailable")
                }
                return
            }
        #endif
        // A model without its files is unavailable, and it returns a request for them.
        if try await synthesizer.assetInstallationRequest() != nil {
            print("assets not installed")
        } else {
            print(synthesizer.isAvailable ? "available" : "unavailable")
        }
    }
}
