import AnySpeechSynthesizer
import ArgumentParser
import Foundation

struct Prepare: CancellableCommand {
    #if MLX
        static let configuration = CommandConfiguration(
            abstract: "Download and install the model's assets.",
            discussion: """
                The system model needs no assets, so the command has nothing to install for it. \
                The caramel model needs five files of 2.4 GB in total, which go into the Hugging Face cache. \
                A file that is already in the cache is verified and not downloaded again.
                """
        )
    #else
        static let configuration = CommandConfiguration(
            abstract: "Download and install the model's assets.",
            discussion: "The system model needs no assets, so the command has nothing to install for it."
        )
    #endif

    @OptionGroup(title: "Model Options") var model: ModelOptions

    @concurrent func execute() async throws {
        let synthesizer = model.synthesizer()
        guard let request = try await synthesizer.assetInstallationRequest() else {
            print("nothing to install")
            return
        }
        // The report is a child task, so it ends with the installation,
        // and a cancellation of this task reaches the installation directly.
        try await withThrowingDiscardingTaskGroup { group in
            group.addTask {
                // The count is of bytes in the cache, before their verification: a file from the cache counts at once.
                // Report only while the count changes.
                var reported: Int64 = 0
                while (try? await Task.sleep(for: .seconds(1))) != nil {
                    let completed = request.progress.completedUnitCount
                    guard completed != reported else { continue }
                    reported = completed
                    let megabytes = (completed / 1_000_000, request.progress.totalUnitCount / 1_000_000)
                    FileHandle.standardError.write(Data("Prepared \(megabytes.0) of \(megabytes.1) MB\n".utf8))
                }
            }
            try await request.downloadAndInstall()
            group.cancelAll()
        }
        print("installed")
    }
}
