import ArgumentParser
import Darwin
import Foundation

@main
struct Speak: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "speak",
        abstract: "Turn text into speech, and play it or write it to an audio file.",
        discussion: """
            SIGINT and SIGTERM cancel the operation and remove an unfinished output file. \
            A first argument that is the name of a subcommand selects that subcommand. \
            To speak such a word, name the subcommand: speak synthesize "status".
            """,
        subcommands: [Synthesize.self, Voices.self, Status.self, Prepare.self],
        defaultSubcommand: Synthesize.self
    )
}

/// A subcommand whose operation SIGINT and SIGTERM cancel.
///
/// Cancellation prints "Cancelled." and exits with status 130;
/// other errors print `error: <description>` and exit with status 1.
protocol CancellableCommand: AsyncParsableCommand, Sendable {
    func execute() async throws
}

extension CancellableCommand {
    mutating func run() async throws {
        let command = self
        let operation = Task { try await command.execute() }
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)
        let signals = [SIGINT, SIGTERM].map { number in
            let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
            source.setEventHandler { @Sendable in operation.cancel() }
            source.activate()
            return source
        }
        defer { for source in signals { source.cancel() } }
        do {
            try await operation.value
        } catch is CancellationError {
            FileHandle.standardError.write(Data("Cancelled.\n".utf8))
            throw ExitCode(130)
        } catch {
            FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
            throw ExitCode.failure
        }
    }
}
