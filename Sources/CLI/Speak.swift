import ArgumentParser
import Darwin
import Foundation
import Synchronization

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
        // The handlers are in place before the work starts, so no signal arrives too early for them.
        let signals = await SignalHandlers.install(for: [SIGINT, SIGTERM])
        let operation = Task { try await command.execute() }
        signals.onSignal { operation.cancel() }
        defer { signals.remove() }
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

/// Dispatch sources that run one handler when the process gets a signal.
final class SignalHandlers: Sendable {
    private struct State {
        var isSignalled = false
        var handler: (@Sendable () -> Void)?
        // A Dispatch source is safe to cancel from any thread.
        nonisolated(unsafe) var sources: [any DispatchSourceSignal] = []
    }

    private let state = Mutex(State())

    /// Ignores the default action of signals and watches for them.
    ///
    /// The method returns after the system has registered every source.
    /// A signal after that point is not lost and does not end the process.
    static func install(for numbers: [Int32]) async -> SignalHandlers {
        let handlers = SignalHandlers()
        for number in numbers {
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
            source.setEventHandler { handlers.signalled() }
            await withCheckedContinuation { continuation in
                source.setRegistrationHandler { continuation.resume() }
                source.activate()
            }
            handlers.state.withLock { $0.sources.append(source) }
        }
        return handlers
    }

    /// Sets what runs at a signal. It runs at once when a signal has arrived already.
    func onSignal(_ handler: @escaping @Sendable () -> Void) {
        let isSignalled = state.withLock { state in
            state.handler = handler
            return state.isSignalled
        }
        if isSignalled { handler() }
    }

    /// Stops watching for the signals.
    func remove() {
        let sources = state.withLock { state in
            defer { state.sources = [] }
            return state.sources
        }
        for source in sources { source.cancel() }
    }

    private func signalled() {
        let handler = state.withLock { state in
            state.isSignalled = true
            return state.handler
        }
        handler?()
    }
}
