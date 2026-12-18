import Foundation
import Synchronization

/// Reads standard input in a way that a cancelled task can leave.
enum StandardInput {
    /// The name of an environment variable with the path of a file.
    ///
    /// When the variable is set, the command creates the file when a read of standard input waits
    /// and a cancellation can end the wait. The package's tests use it; the command's help does not list it.
    static let readyFileVariable = "SPEAK_READY_FILE"

    /// Reads standard input to its end.
    ///
    /// A read of a pipe or a terminal blocks until the writer closes it, and nothing can interrupt the read.
    /// So the read runs on its own thread, and a cancelled task stops waiting for it.
    /// The thread stays blocked until the process exits, which the command does after a cancellation.
    ///
    /// - Throws: `CancellationError` when the task is cancelled before the input ends,
    ///   or the error of a read that fails.
    static func readToEnd() async throws -> Data {
        let result = Result()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                guard result.wait(with: continuation) else { return }
                Thread.detachNewThread {
                    // A read that fails, such as the read of a directory, throws here.
                    // `readDataToEndOfFile()` raises an exception for it, which ends the process.
                    result.finish(Swift.Result { try FileHandle.standardInput.readToEnd() ?? Data() })
                }
                // The package's tests wait for this file before they send a signal.
                if let path = ProcessInfo.processInfo.environment[readyFileVariable] {
                    FileManager.default.createFile(atPath: path, contents: nil)
                }
            }
        } onCancel: {
            result.finish(.failure(CancellationError()))
        }
    }

    /// The outcome of one read, which the reading thread or a cancellation sets once.
    private final class Result: Sendable {
        private enum State {
            case idle
            case waiting(CheckedContinuation<Data, any Error>)
            case finished
        }

        private let state = Mutex(State.idle)

        /// Stores the continuation of the waiting task.
        ///
        /// - Returns: `false` when the outcome is set already; the continuation is then resumed.
        func wait(with continuation: CheckedContinuation<Data, any Error>) -> Bool {
            let isWaiting = state.withLock { state in
                guard case .idle = state else { return false }
                state = .waiting(continuation)
                return true
            }
            // Only a cancellation finishes before the read starts.
            if !isWaiting { continuation.resume(throwing: CancellationError()) }
            return isWaiting
        }

        /// Sets the outcome. The first outcome is the one that counts.
        func finish(_ outcome: Swift.Result<Data, any Error>) {
            let continuation = state.withLock { state -> CheckedContinuation<Data, any Error>? in
                defer { state = .finished }
                guard case .waiting(let continuation) = state else { return nil }
                return continuation
            }
            continuation?.resume(with: outcome)
        }
    }
}
