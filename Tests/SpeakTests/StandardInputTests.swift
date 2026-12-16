import Foundation
import Testing

/// Tests that run the `speak` command as a process. They play no sound: each run writes a file or is stopped first.
@Suite(.timeLimit(.minutes(1)))
struct StandardInputTests {
    /// The directory of the built products, which has the command next to the test bundle.
    static var products: URL {
        Bundle(for: Marker.self).bundleURL.deletingLastPathComponent()
    }

    /// A class of this module, whose bundle is the test bundle.
    private final class Marker: NSObject {}

    /// A directory for one test's files.
    func makeScratch() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: "SpeakTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    /// Starts the command with a pipe for its standard input.
    func start(arguments: [String]) throws -> (process: Process, input: Pipe, errors: Pipe, exit: AsyncStream<Void>) {
        let process = Process()
        process.executableURL = Self.products.appending(path: "speak")
        process.arguments = arguments
        let input = Pipe()
        let errors = Pipe()
        process.standardInput = input
        process.standardOutput = FileHandle.nullDevice
        process.standardError = errors
        let (exit, finish) = AsyncStream<Void>.makeStream()
        process.terminationHandler = { _ in finish.finish() }
        try process.run()
        return (process, input, errors, exit)
    }

    /// Waits for a process to exit, and kills a process that does not exit in time.
    func waitForExit(of process: Process, _ exit: AsyncStream<Void>) async {
        let watchdog = Task {
            try await Task.sleep(for: .seconds(20))
            kill(process.processIdentifier, SIGKILL)
        }
        for await _ in exit {}
        watchdog.cancel()
    }

    @Test(arguments: [SIGINT, SIGTERM])
    func aSignalEndsACommandThatWaitsForStandardInput(signal: Int32) async throws {
        let scratch = try makeScratch()
        defer { try? FileManager.default.removeItem(at: scratch) }
        let output = scratch.appending(path: "speech.wav")
        let (process, input, errors, exit) = try start(arguments: ["--output", output.path])
        // Give the command time to install its signal handlers and to start the read.
        try await Task.sleep(for: .seconds(1))
        #expect(process.isRunning)
        // The writing end of the pipe stays open, so the read does not end by itself.
        kill(process.processIdentifier, signal)
        await waitForExit(of: process, exit)
        withExtendedLifetime(input) {}

        #expect(process.terminationReason == .exit)
        #expect(process.terminationStatus == 130)
        let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        #expect(message == "Cancelled.\n")
        #expect(try FileManager.default.contentsOfDirectory(atPath: scratch.path).isEmpty)
    }

    @Test func standardInputThatEndsIsSpokenToAFile() async throws {
        let scratch = try makeScratch()
        defer { try? FileManager.default.removeItem(at: scratch) }
        let output = scratch.appending(path: "speech.wav")
        let (process, input, errors, exit) = try start(arguments: ["--output", output.path])
        try input.fileHandleForWriting.write(contentsOf: Data("Hello from standard input.".utf8))
        try input.fileHandleForWriting.close()
        await waitForExit(of: process, exit)

        let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        let names = try FileManager.default.contentsOfDirectory(atPath: scratch.path)
        withKnownIssue("The machine has no voice, so the command cannot speak.") {
            #expect(process.terminationStatus == 0, "\(message)")
            #expect(names == ["speech.wav"])
        } when: {
            message.contains("no voice")
        }
    }

    @Test func aWordThatIsASubcommandIsSpokenWithTheSynthesizeSubcommand() async throws {
        let scratch = try makeScratch()
        defer { try? FileManager.default.removeItem(at: scratch) }
        let output = scratch.appending(path: "speech.wav")
        let (process, _, errors, exit) = try start(arguments: ["synthesize", "status", "--output", output.path])
        await waitForExit(of: process, exit)

        let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        let names = try FileManager.default.contentsOfDirectory(atPath: scratch.path)
        withKnownIssue("The machine has no voice, so the command cannot speak.") {
            #expect(process.terminationStatus == 0, "\(message)")
            #expect(names == ["speech.wav"])
        } when: {
            message.contains("no voice")
        }
    }
}
