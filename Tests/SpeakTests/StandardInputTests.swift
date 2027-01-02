import AVFAudio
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
    ///
    /// - Parameters:
    ///   - readyFile: A file that the command creates when it waits for standard input.
    ///   - standardInput: A file for the command's standard input, in place of the pipe.
    func start(
        arguments: [String],
        readyFile: URL? = nil,
        output: Pipe? = nil,
        standardInput: FileHandle? = nil
    ) throws -> (process: Process, input: Pipe, errors: Pipe, exit: AsyncStream<Void>) {
        let process = Process()
        process.executableURL = Self.products.appending(path: "speak")
        process.arguments = arguments
        if let readyFile {
            var environment = ProcessInfo.processInfo.environment
            environment["SPEAK_READY_FILE"] = readyFile.path
            process.environment = environment
        }
        let input = Pipe()
        let errors = Pipe()
        process.standardInput = standardInput ?? input
        process.standardOutput = output ?? FileHandle.nullDevice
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
        // The command creates this file after it installs its signal handlers and starts the read.
        let readyFile = FileManager.default.temporaryDirectory.appending(path: "SpeakTests-ready-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: readyFile) }
        let (process, input, errors, exit) = try start(arguments: ["--output", output.path], readyFile: readyFile)
        let clock = ContinuousClock()
        let deadline = clock.now + .seconds(20)
        while !FileManager.default.fileExists(atPath: readyFile.path), clock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        guard FileManager.default.fileExists(atPath: readyFile.path) else {
            Issue.record("The command did not start its read of standard input in 20 seconds.")
            kill(process.processIdentifier, SIGKILL)
            return
        }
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

    /// A read of standard input that fails is an error of the command, with its message, and not a crash.
    @Test func standardInputThatCannotBeReadIsAnError() async throws {
        let scratch = try makeScratch()
        defer { try? FileManager.default.removeItem(at: scratch) }
        let output = scratch.appending(path: "speech.wav")
        // A read of a directory fails.
        let descriptor = open(scratch.path, O_RDONLY)
        try #require(descriptor >= 0)
        let directory = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        let (process, _, errors, exit) = try start(arguments: ["--output", output.path], standardInput: directory)
        await waitForExit(of: process, exit)

        #expect(process.terminationReason == .exit)
        #expect(process.terminationStatus == 1)
        let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        #expect(message.hasPrefix("error: "), "\(message)")
        #expect(message.split(separator: "\n").count == 1, "\(message)")
        #expect(try FileManager.default.contentsOfDirectory(atPath: scratch.path).isEmpty)
    }

    /// An option that the synthesizer refuses is an error before the command reads standard input,
    /// so the command does not wait for input that it cannot speak.
    @Test func anOptionOutOfRangeIsAnErrorBeforeStandardInputIsRead() async throws {
        let scratch = try makeScratch()
        defer { try? FileManager.default.removeItem(at: scratch) }
        let output = scratch.appending(path: "speech.wav")
        let (process, input, errors, exit) = try start(arguments: ["--sample-rate", "0", "--output", output.path])
        // The writing end of the pipe stays open, so a read of standard input does not end.
        await waitForExit(of: process, exit)
        withExtendedLifetime(input) {}

        #expect(process.terminationReason == .exit)
        #expect(process.terminationStatus == 1)
        let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        #expect(message.hasPrefix("error: The sample rate must be"), "\(message)")
        #expect(try FileManager.default.contentsOfDirectory(atPath: scratch.path).isEmpty)
    }

    /// A file that the synthesizer refuses is also an error before the command reads standard input.
    @Test(arguments: [("speech.wav", ["--sample-rate", "4000"]), ("speech.mp3", [])])
    func aFileThatCannotBeWrittenIsAnErrorBeforeStandardInputIsRead(name: String, options: [String]) async throws {
        let scratch = try makeScratch()
        defer { try? FileManager.default.removeItem(at: scratch) }
        let output = scratch.appending(path: name)
        let (process, input, errors, exit) = try start(arguments: options + ["--output", output.path])
        // The writing end of the pipe stays open, so a read of standard input does not end.
        await waitForExit(of: process, exit)
        withExtendedLifetime(input) {}

        #expect(process.terminationReason == .exit)
        #expect(process.terminationStatus == 1)
        let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        #expect(message.hasPrefix("error: "), "\(message)")
        #expect(try FileManager.default.contentsOfDirectory(atPath: scratch.path).isEmpty)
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

    @Test func prepareHasNothingToInstallForTheSystemModel() async throws {
        let output = Pipe()
        let (process, _, errors, exit) = try start(arguments: ["prepare", "--model", "system"], output: output)
        await waitForExit(of: process, exit)

        #expect(process.terminationReason == .exit)
        #expect(process.terminationStatus == 0)
        let printed = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        #expect(printed == "nothing to install\n")
        let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        #expect(message.isEmpty)
    }

    /// Without its region, the language of a voice for `fr-FR` reads as `fr`,
    /// for which the system can select a voice for `fr-CA`.
    @Test func theListOfVoicesHasTheRegionOfEachVoice() async throws {
        let output = Pipe()
        let (process, _, _, exit) = try start(arguments: ["voices"], output: output)
        // The list can be longer than the pipe's buffer, so read it before the wait for the exit.
        let printed = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        await waitForExit(of: process, exit)

        #expect(process.terminationStatus == 0)
        for line in printed.split(separator: "\n") {
            let fields = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
            try #require(fields.count == 5, "\(line)")
            let voice = try #require(AVSpeechSynthesisVoice(identifier: fields[0]))
            #expect(fields[2] == voice.language, "\(line)")
        }
    }

    /// Runs the command with an output file and an open input pipe, and returns its status, its messages,
    /// and the names of the files that it left.
    private func run(_ arguments: [String]) async throws -> (status: Int32, message: String, names: [String]) {
        let scratch = try makeScratch()
        defer { try? FileManager.default.removeItem(at: scratch) }
        let output = scratch.appending(path: "speech.wav")
        let (process, _, errors, exit) = try start(arguments: arguments + ["--output", output.path])
        await waitForExit(of: process, exit)
        let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        return (process.terminationStatus, message, try FileManager.default.contentsOfDirectory(atPath: scratch.path))
    }

    /// `--markup ssml` gives the text to the model as SSML, as `--ssml` does:
    /// the system model refuses a text that is not an SSML document, and it speaks the same text as plain text.
    @Test(arguments: [["--markup", "ssml"], ["--ssml"], ["--ssml", "--markup", "ssml"]])
    func markupOptionSelectsSSML(flags: [String]) async throws {
        let marked = try await run(["Hello, world."] + flags)
        #expect(marked.status == 1, "\(marked.message)")
        #expect(marked.names.isEmpty)
        // A machine without a voice refuses the request for that reason, before the model reads the SSML.
        withKnownIssue("The machine has no voice, so the model does not read the SSML.") {
            #expect(marked.message == "error: The system cannot read the text as SSML.\n")
        } when: {
            marked.message.contains("no voice")
        }

        let plain = try await run(["Hello, world.", "--markup", "plain"])
        withKnownIssue("The machine has no voice, so the command cannot speak.") {
            #expect(plain.status == 0, "\(plain.message)")
            #expect(plain.names == ["speech.wav"])
        } when: {
            plain.message.contains("no voice")
        }
    }

    /// The help describes markup only for the models in this build.
    @Test func helpNamesTheMarkupOfTheBuild() async throws {
        let output = Pipe()
        let (process, _, _, exit) = try start(arguments: ["synthesize", "--help"], output: output)
        await waitForExit(of: process, exit)
        #expect(process.terminationStatus == 0)
        let help = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            .split(whereSeparator: \.isWhitespace).joined(separator: " ")
        #expect(help.contains("the system model accepts plain and ssml"))
        #if MLX
            #expect(help.contains("the caramel model accepts plain and caramel"))
            #expect(help.contains("With --markup caramel, the tags <p:200>, <p:500>, and <p:900>"))
        #else
            #expect(!help.contains("--markup caramel"))
            #expect(!help.contains("plain and caramel"))
            #expect(!help.contains("<p:"))
        #endif
        #if ZONOS3
            #expect(help.contains("The zonos3 model accepts only plain text"))
            #expect(help.contains("--instructions"))
        #else
            #expect(!help.contains("zonos3"))
            #expect(!help.contains("--instructions"))
        #endif
    }

    /// A markup that is not in the list, and two options that name different markup,
    /// are errors of the command line, before any synthesis.
    @Test func unknownOrContradictoryMarkupIsAnError() async throws {
        let unknown = try await run(["Hello.", "--markup", "html"])
        #expect(unknown.status == 64, "\(unknown.message)")
        #expect(unknown.message.contains("html"))
        #expect(unknown.names.isEmpty)

        let contradictory = try await run(["Hello.", "--ssml", "--markup", "plain"])
        #expect(contradictory.status == 64, "\(contradictory.message)")
        #expect(contradictory.message.contains("--ssml and --markup plain name different markup."))
        #expect(contradictory.names.isEmpty)
    }

    #if ZONOS3
        /// The options parse, but ZONOS3 rejects SSML before it contacts a server.
        @Test func theZonos3ModelAcceptsItsOptionsAndRefusesSSML() async throws {
            let result = try await run([
                "Hello.", "--model", "zonos3", "--ssml", "--voice", "reader", "--instructions", "Read softly.",
                "--seed", String(UInt32.max), "--temperature", "0", "--maximum-duration", "10",
                "--reference-guidance", "1", "--instruction-guidance", "2", "--tag-guidance", "5",
                "--top-p", "0.5", "--no-pauses",
            ])
            #expect(result.status == 1, "\(result.message)")
            #expect(result.message == "error: The model does not accept ssml markup. It accepts: plain.\n")
            #expect(result.names.isEmpty)
        }

        @Test(arguments: [
            ["--seed", "4294967296"], ["--temperature", "3"], ["--maximum-duration", "0"],
            ["--reference-guidance", "0"], ["--instruction-guidance", "6"], ["--tag-guidance", "nan"],
            ["--top-p", "2"],
        ])
        func theZonos3ModelRefusesInvalidOptionsBeforeReadingStandardInput(flags: [String]) async throws {
            let result = try await run(["--model", "zonos3"] + flags)
            #expect(result.status == 64, "\(result.message)")
            #expect(result.message.contains("must be"), "\(result.message)")
            #expect(result.names.isEmpty)
        }
    #endif

    #if MLX
        /// Caramel keeps its full range of seeds, including in a build that also has ZONOS3.
        @Test func caramelAcceptsA64BitSeed() async throws {
            let result = try await run(["Hello.", "--model", "caramel", "--seed", String(UInt64.max), "--ssml"])
            #expect(result.status == 1, "\(result.message)")
            #expect(result.message.contains("does not accept ssml markup"), "\(result.message)")
            #expect(result.names.isEmpty)
        }

        /// `--markup caramel` gives the text to the model with Caramel-2's markup.
        /// A model that does not accept that markup refuses the request, as for other markup.
        @Test func caramelMarkupIsAnErrorForTheSystemModel() async throws {
            let result = try await run(["I did. <p:500> I still can't believe it.", "--markup", "caramel"])
            #expect(result.status == 1, "\(result.message)")
            #expect(result.message == "error: The model does not accept caramel markup. It accepts: plain, ssml.\n")
            #expect(result.names.isEmpty)
        }

        /// `--no-mastering` gives a file of the caramel model at the vocoder's own level.
        ///
        /// The test loads Caramel-2's weights, so it runs only with `ENABLE_CARAMEL_TESTS=1`,
        /// when the model's files are installed.
        @Test(
            .enabled(if: ProcessInfo.processInfo.environment["ENABLE_CARAMEL_TESTS"] == "1"),
            .timeLimit(.minutes(5))
        )
        func noMasteringGivesAFileOfTheCaramelModelAtTheVocodersLevel() async throws {
            let scratch = try makeScratch()
            defer { try? FileManager.default.removeItem(at: scratch) }
            /// The samples of the file that the command writes for the same text, seed, and take.
            func samples(_ name: String, _ flags: [String]) async throws -> [Float] {
                let output = scratch.appending(path: name)
                let arguments = ["Hello there, my friend.", "--model", "caramel", "--seed", "7", "--takes", "1"]
                let (process, _, errors, exit) = try start(arguments: arguments + flags + ["--output", output.path])
                await waitForExit(of: process, exit)
                let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                #expect(process.terminationStatus == 0, "\(message)")
                let file = try AVAudioFile(forReading: output)
                let buffer = try #require(
                    AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))
                )
                try file.read(into: buffer)
                let channel = try #require(buffer.floatChannelData?[0])
                return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
            }
            func level(_ samples: [Float]) -> Double {
                let sum = samples.reduce(0.0) { $0 + Double($1) * Double($1) }
                return 10 * log10(sum / Double(max(samples.count, 1)))
            }
            let mastered = try await samples("mastered.caf", [])
            let plain = try await samples("plain.caf", ["--no-mastering"])
            // The two files are the same take: the mastering changes the level, and not the length.
            #expect(!plain.isEmpty && plain.count == mastered.count)
            #expect(plain != mastered)
            // The mastering brings the take to about -16 LUFS, which is over the vocoder's own level.
            #expect(level(mastered) > level(plain) + 1, "\(level(mastered)) and \(level(plain)) dBFS")
            #expect(abs(level(mastered) + 17) < 4, "\(level(mastered)) dBFS")
        }

        /// Steps or takes out of range are errors of the command line,
        /// before the command reads standard input, which stays open here.
        @Test(arguments: [["--steps", "1"], ["--steps", "65"], ["--takes", "0"], ["--takes", "5"]])
        func stepsOrTakesOutOfRangeAreAnErrorBeforeStandardInputIsRead(flags: [String]) async throws {
            let scratch = try makeScratch()
            defer { try? FileManager.default.removeItem(at: scratch) }
            let output = scratch.appending(path: "speech.wav")
            let (process, input, errors, exit) = try start(
                arguments: ["--model", "caramel"] + flags + ["--output", output.path]
            )
            await waitForExit(of: process, exit)
            withExtendedLifetime(input) {}

            #expect(process.terminationReason == .exit)
            #expect(process.terminationStatus == 64)
            let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            #expect(message.contains("must be from"), "\(message)")
            #expect(try FileManager.default.contentsOfDirectory(atPath: scratch.path).isEmpty)
        }

        /// A tone that is not one of the six is an error of the command line, before any synthesis.
        @Test func anUnknownToneIsAnError() async throws {
            let scratch = try makeScratch()
            defer { try? FileManager.default.removeItem(at: scratch) }
            let output = scratch.appending(path: "speech.wav")
            for model in ["system", "caramel"] {
                let (process, _, errors, exit) = try start(
                    arguments: ["Hello.", "--model", model, "--tone", "calm", "--output", output.path]
                )
                await waitForExit(of: process, exit)
                let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                #expect(process.terminationStatus == 64, "\(message)")
                #expect(message.contains("The tone \"calm\" is unknown."))
                #expect(message.contains("normal, thinking, happy, excited, serious, shout"))
                #expect(try FileManager.default.contentsOfDirectory(atPath: scratch.path).isEmpty)
            }
        }

        /// The system model does not read the options of the caramel model, as the caramel model ignores a rate.
        @Test func theSystemModelIgnoresTheOptionsOfTheCaramelModel() async throws {
            let scratch = try makeScratch()
            defer { try? FileManager.default.removeItem(at: scratch) }
            let output = scratch.appending(path: "speech.wav")
            let (process, _, errors, exit) = try start(
                arguments: [
                    "Hello.", "--tone", "happy", "--seed", "3", "--steps", "9", "--takes", "2", "--no-mastering",
                    "--output", output.path,
                ]
            )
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
    #endif
}
