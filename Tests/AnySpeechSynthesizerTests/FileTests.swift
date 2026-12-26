import AVFoundation
import Foundation
import Synchronization
import Testing

@testable import AnySpeechSynthesizer

/// Tests of file output. They write to a new directory in the system's temporary directory.
@Suite(.timeLimit(.minutes(1)))
struct FileTests {
    @Test func aCAFFileHoldsTheSpeechExactly() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let model = FakeModel()
        let url = scratch.file("speech.caf")
        try await SpeechSynthesizer(model: model).synthesize("Hello.", to: url)

        let file = try TestAudio.read(url)
        #expect(file.sampleRate == 24_000)
        #expect(file.channels == [model.samples])
        #expect(try scratch.contents() == ["speech.caf"])
        let fileFormat = try AVAudioFile(forReading: url).fileFormat
        let format = fileFormat.streamDescription.pointee
        #expect(format.mFormatID == kAudioFormatLinearPCM)
        #expect(format.mBitsPerChannel == 32)
        #expect(format.mFormatFlags & kAudioFormatFlagIsFloat != 0)
    }

    @Test func aWAVFileHoldsSixteenBitIntegers() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        var model = FakeModel()
        // A sample above full scale is limited, and does not wrap to a negative value.
        model.pieces.append(AudioSamples([1.5, -1.5, 1, -1, 0], sampleRate: 24_000))
        // Three quarters of a level is the next level, and one quarter is not. Truncation gives 0 for all four.
        let level = Float(1.0 / 32_768)
        model.pieces.append(
            AudioSamples([0.75 * level, -0.75 * level, 0.25 * level, -0.25 * level], sampleRate: 24_000)
        )
        let url = scratch.file("speech.wav")
        try await SpeechSynthesizer(model: model).synthesize("Hello.", to: url)

        let fileFormat = try AVAudioFile(forReading: url).fileFormat
        let format = fileFormat.streamDescription.pointee
        #expect(format.mFormatID == kAudioFormatLinearPCM)
        #expect(format.mBitsPerChannel == 16)
        #expect(format.mFormatFlags & kAudioFormatFlagIsFloat == 0)
        #expect(format.mFormatFlags & kAudioFormatFlagIsSignedInteger != 0)
        #expect(format.mSampleRate == 24_000)
        #expect(format.mChannelsPerFrame == 1)
        // Each frame is 2 bytes. The header that `AVAudioFile` writes is 4,096 bytes with its padding.
        let size = try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int ?? 0
        #expect((44 ... 4_096).contains(size - 2 * model.samples.count), "\(size)")

        // Each sample is the nearest of 65,536 levels: the error is at most half a level.
        let integerFile = try AVAudioFile(forReading: url, commonFormat: .pcmFormatInt16, interleaved: false)
        let buffer = try #require(
            AVAudioPCMBuffer(
                pcmFormat: integerFile.processingFormat,
                frameCapacity: AVAudioFrameCount(integerFile.length)
            )
        )
        try integerFile.read(into: buffer)
        let codes = Array(
            UnsafeBufferPointer(start: try #require(buffer.int16ChannelData)[0], count: Int(buffer.frameLength))
        )
        #expect(codes.count == model.samples.count)
        let tone = model.samples.prefix(3_000)
        let error = zip(codes, tone).reduce(Float(0)) { max($0, abs(Float($1.0) - $1.1 * 32_768)) }
        #expect(error <= 0.5, "\(error)")
        // A sample outside full scale has the last level on its side.
        #expect(codes.dropFirst(3_000).prefix(5) == [32_767, -32_768, 32_767, -32_768, 0])
        #expect(codes.suffix(4) == [1, -1, 0, 0])
        #expect(try scratch.contents() == ["speech.wav"])
    }

    @Test func anM4AFileHoldsTheSpeechAtItsLength() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let model = FakeModel(pieceCount: 4, pieceLength: 6_000, sampleRate: 24_000)
        let url = scratch.file("speech.m4a")
        try await SpeechSynthesizer(model: model).synthesize("Hello.", to: url)

        let file = try TestAudio.read(url)
        #expect(file.sampleRate == 24_000)
        // AAC adds frames at the ends, and it is not exact.
        #expect(abs(file.channels[0].count - 24_000) < 4_096)
        #expect(abs(TestAudio.level(file.channels[0]) - TestAudio.level(model.samples)) < 0.05)
    }

    @Test(arguments: ["wav", "caf", "m4a"], [4_000, 7_999.5, 192_000.5, 384_000])
    func aSampleRateThatAFileCannotHoldIsRefusedBeforeTheModelWorks(
        fileExtension: String,
        sampleRate: Double
    ) async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let model = FakeModel()
        await expectError(.unsupportedConfiguration) {
            try await SpeechSynthesizer(model: model).synthesize(
                "Hello.",
                to: scratch.file("speech.\(fileExtension)"),
                options: SynthesisOptions(sampleRate: sampleRate)
            )
        }
        #expect(model.log.requests.isEmpty)
        #expect(try scratch.contents().isEmpty)
    }

    @Test(arguments: ["wav", "caf", "m4a"], [4_000, 200_000])
    func aModelsSampleRateThatAFileCannotHoldIsAnError(fileExtension: String, sampleRate: Double) async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.\(fileExtension)")
        try Data("old".utf8).write(to: url)
        let synthesizer = SpeechSynthesizer(model: FakeModel(sampleRate: sampleRate))
        await expectError(.unsupportedConfiguration) {
            try await synthesizer.synthesize("Hello.", to: url)
        }
        #expect(try Data(contentsOf: url) == Data("old".utf8))
        #expect(try scratch.contents() == ["speech.\(fileExtension)"])

        // A rate from the options replaces the model's rate, so the file can hold the speech.
        try await synthesizer.synthesize("Hello.", to: url, options: SynthesisOptions(sampleRate: 24_000))
        #expect(try TestAudio.read(url).sampleRate == 24_000)
    }

    @Test(arguments: ["wav", "caf"], [8_000, 192_000])
    func aFileHoldsTheLowestAndTheHighestSampleRate(fileExtension: String, sampleRate: Double) async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.\(fileExtension)")
        try await SpeechSynthesizer(model: FakeModel())
            .synthesize("Hello.", to: url, options: SynthesisOptions(sampleRate: sampleRate))
        #expect(try TestAudio.read(url).sampleRate == sampleRate)
    }

    @Test(arguments: [8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000])
    func anM4AFileHoldsEachSampleRateOfTheEncoder(sampleRate: Double) async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.m4a")
        try await SpeechSynthesizer(model: FakeModel())
            .synthesize("Hello.", to: url, options: SynthesisOptions(sampleRate: sampleRate))
        #expect(try TestAudio.read(url).sampleRate == sampleRate)
    }

    @Test(arguments: [44_056, 96_000, 192_000])
    func anM4AFileAtAnotherSampleRateIsRefused(sampleRate: Double) async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.m4a")
        // A rate from the options is refused before the model works.
        let model = FakeModel()
        await expectError(.unsupportedConfiguration) {
            try await SpeechSynthesizer(model: model)
                .synthesize("Hello.", to: url, options: SynthesisOptions(sampleRate: sampleRate))
        }
        #expect(model.log.requests.isEmpty)
        // A model's own rate is known when its first audio arrives.
        await expectError(.unsupportedConfiguration) {
            try await SpeechSynthesizer(model: FakeModel(sampleRate: sampleRate)).synthesize("Hello.", to: url)
        }
        #expect(try scratch.contents().isEmpty)
    }

    /// The header of a WAV file has an integer for the sample rate, and the header of a CAF file has a `Float64`.
    @Test func aFractionalSampleRateIsRefusedForAWAVFileAndKeptInACAFFile() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let options = SynthesisOptions(sampleRate: 22_050.5)
        let model = FakeModel()
        await expectError(.unsupportedConfiguration) {
            try await SpeechSynthesizer(model: model)
                .synthesize("Hello.", to: scratch.file("speech.wav"), options: options)
        }
        #expect(model.log.requests.isEmpty)
        // A model's own rate is known when its first audio arrives.
        await expectError(.unsupportedConfiguration) {
            try await SpeechSynthesizer(model: FakeModel(sampleRate: 22_050.5))
                .synthesize("Hello.", to: scratch.file("speech.wav"))
        }
        #expect(try scratch.contents().isEmpty)

        let url = scratch.file("speech.caf")
        try await SpeechSynthesizer(model: model).synthesize("Hello.", to: url, options: options)
        #expect(try TestAudio.read(url).sampleRate == 22_050.5)
    }

    @Test func aFileReplacesAnExistingFile() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.caf")
        try Data("old".utf8).write(to: url)
        let model = FakeModel()
        try await SpeechSynthesizer(model: model).synthesize("Hello.", to: url)
        #expect(try TestAudio.read(url).channels == [model.samples])
    }

    @Test func aFileCanHaveTheLongestNameOfTheFileSystem() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        // A name can have 255 bytes, and the temporary file must not need a longer one.
        let name = String(repeating: "a", count: 251) + ".caf"
        let model = FakeModel()
        try await SpeechSynthesizer(model: model).synthesize("Hello.", to: scratch.file(name))
        #expect(try TestAudio.read(scratch.file(name)).channels == [model.samples])
        #expect(try scratch.contents() == [name])
    }

    @Test func aFailureLeavesTheDestinationAsItWas() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        var model = FakeModel()
        model.failure = FakeEngineError()
        let synthesizer = SpeechSynthesizer(model: model)

        await #expect(throws: FakeEngineError()) {
            try await synthesizer.synthesize("Hello.", to: scratch.file("new.wav"))
        }
        #expect(try scratch.contents().isEmpty)

        let existing = scratch.file("existing.wav")
        try Data("old".utf8).write(to: existing)
        await #expect(throws: FakeEngineError()) {
            try await synthesizer.synthesize("Hello.", to: existing)
        }
        #expect(try Data(contentsOf: existing) == Data("old".utf8))
        #expect(try scratch.contents() == ["existing.wav"])
    }

    @Test func cancellationLeavesNoFile() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        var model = FakeModel(pieceCount: 1_000)
        model.delay = .milliseconds(20)
        let synthesizer = SpeechSynthesizer(model: model)
        let url = scratch.file("speech.wav")
        let task = Task { try await synthesizer.synthesize("Hello.", to: url) }
        try await Task.sleep(for: .milliseconds(150))
        task.cancel()
        await #expect(throws: CancellationError.self) {
            try await task.value
        }
        #expect(try scratch.contents().isEmpty)
    }

    @Test func cancellationAfterAWriteLeavesTheDestinationAsItWas() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.wav")
        try Data("old".utf8).write(to: url)
        // The executor returns one piece, then waits until the task is cancelled.
        var model = FakeModel(pieceCount: 3)
        model.blocksAfter = 1
        let synthesizer = SpeechSynthesizer(model: model)
        let task = Task { try await synthesizer.synthesize("Hello.", to: url) }

        try await TestAudio.wait { model.log.blocked == 1 }
        // The first piece is in the temporary file, and the destination is not opened.
        let names = try scratch.contents()
        #expect(names.count == 2)
        let temporary = try #require(names.first { $0 != "speech.wav" })
        #expect(temporary.hasPrefix(".speech."))
        #expect(temporary.hasSuffix(".wav"))
        let attributes = try FileManager.default.attributesOfItem(atPath: scratch.file(temporary).path)
        #expect((attributes[.size] as? Int ?? 0) > 0)
        #expect(try Data(contentsOf: url) == Data("old".utf8))

        task.cancel()
        await #expect(throws: CancellationError.self) {
            try await task.value
        }
        #expect(try Data(contentsOf: url) == Data("old".utf8))
        #expect(try scratch.contents() == ["speech.wav"])
        #expect(model.log.released == 1)
    }

    /// A model whose executor cancels its task and returns with no error.
    struct QuietModel: SpeechSynthesisModel {
        /// The number of pieces that the executor returns before the call that cancels.
        var pieceCount: Int
        /// Whether the call that cancels returns the end, and not a piece.
        var endsAtCancellation: Bool

        final class Executor: SpeechSynthesisExecutor {
            let model: QuietModel
            let calls = Mutex(0)

            init(model: QuietModel) {
                self.model = model
            }

            func next() async throws -> AudioSamples? {
                let call = calls.withLock { calls in
                    defer { calls += 1 }
                    return calls
                }
                if call == model.pieceCount {
                    withUnsafeCurrentTask { $0?.cancel() }
                    if model.endsAtCancellation { return nil }
                }
                return AudioSamples([0.1, 0.2], sampleRate: 24_000)
            }
        }

        func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
            Executor(model: self)
        }
    }

    @Test func audioFromACancelledCallIsNotReturned() async throws {
        // A model can return audio from a cancelled call with no error. The first pull is still a cancellation.
        let stream = SpeechSynthesizer(model: QuietModel(pieceCount: 0, endsAtCancellation: false))
            .streamSynthesis(of: "Hello.")
        let task = Task {
            var iterator = stream.makeAsyncIterator()
            return try await iterator.next()
        }
        await #expect(throws: CancellationError.self) {
            _ = try await TestAudio.result(of: task).get()
        }
    }

    @Test func aCancellationThatTheModelReportsAsTheEndWritesNoFile() async throws {
        // The model returns one piece, then returns the end from a call that was cancelled.
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.wav")
        try Data("old".utf8).write(to: url)
        let synthesizer = SpeechSynthesizer(model: QuietModel(pieceCount: 1, endsAtCancellation: true))
        let task = Task { try await synthesizer.synthesize("Hello.", to: url) }
        await #expect(throws: CancellationError.self) {
            try await TestAudio.result(of: task).get()
        }
        #expect(try Data(contentsOf: url) == Data("old".utf8))
        #expect(try scratch.contents() == ["speech.wav"])
    }

    @Test func aCancellationWhileTheFileClosesDoesNotReplaceTheDestination() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.wav")
        try Data("old".utf8).write(to: url)
        let buffer = try TestAudio.buffer(TestAudio.tone(frameCount: 1_000, sampleRate: 24_000), sampleRate: 24_000)
        nonisolated(unsafe) let samples = buffer

        // The task is cancelled after the last write and before the move.
        let task = Task {
            var staged = try StagedAudioFile(destination: url)
            try staged.write(samples)
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                try staged.replaceDestination()
            } catch {
                staged.discard()
                throw error
            }
        }
        await #expect(throws: CancellationError.self) {
            try await TestAudio.result(of: task).get()
        }
        #expect(try Data(contentsOf: url) == Data("old".utf8))
        #expect(try scratch.contents() == ["speech.wav"])
    }

    @Test func aRefusedTextCreatesNoFile() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        await expectError(.invalidText) {
            try await SpeechSynthesizer(model: FakeModel()).synthesize("", to: scratch.file("speech.wav"))
        }
        #expect(try scratch.contents().isEmpty)
    }

    @Test func aDestinationThatCannotHoldAudioIsRefusedBeforeTheModelWorks() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let model = FakeModel()
        let synthesizer = SpeechSynthesizer(model: model)
        try FileManager.default.createDirectory(at: scratch.file("folder.wav"), withIntermediateDirectories: false)

        for name in ["speech.mp3", "speech", "folder.wav"] {
            await expectError(.unsupportedConfiguration) {
                try await synthesizer.synthesize("Hello.", to: scratch.file(name))
            }
        }
        #expect(model.log.requests.isEmpty)
        #expect(try scratch.contents() == ["folder.wav"])
    }

    @Test func aLinkWithAnotherExtensionIsRefusedAndItsTargetSurvives() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let target = scratch.file("target.caf")
        try Data("old".utf8).write(to: target)
        let link = scratch.file("link.wav")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
        let model = FakeModel()

        await expectError(.unsupportedConfiguration) {
            try await SpeechSynthesizer(model: model).synthesize("Hello.", to: link)
        }
        #expect(model.log.requests.isEmpty)
        #expect(try Data(contentsOf: target) == Data("old".utf8))
        #expect(try scratch.contents() == ["link.wav", "target.caf"])
    }

    @Test func aLinkWithTheSameExtensionKeepsTheLinkAndReplacesItsTarget() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        try FileManager.default.createDirectory(at: scratch.file("folder"), withIntermediateDirectories: false)
        let target = scratch.file("folder/target.caf")
        try Data("old".utf8).write(to: target)
        let link = scratch.file("link.caf")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
        let model = FakeModel()

        try await SpeechSynthesizer(model: model).synthesize("Hello.", to: link)
        #expect(try FileManager.default.destinationOfSymbolicLink(atPath: link.path) == target.path)
        #expect(try TestAudio.read(target).channels == [model.samples])
        #expect(try scratch.contents() == ["folder", "link.caf"])
        #expect(try FileManager.default.contentsOfDirectory(atPath: scratch.file("folder").path) == ["target.caf"])
    }

    @Test(arguments: [false, true])
    func aLinkToAFileThatDoesNotExistKeepsTheLinkAndCreatesItsTarget(isRelative: Bool) async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        // The first link is reached through a link to its directory, and it names a second link.
        // A relative target starts at the directory that holds the link, and not at the path to it.
        try FileManager.default.createDirectory(at: scratch.file("a/b"), withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(
            atPath: scratch.file("folder").path,
            withDestinationPath: scratch.file("a/b").path
        )
        let targets =
            isRelative
            ? ["../second.caf", "target.caf"]
            : [scratch.file("a/second.caf").path, scratch.file("a/target.caf").path]
        try FileManager.default.createSymbolicLink(
            atPath: scratch.file("a/b/link.caf").path,
            withDestinationPath: targets[0]
        )
        try FileManager.default.createSymbolicLink(
            atPath: scratch.file("a/second.caf").path,
            withDestinationPath: targets[1]
        )
        let model = FakeModel()

        try await SpeechSynthesizer(model: model).synthesize("Hello.", to: scratch.file("folder/link.caf"))
        #expect(try TestAudio.read(scratch.file("a/target.caf")).channels == [model.samples])
        #expect(
            try FileManager.default.destinationOfSymbolicLink(atPath: scratch.file("a/b/link.caf").path) == targets[0]
        )
        #expect(
            try FileManager.default.destinationOfSymbolicLink(atPath: scratch.file("a/second.caf").path) == targets[1]
        )
        #expect(try scratch.contents() == ["a", "folder"])
        #expect(
            try FileManager.default.contentsOfDirectory(atPath: scratch.file("a").path).sorted()
                == ["b", "second.caf", "target.caf"]
        )
    }

    @Test func aLinkToAMissingFileWithAnotherExtensionIsRefused() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let link = scratch.file("link.wav")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: scratch.file("target.caf"))
        let model = FakeModel()

        await expectError(.unsupportedConfiguration) {
            try await SpeechSynthesizer(model: model).synthesize("Hello.", to: link)
        }
        #expect(model.log.requests.isEmpty)
        #expect(try scratch.contents() == ["link.wav"])
    }

    @Test func linksThatNameEachOtherAreAnErrorBeforeTheModelWorks() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let link = scratch.file("one.wav")
        try FileManager.default.createSymbolicLink(atPath: link.path, withDestinationPath: "two.wav")
        try FileManager.default.createSymbolicLink(atPath: scratch.file("two.wav").path, withDestinationPath: "one.wav")
        let model = FakeModel()
        do {
            try await SpeechSynthesizer(model: model).synthesize("Hello.", to: link)
            Issue.record("No error was thrown.")
        } catch {
            #expect((error as? POSIXError)?.code == .ELOOP, "\(error)")
        }
        #expect(model.log.requests.isEmpty)
        #expect(try FileManager.default.destinationOfSymbolicLink(atPath: link.path) == "two.wav")
        #expect(try scratch.contents() == ["one.wav", "two.wav"])
    }

    @Test func aDirectoryThatDoesNotExistIsAnErrorBeforeTheModelWorks() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let model = FakeModel()
        do {
            try await SpeechSynthesizer(model: model).synthesize("Hello.", to: scratch.file("missing/speech.wav"))
            Issue.record("No error was thrown.")
        } catch {
            // The file system's error arrives with its own type.
            #expect((error as? CocoaError)?.code == .fileNoSuchFile, "\(error)")
        }
        #expect(model.log.requests.isEmpty)
        #expect(try scratch.contents().isEmpty)
    }

    @Test func aDirectoryThatCannotBeWrittenToIsAnErrorBeforeTheModelWorks() async throws {
        let scratch = try Scratch()
        let folder = scratch.file("locked")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: folder.path)
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: folder.path)
            scratch.remove()
        }
        let model = FakeModel()
        do {
            try await SpeechSynthesizer(model: model).synthesize("Hello.", to: folder.appending(path: "speech.wav"))
            Issue.record("No error was thrown.")
        } catch {
            #expect((error as? CocoaError)?.code == .fileWriteNoPermission, "\(error)")
        }
        #expect(model.log.requests.isEmpty)
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.path).isEmpty)
    }
}
