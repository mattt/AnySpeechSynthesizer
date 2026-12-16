import AVFoundation
import Foundation
import Testing

@testable import AnySpeechSynthesizer

/// Tests of file output. They write to a new directory in the system's temporary directory.
@Suite(.timeLimit(.minutes(1)))
struct FileTests {
    @Test(arguments: ["wav", "caf"])
    func aPCMFileHoldsTheSpeechExactly(fileExtension: String) async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let model = FakeModel()
        let url = scratch.file("speech.\(fileExtension)")
        try await SpeechSynthesizer(model: model).synthesize("Hello.", to: url)

        let file = try TestAudio.read(url)
        #expect(file.sampleRate == 24_000)
        #expect(file.channels == [model.samples])
        #expect(try scratch.contents() == ["speech.\(fileExtension)"])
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

    @Test func aFileReplacesAnExistingFile() async throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let url = scratch.file("speech.wav")
        try Data("old".utf8).write(to: url)
        let model = FakeModel()
        try await SpeechSynthesizer(model: model).synthesize("Hello.", to: url)
        #expect(try TestAudio.read(url).channels == [model.samples])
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
}
