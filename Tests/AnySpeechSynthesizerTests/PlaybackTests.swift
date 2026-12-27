import AVFoundation
import Foundation
import Testing

@testable import AnySpeechSynthesizer

/// Tests of playback, with an output that the tests control. They play no sound.
///
/// The default output, which uses `AVAudioEngine`, has a test only for a format that it refuses
/// before it uses the engine: a test cannot change the output device, and a CI runner can have none.
@Suite(.timeLimit(.minutes(1)))
struct PlaybackTests {
    /// A stream of a tone in pieces of one second.
    func stream(of model: FakeModel) -> SynthesisStream {
        SpeechSynthesizer(model: model).streamSynthesis(of: "Hello.")
    }

    @Test func playbackReturnsWhenEveryFrameHasPlayed() async throws {
        let model = FakeModel(pieceCount: 5, pieceLength: 24_000)
        let output = FakeOutput(.plays)
        try await SpeechPlayer.play(stream(of: model), through: output)

        #expect(output.sampleRate == 24_000)
        #expect(output.scheduled == [24_000, 24_000, 24_000, 24_000, 24_000])
        #expect(output.stopCount == 1)
        #expect(model.log.released == 1)
    }

    @Test func playbackAsksForAudioOnlyALittleAhead() async throws {
        // The output plays nothing, so the player stops asking when the output holds its lead.
        let model = FakeModel(pieceCount: 20, pieceLength: 24_000)
        let output = FakeOutput(.holds)
        let stream = stream(of: model)
        let task = Task { try await SpeechPlayer.play(stream, through: output) }
        try await TestAudio.wait { output.scheduled.count == 3 }
        try await Task.sleep(for: .milliseconds(200))
        // Three pieces are the first amount above the lead of two seconds.
        #expect(output.scheduled.count == 3)
        #expect(model.log.nextCalls == 3)

        // Cancellation stops the output and releases the executor.
        task.cancel()
        await #expect(throws: CancellationError.self) {
            try await TestAudio.result(of: task).get()
        }
        #expect(output.stopCount == 1)
        #expect(model.log.released == 1)
        #expect(model.log.nextCalls == 3)
    }

    @Test func anInterruptionOfTheOutputIsAnError() async throws {
        let model = FakeModel(pieceCount: 20, pieceLength: 24_000)
        let output = FakeOutput(.interrupts(at: 1))
        await expectError(.playbackInterrupted) {
            try await SpeechPlayer.play(stream(of: model), through: output)
        }
        // The player schedules nothing after the interruption, and it does not start again.
        #expect(output.scheduled.count == 2)
        #expect(output.stopCount == 1)
        #expect(model.log.requests.count == 1)
        #expect(model.log.released == 1)
    }

    @Test func anOutputThatStopsWithoutAReportIsAnError() async throws {
        // An engine that stops calls back for the buffers that it discards, as if they played.
        let model = FakeModel(pieceCount: 3, pieceLength: 24_000)
        let output = FakeOutput(.halts(at: 2))
        await expectError(.playbackInterrupted) {
            try await SpeechPlayer.play(stream(of: model), through: output)
        }
        #expect(output.stopCount == 1)
    }

    @Test func aModelsFailureAfterAudioIsScheduledStopsTheOutput() async throws {
        var model = FakeModel(pieceCount: 3, pieceLength: 24_000)
        model.failure = FakeEngineError(code: 9)
        let output = FakeOutput(.plays)
        await #expect(throws: FakeEngineError(code: 9)) {
            try await SpeechPlayer.play(stream(of: model), through: output)
        }
        #expect(output.scheduled.count == 3)
        #expect(output.stopCount == 1)
        #expect(model.log.released == 1)
    }

    @Test func aRefusedRequestDoesNotStartTheOutput() async throws {
        let output = FakeOutput(.plays)
        await expectError(.invalidText) {
            try await SpeechPlayer.play(SpeechSynthesizer(model: FakeModel()).streamSynthesis(of: " "), through: output)
        }
        #expect(output.sampleRate == nil)
        #expect(output.stopCount == 0)
    }

    @Test func theLastBufferIsHeardBeforePlaybackReturns() async throws {
        // The output holds the only buffer after the model has ended.
        let model = FakeModel(pieceCount: 1, pieceLength: 24_000)
        let output = FakeOutput(.holds)
        let stream = stream(of: model)
        let task = Task { try await SpeechPlayer.play(stream, through: output) }
        try await TestAudio.wait { model.log.released == 1 }
        try await Task.sleep(for: .milliseconds(300))
        #expect(output.scheduled == [24_000])
        #expect(output.stopCount == 0)

        output.playAll()
        try await TestAudio.result(of: task).get()
        #expect(output.stopCount == 1)
    }

    @Test func anInterruptionEndsAWaitForTheModel() async throws {
        // The model returns one piece, and its second call does not return.
        var model = FakeModel(pieceCount: 3, pieceLength: 1_000)
        model.blocksAfter = 1
        let output = FakeOutput(.holds)
        let stream = stream(of: model)
        let task = Task { try await SpeechPlayer.play(stream, through: output) }
        try await TestAudio.wait { model.log.blocked == 1 }
        #expect(output.scheduled == [1_000])

        output.interrupt()
        await TestAudio.expectError(.playbackInterrupted, from: task)
        #expect(output.stopCount == 1)
        #expect(model.log.released == 1)
    }

    @Test func anOutputThatStopsWithNoCallbackEndsTheLastWait() async throws {
        // The model has ended, and the output holds the buffer. Then the output stops and reports nothing.
        let model = FakeModel(pieceCount: 1, pieceLength: 1_000)
        let output = FakeOutput(.holds)
        let stream = stream(of: model)
        let task = Task { try await SpeechPlayer.play(stream, through: output) }
        try await TestAudio.wait { model.log.released == 1 && output.scheduled == [1_000] }

        output.halt()
        await TestAudio.expectError(.playbackInterrupted, from: task)
        #expect(output.stopCount == 1)
    }

    @Test func anOutputThatStopsWithNoCallbackEndsAWaitForTheModel() async throws {
        // The model returns one piece, and its second call does not return.
        // The output has less than its lead, so the player waits for the model and not for the output.
        var model = FakeModel(pieceCount: 3, pieceLength: 1_000)
        model.blocksAfter = 1
        let output = FakeOutput(.holds)
        let stream = stream(of: model)
        let task = Task { try await SpeechPlayer.play(stream, through: output) }
        try await TestAudio.wait { model.log.blocked == 1 }
        #expect(output.scheduled == [1_000])

        // The output stops and reports nothing.
        output.halt()
        await TestAudio.expectError(.playbackInterrupted, from: task)
        #expect(output.stopCount == 1)
        #expect(model.log.released == 1)
    }

    @Test func anOutputThatStopsWithNoCallbackEndsAWaitForText() async throws {
        // The first sentence plays, and the text stays open with no further element.
        let model = FakeModel(pieceCount: 1, pieceLength: 1_000)
        let output = FakeOutput(.holds)
        let (text, continuation) = AsyncStream.makeStream(of: String.self)
        continuation.yield("One. Tw")
        let stream = SpeechSynthesizer(model: model).streamSynthesis(of: text)
        let task = Task { try await SpeechPlayer.play(stream, through: output) }
        try await TestAudio.wait { model.log.released == 1 && output.scheduled == [1_000] }

        output.halt()
        await TestAudio.expectError(.playbackInterrupted, from: task)
        #expect(output.stopCount == 1)
        continuation.finish()
    }

    @Test func anOutputThatStopsWithNoCallbackEndsAWaitForItsLead() async throws {
        let model = FakeModel(pieceCount: 20, pieceLength: 24_000)
        let output = FakeOutput(.holds)
        let stream = stream(of: model)
        let task = Task { try await SpeechPlayer.play(stream, through: output) }
        try await TestAudio.wait { output.scheduled.count == 3 }

        output.halt()
        await TestAudio.expectError(.playbackInterrupted, from: task)
        #expect(output.scheduled.count == 3)
        #expect(output.stopCount == 1)
        #expect(model.log.released == 1)
    }

    @Test func theCallersTaskIsNotCancelledByAnInterruption() async throws {
        var model = FakeModel(pieceCount: 3, pieceLength: 1_000)
        model.blocksAfter = 1
        let output = FakeOutput(.holds)
        let stream = stream(of: model)
        let task = Task<Bool, any Error> {
            do {
                try await SpeechPlayer.play(stream, through: output)
            } catch {}
            return Task.isCancelled
        }
        try await TestAudio.wait { model.log.blocked == 1 }
        output.interrupt()
        #expect(try await TestAudio.result(of: task).get() == false)
    }
    // The engine raises an exception for these rates, which ends the process.
    @Test(arguments: [3_000_000, PCM.maximumSampleRate])
    func theDefaultOutputRefusesASampleRateThatTheEngineCannotPlay(sampleRate: Double) async throws {
        let format = try PCM.floatFormat(sampleRate: sampleRate, channelCount: 1, kind: .invalidResult)
        let output = EngineSpeechOutput()
        await expectError(.unsupportedConfiguration) {
            try output.start(format: format, record: PlaybackRecord())
        }
        #expect(!output.isRunning)
    }
}
