import AVFoundation

/// Plays a stream of speech through the default output device.
enum SpeechPlayer {
    /// The most audio that waits in the player, in seconds.
    ///
    /// The player asks the stream for more only below this amount,
    /// so a model that makes audio on demand stays a little ahead of the playback and no further.
    private static let lead = 2.0

    /// Plays every piece of a stream and returns when the last frame has played.
    static func play(
        _ stream: SynthesisStream,
        isolation actor: isolated (any Actor)? = #isolation
    ) async throws {
        let engine = AVAudioEngine()
        let player = AVAudioPlayerNode()
        var isStarted = false
        defer {
            if isStarted {
                player.stop()
                engine.stop()
            }
        }

        // Each buffer reports its frames here when the output device has played them.
        let (played, report) = AsyncStream<AVAudioFrameCount>.makeStream()
        var events = played.makeAsyncIterator()
        var scheduled = 0.0
        var finished = 0.0

        var iterator = stream.makeAsyncIterator()
        while let audio = try await iterator.next(isolation: actor) {
            let sampleRate = audio.buffer.format.sampleRate
            if !isStarted {
                engine.attach(player)
                engine.connect(player, to: engine.mainMixerNode, format: audio.buffer.format)
                do {
                    try engine.start()
                } catch {
                    throw SpeechSynthesisError.backendFailure(underlying: error)
                }
                isStarted = true
                player.play()
            }
            let frames = audio.buffer.frameLength
            player.scheduleBuffer(audio.buffer, completionCallbackType: .dataPlayedBack) { _ in
                report.yield(frames)
            }
            scheduled += Double(frames)
            while (scheduled - finished) / sampleRate > lead {
                // The events end early only when the task is cancelled.
                guard let frames = await events.next(isolation: actor) else { break }
                finished += Double(frames)
            }
            try Task.checkCancellation()
        }
        while finished < scheduled {
            guard let frames = await events.next(isolation: actor) else { break }
            finished += Double(frames)
        }
        try Task.checkCancellation()
    }
}
