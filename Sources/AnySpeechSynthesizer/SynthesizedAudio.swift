import AVFoundation

/// A piece of synthesized speech.
///
/// The value holds the speech as ``samples``, which do not change,
/// so it is safe to send between tasks.
/// For `AVAudioEngine` or `AVAudioFile`, ask for a buffer:
///
/// ```swift
/// let audio = try await synthesizer.synthesize("Hello.")
/// let buffer = try audio.makeBuffer()
/// print(audio.duration, buffer.format.sampleRate)
/// ```
///
/// The sample rate is the model's own, unless ``SynthesisOptions/sampleRate`` names another.
/// All the pieces of one stream have the same sample rate and channel count.
public struct SynthesizedAudio: Sendable, Equatable {
    /// The speech, as Float32 samples for each channel.
    public let samples: AudioSamples

    /// The position of the first frame in the speech of the whole text.
    ///
    /// The first piece of a stream has position 0,
    /// and each later piece starts where the piece before it ends.
    public let framePosition: AVAudioFramePosition

    /// The words whose starts are in this piece, or `nil` when the model has given no word markers.
    ///
    /// A model that gives markers gives an array for every piece,
    /// which is empty for a piece in which no word starts.
    /// A model that learns during the speech whether its engine reports markers, as the system model does,
    /// gives `nil` until the engine has reported the first one.
    /// So `nil` for every piece, or for the one value of all the speech, means that the speech has no markers.
    /// The markers are in the order in which the model reported them.
    /// Each marker is in the piece that has its frame, also when the synthesizer changes the sample rate,
    /// if the model reports it no later than the call after the one that returns the audio of the word.
    /// A marker that the model reports later than that is in a later piece,
    /// so read ``WordMarker/framePosition`` and not the piece's position.
    public let wordMarkers: [WordMarker]?

    /// The length of the piece, in seconds.
    public var duration: TimeInterval {
        Double(samples.frameCount) / samples.sampleRate
    }

    /// Makes a buffer with a copy of the speech, as deinterleaved Float32 audio.
    ///
    /// Each call makes a new buffer that belongs to the caller.
    /// `AVAudioPCMBuffer` is not safe to share between tasks, so the value does not keep one.
    ///
    /// - Returns: A buffer in the standard format for the speech's sample rate and channel count.
    /// - Throws: A ``SpeechSynthesisError`` when a buffer cannot hold the speech:
    ///   the speech has more than 2,147,483,647 frames, or the system cannot allocate the buffer.
    public func makeBuffer() throws -> AVAudioPCMBuffer {
        let format = try PCM.floatFormat(
            sampleRate: samples.sampleRate,
            channelCount: samples.channelCount,
            kind: .invalidResult
        )
        return try PCM.buffer(from: samples, format: format)
    }

    init(samples: AudioSamples, framePosition: AVAudioFramePosition, wordMarkers: [WordMarker]? = nil) {
        self.samples = samples
        self.framePosition = framePosition
        self.wordMarkers = wordMarkers
    }
}
