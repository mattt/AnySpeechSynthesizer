import AVFoundation

/// A piece of synthesized speech.
///
/// The ``buffer`` is deinterleaved Float32 audio, which `AVAudioEngine` and `AVAudioFile` take directly.
/// Its sample rate is the model's own, unless ``SynthesisOptions/sampleRate`` names another,
/// so read the rate from the buffer's format:
///
/// ```swift
/// let audio = try await synthesizer.synthesize("Hello.")
/// let seconds = Double(audio.buffer.frameLength) / audio.buffer.format.sampleRate
/// ```
///
/// All the pieces of one stream have the same format.
public struct SynthesizedAudio: @unchecked Sendable {
    /// The speech, as deinterleaved Float32 audio.
    ///
    /// The package made this buffer and does not use it again. Do not change it
    /// while another task reads it.
    public let buffer: AVAudioPCMBuffer

    /// The position of the buffer's first frame in the speech of the whole text.
    ///
    /// The first piece of a stream has position 0,
    /// and each later piece starts where the piece before it ends.
    public let framePosition: AVAudioFramePosition

    /// The length of the piece, in seconds.
    public var duration: TimeInterval {
        Double(buffer.frameLength) / buffer.format.sampleRate
    }

    init(owning buffer: AVAudioPCMBuffer, framePosition: AVAudioFramePosition) {
        self.buffer = buffer
        self.framePosition = framePosition
    }
}
