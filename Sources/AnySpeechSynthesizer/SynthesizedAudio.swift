import AVFoundation

/// A piece of synthesized speech.
///
/// The value holds the speech as ``samples``, which do not change,
/// so it is safe to send between tasks.
/// For `AVAudioEngine` or `AVAudioFile`, ask for a buffer:
///
/// ```swift
/// let audio = try await synthesizer.synthesize("Hello.")
/// let buffer = audio.makeBuffer()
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
    public func makeBuffer() -> AVAudioPCMBuffer {
        do {
            let format = try PCM.floatFormat(
                sampleRate: samples.sampleRate,
                channelCount: samples.channelCount,
                kind: .invalidResult
            )
            return try PCM.buffer(from: samples, format: format)
        } catch {
            // The synthesizer checked the rate and the channel count, so only an allocation can fail.
            preconditionFailure("An audio buffer could not be made: \(error)")
        }
    }

    init(samples: AudioSamples, framePosition: AVAudioFramePosition) {
        self.samples = samples
        self.framePosition = framePosition
    }
}
