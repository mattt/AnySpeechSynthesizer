/// Audio as one array of Float32 samples for each channel, with its sample rate.
///
/// A ``SpeechSynthesisExecutor`` returns this type.
/// It is a value type, so it crosses concurrency domains without a copy of an audio buffer,
/// and an engine can make it from its own array type directly.
///
/// The sample rate is part of the value because an engine can learn its rate
/// only when the audio arrives: the voices of the system model have different rates.
public struct AudioSamples: Sendable, Equatable {
    /// The samples of each channel.
    /// Every channel has the same number of samples.
    public var channels: [[Float]]

    /// The sample rate of the audio, in hertz.
    public var sampleRate: Double

    /// Creates audio from the samples of each channel.
    ///
    /// - Parameters:
    ///   - channels: The samples of each channel, all with the same count.
    ///   - sampleRate: The sample rate of the audio, in hertz.
    public init(channels: [[Float]], sampleRate: Double) {
        precondition(
            channels.allSatisfy { $0.count == channels.first?.count },
            "Every channel must have the same number of samples."
        )
        self.channels = channels
        self.sampleRate = sampleRate
    }

    /// Creates audio with one channel.
    ///
    /// - Parameters:
    ///   - samples: The samples of the channel.
    ///   - sampleRate: The sample rate of the audio, in hertz.
    public init(_ samples: [Float], sampleRate: Double) {
        self.channels = [samples]
        self.sampleRate = sampleRate
    }

    /// The number of channels.
    public var channelCount: Int { channels.count }

    /// The number of frames, which is the number of samples in each channel.
    public var frameCount: Int { channels.first?.count ?? 0 }
}

extension AudioSamples {
    /// Whether every channel has the same number of samples.
    ///
    /// The initializer checks this, but ``channels`` can change afterward.
    var hasEqualChannelLengths: Bool {
        channels.allSatisfy { $0.count == frameCount }
    }
}
