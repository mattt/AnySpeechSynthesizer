/// Audio as one array of Float32 samples for each channel, with its sample rate.
///
/// A ``SpeechSynthesisExecutor`` returns this type, and a ``SynthesizedAudio`` holds it.
/// It is a value type, so it crosses concurrency domains without a copy of an audio buffer,
/// and an engine can make it from its own array type directly.
///
/// Every channel has the same number of samples.
/// The initializer checks this, and the channels cannot change afterward.
///
/// The sample rate is part of the value because an engine can learn its rate
/// only when the audio arrives: the voices of the system model have different rates.
public struct AudioSamples: Sendable, Equatable {
    /// The samples of each channel.
    /// Every channel has the same number of samples.
    public private(set) var channels: [[Float]]

    /// The sample rate of the audio, in hertz.
    public let sampleRate: Double

    /// Creates audio from the samples of each channel.
    ///
    /// - Parameters:
    ///   - channels: The samples of each channel, all with the same count.
    ///   - sampleRate: The sample rate of the audio, in hertz.
    /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/invalidResult``
    ///   when the channels have different numbers of samples.
    public init(channels: [[Float]], sampleRate: Double) throws {
        guard channels.allSatisfy({ $0.count == channels.first?.count }) else {
            throw SpeechSynthesisError.invalidResult(
                "Every channel must have the same number of samples; the channels have \(channels.map(\.count))."
            )
        }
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
    /// Creates audio with no frames.
    init(channelCount: Int, sampleRate: Double) {
        self.channels = Array(repeating: [], count: channelCount)
        self.sampleRate = sampleRate
    }

    /// Creates audio from channels that the caller knows to have one length.
    init(equalChannels channels: [[Float]], sampleRate: Double) {
        self.channels = channels
        self.sampleRate = sampleRate
    }

    /// Returns the frames in a range.
    func frames(in range: Range<Int>) -> AudioSamples {
        AudioSamples(equalChannels: channels.map { Array($0[range]) }, sampleRate: sampleRate)
    }

    /// Appends the frames of audio with the same channel count.
    mutating func append(_ other: AudioSamples) {
        precondition(other.channelCount == channelCount, "The channel counts differ.")
        for channel in channels.indices {
            channels[channel] += other.channels[channel]
        }
    }

    /// Multiplies every sample by a gain.
    mutating func scale(by gain: Float) {
        for channel in channels.indices {
            for index in channels[channel].indices {
                channels[channel][index] *= gain
            }
        }
    }
}
