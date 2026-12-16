import AVFoundation

/// Conversions between audio buffers and ``AudioSamples``.
enum PCM {
    /// The largest channel count of a format, which is the largest count of a discrete channel layout.
    static let maximumChannelCount = 0xFFFF

    /// The largest sample rate of a format, in hertz.
    /// It is far above any rate of real audio, and it keeps frame counts in range.
    static let maximumSampleRate = 16_777_216.0

    /// Returns the deinterleaved Float32 format for a sample rate and a channel count.
    ///
    /// The values can come from a caller's options or from a model,
    /// so the method checks them before it converts them to unsigned integers.
    ///
    /// - Parameter kind: The kind of the error for values that are out of range.
    static func floatFormat(
        sampleRate: Double,
        channelCount: Int,
        kind: SpeechSynthesisError.Kind
    ) throws -> AVAudioFormat {
        let message =
            "Audio must have a channel and a positive sample rate; "
            + "it has \(channelCount) channels at \(sampleRate) Hz."
        guard sampleRate.isFinite, sampleRate > 0, sampleRate <= maximumSampleRate,
            (1 ... maximumChannelCount).contains(channelCount)
        else {
            throw SpeechSynthesisError(kind: kind, message: message)
        }
        var description = AudioStreamBasicDescription(
            mSampleRate: sampleRate,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved,
            mBytesPerPacket: 4,
            mFramesPerPacket: 1,
            mBytesPerFrame: 4,
            mChannelsPerFrame: UInt32(channelCount),
            mBitsPerChannel: 32,
            mReserved: 0
        )
        let layout =
            channelCount > 2
            ? AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | UInt32(channelCount))
            : nil
        guard let format = AVAudioFormat(streamDescription: &description, channelLayout: layout) else {
            throw SpeechSynthesisError(kind: kind, message: message)
        }
        return format
    }

    /// Copies the samples of a PCM buffer as Float32 values.
    ///
    /// The buffer can hold Float32, Int16, or Int32 samples, interleaved or not.
    /// Integer samples are scaled to the range from -1 through 1.
    ///
    /// - Returns: The samples, or `nil` for a buffer in another format.
    static func samples(from buffer: AVAudioPCMBuffer) -> AudioSamples? {
        let frameCount = Int(buffer.frameLength)
        let channelCount = Int(buffer.format.channelCount)
        let stride = buffer.stride

        func channels<Sample>(
            _ data: UnsafePointer<UnsafeMutablePointer<Sample>>,
            _ convert: (Sample) -> Float
        ) -> [[Float]] {
            (0 ..< channelCount).map { channel in
                var values = [Float](repeating: 0, count: frameCount)
                // An interleaved buffer has one pointer, and each channel is every `stride`-th sample.
                let (base, offset) = stride > 1 ? (data[0], channel) : (data[channel], 0)
                for frame in 0 ..< frameCount {
                    values[frame] = convert(base[frame * stride + offset])
                }
                return values
            }
        }

        // Every channel has `frameCount` samples, so the throwing initializer cannot fail.
        func equal(_ channels: [[Float]]) -> AudioSamples? {
            try? AudioSamples(channels: channels, sampleRate: buffer.format.sampleRate)
        }
        if let data = buffer.floatChannelData {
            return equal(channels(data) { $0 })
        }
        if let data = buffer.int16ChannelData {
            return equal(channels(data) { Float($0) / 32_768 })
        }
        if let data = buffer.int32ChannelData {
            return equal(channels(data) { Float($0) / 2_147_483_648 })
        }
        return nil
    }

    /// Copies the samples of a deinterleaved Float32 buffer that the package made.
    static func floatSamples(from buffer: AVAudioPCMBuffer) -> AudioSamples {
        samples(from: buffer)
            ?? AudioSamples(channelCount: Int(buffer.format.channelCount), sampleRate: buffer.format.sampleRate)
    }

    /// Makes a deinterleaved Float32 buffer that holds a copy of samples.
    static func buffer(from samples: AudioSamples, format: AVAudioFormat) throws -> AVAudioPCMBuffer {
        let frameCount = samples.frameCount
        guard frameCount <= Int(Int32.max), samples.channelCount == Int(format.channelCount) else {
            throw SpeechSynthesisError.invalidResult(
                "The audio has \(samples.channelCount) channels of \(frameCount) samples, "
                    + "and the format has \(format.channelCount) channels."
            )
        }
        guard
            let buffer = AVAudioPCMBuffer(
                pcmFormat: format,
                frameCapacity: AVAudioFrameCount(max(frameCount, 1))
            ),
            let data = buffer.floatChannelData
        else {
            throw SpeechSynthesisError(kind: .backendFailure, message: "An audio buffer could not be allocated.")
        }
        for (channel, values) in samples.channels.enumerated() {
            values.withUnsafeBufferPointer { source in
                if let base = source.baseAddress {
                    data[channel].update(from: base, count: frameCount)
                }
            }
        }
        buffer.frameLength = AVAudioFrameCount(frameCount)
        return buffer
    }
}
