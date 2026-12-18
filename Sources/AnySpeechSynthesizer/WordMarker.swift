import AVFoundation

extension SynthesizedAudio {
    /// The place of a spoken word, in the text and in the speech.
    ///
    /// A model that knows when it speaks each word gives markers, and ``SynthesizedAudio/wordMarkers`` has them.
    /// Use them to highlight the text while the speech plays, or to make captions:
    ///
    /// ```swift
    /// let text = "One two three."
    /// let audio = try await synthesizer.synthesize(text)
    /// for marker in audio.wordMarkers ?? [] {
    ///     guard let range = marker.range(in: text) else { continue }
    ///     let seconds = Double(marker.framePosition) / audio.samples.sampleRate
    ///     print(text[range], seconds)
    /// }
    /// ```
    public struct WordMarker: Sendable, Hashable {
        /// The range of the word in the text, in UTF-16 code units.
        ///
        /// The text is the string that you gave: for SSML, the range is in the SSML source.
        /// For text that you gave in pieces, the range is in all the pieces together, in their order.
        /// The range is in UTF-16 code units because the engines count that way,
        /// and because the offsets stay correct for a copy of the text. Use ``range(in:)`` for a `String`.
        ///
        /// What a word is depends on the model: one model includes a full stop in the last word, and another does not.
        public let textRange: Range<Int>

        /// The frame at which the word starts, in the speech of the whole text.
        ///
        /// The position counts frames at the sample rate of the audio,
        /// from the same start as ``SynthesizedAudio/framePosition``.
        public let framePosition: AVAudioFramePosition

        /// Creates a marker.
        ///
        /// - Parameters:
        ///   - textRange: The range of the word in the text, in UTF-16 code units.
        ///   - framePosition: The frame at which the word starts.
        public init(textRange: Range<Int>, framePosition: AVAudioFramePosition) {
            self.textRange = textRange
            self.framePosition = framePosition
        }

        /// Returns the range of the word in a string with the same content as the text.
        ///
        /// - Parameter text: The text that was spoken.
        /// - Returns: The range, or `nil` when the string is too short for the marker,
        ///   the marker's range starts before the text,
        ///   or the range does not start and end between characters of the string.
        public func range(in text: String) -> Range<String.Index>? {
            let utf16 = text.utf16
            // A limit stops a step forward only, and the count of a range from a negative bound can overflow.
            guard textRange.lowerBound >= 0 else { return nil }
            guard
                let start = utf16.index(utf16.startIndex, offsetBy: textRange.lowerBound, limitedBy: utf16.endIndex),
                let end = utf16.index(start, offsetBy: textRange.count, limitedBy: utf16.endIndex),
                let lower = start.samePosition(in: text),
                let upper = end.samePosition(in: text)
            else { return nil }
            return lower ..< upper
        }
    }
}

/// The time at which an engine starts a word, which a ``SpeechSynthesisExecutor`` reports.
///
/// The synthesizer converts the time to a frame of its output,
/// so an engine does not need to know the output's sample rate.
public struct SpeechSynthesisWordMarker: Sendable, Hashable {
    /// The range of the word in the text of the request, in UTF-16 code units.
    public var textRange: Range<Int>

    /// The time at which the word starts, in seconds from the start of the executor's audio.
    public var time: TimeInterval

    /// Creates a marker.
    ///
    /// - Parameters:
    ///   - textRange: The range of the word in the text of the request, in UTF-16 code units.
    ///   - time: The time at which the word starts, in seconds from the start of the executor's audio.
    public init(textRange: Range<Int>, time: TimeInterval) {
        self.textRange = textRange
        self.time = time
    }
}
