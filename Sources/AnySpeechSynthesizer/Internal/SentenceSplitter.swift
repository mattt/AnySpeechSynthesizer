import Foundation

/// Cuts text that arrives in pieces into segments that a model can speak one at a time.
///
/// A segment is a sentence, as Foundation finds sentences for the user's current locale.
/// The last sentence of the text so far can still grow: "It costs 3." can become "It costs 3.50."
/// So the splitter returns a sentence only when the start of the next sentence has arrived,
/// or when the text ends.
///
/// Text that does not end a sentence, such as a long list without punctuation,
/// must not wait for its end.
/// When the text after the last returned segment is longer than ``maximumLength``,
/// the splitter cuts it after the last whitespace in that length, or at that length when it has no whitespace.
///
/// The segments are the whole text in order. The splitter does not return a segment that is only whitespace.
struct SentenceSplitter {
    /// A part of the text for one run of a model.
    struct Segment: Equatable {
        /// The text of the segment, with the whitespace that follows its sentence.
        var text: String
        /// The offset of the segment in the whole text, in UTF-16 code units.
        var offset: Int
    }

    /// The most characters of a segment that does not end a sentence.
    static let maximumLength = 300

    /// The text that is not in a returned segment yet.
    private var rest = ""
    /// The offset of `rest` in the whole text, in UTF-16 code units.
    private var offset = 0

    /// Adds the next piece of the text, and returns the segments that are complete.
    mutating func add(_ text: String) -> [Segment] {
        rest += text
        var segments: [Segment] = []

        // Every sentence but the last is complete.
        var starts: [String.Index] = []
        rest.enumerateSubstrings(in: rest.startIndex..., options: [.bySentences, .substringNotRequired]) {
            _,
            _,
            enclosingRange,
            _ in
            starts.append(enclosingRange.lowerBound)
        }
        for (start, end) in zip(starts, starts.dropFirst()) {
            take(String(rest[start ..< end]), into: &segments)
        }
        if let last = starts.last, starts.count > 1 {
            rest = String(rest[last...])
        }

        // A sentence that does not end is cut at a space.
        while rest.count > Self.maximumLength {
            let limit = rest.index(rest.startIndex, offsetBy: Self.maximumLength)
            var cut = limit
            if let space = rest[..<limit].lastIndex(where: \.isWhitespace), space > rest.startIndex {
                cut = rest.index(after: space)
            }
            take(String(rest[..<cut]), into: &segments)
            rest = String(rest[cut...])
        }
        return segments
    }

    /// Returns the text that remains when the text has ended, or `nil` when no text remains.
    mutating func finish() -> Segment? {
        var segments: [Segment] = []
        take(rest, into: &segments)
        rest = ""
        return segments.first
    }

    /// Counts a segment's length, and keeps the segment when it has text to speak.
    private mutating func take(_ text: String, into segments: inout [Segment]) {
        if text.contains(where: { !$0.isWhitespace }) {
            segments.append(Segment(text: text, offset: offset))
        }
        offset += text.utf16.count
    }
}
