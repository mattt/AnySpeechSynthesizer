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
/// When a sentence is longer than ``maximumLength``, complete or not,
/// the splitter cuts it after the last whitespace in that length, or at that length when it has no whitespace.
///
/// The end of a sentence is not certain until a letter follows it:
/// after "One. (", the text "two)." continues the sentence, and "Two)." starts a new one.
/// The splitter waits for that letter, or for the end of the line or of the text.
///
/// The segments are in the order of the text.
/// The splitter does not return a segment with no letter and no digit,
/// such as a blank line, one emoji, or a punctuation mark alone:
/// a model has no word to speak for it, and can return no audio.
/// The offset of the segment that follows counts the text that is not returned.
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
    ///
    /// The segments do not depend on where the pieces of the text end:
    /// a text gives the same segments in one piece and in many.
    mutating func add(_ text: String) -> [Segment] {
        rest += text
        var segments: [Segment] = []
        var starts: [String.Index] = []
        rest.enumerateSubstrings(in: rest.startIndex..., options: [.bySentences, .substringNotRequired]) {
            _,
            _,
            enclosingRange,
            _ in
            starts.append(enclosingRange.lowerBound)
        }
        var consumed = rest.startIndex
        for (index, start) in starts.enumerated() {
            let isLast = index == starts.count - 1
            let end = isLast ? rest.endIndex : starts[index + 1]
            // The limit is for every sentence, so a long sentence has the same cuts when it arrives whole.
            consumed = cut(rest[start ..< end], into: &segments)
            // The last sentence can still grow.
            guard !isLast, isFirm(rest[consumed ..< end], before: rest[end...]) else { break }
            take(String(rest[consumed ..< end]), into: &segments)
            consumed = end
        }
        rest = String(rest[consumed...])
        return segments
    }

    /// Returns the text that remains when the text has ended, or `nil` when no text remains.
    ///
    /// The text that remains is one sentence, with the characters after it that did not start a new sentence.
    mutating func finish() -> [Segment] {
        var segments: [Segment] = []
        let start = cut(rest[...], into: &segments)
        take(String(rest[start...]), into: &segments)
        rest = ""
        return segments
    }

    /// Whether the end of a sentence stays the end when more text arrives.
    ///
    /// The rules for sentences look past the characters that follow a full stop, to the next letter:
    /// "One. (two)." is one sentence, and "One. (Two)." is two.
    /// So the end is firm when a letter follows, or when the sentence ends its line.
    private func isFirm(_ sentence: Substring, before following: Substring) -> Bool {
        sentence.last?.isNewline == true || following.contains(where: \.isLetter)
    }

    /// Takes segments from the start of a sentence while it is longer than the limit.
    ///
    /// A cut is after the last whitespace in the limit, or at the limit when that part has no whitespace.
    ///
    /// - Returns: The start of the part of the sentence that remains, which is not longer than the limit.
    private mutating func cut(_ sentence: Substring, into segments: inout [Segment]) -> String.Index {
        var sentence = sentence
        while let limit = sentence.index(
            sentence.startIndex,
            offsetBy: Self.maximumLength,
            limitedBy: sentence.endIndex
        ), limit < sentence.endIndex {
            var end = limit
            if let space = sentence[..<limit].lastIndex(where: \.isWhitespace), space > sentence.startIndex {
                end = sentence.index(after: space)
            }
            take(String(sentence[..<end]), into: &segments)
            sentence = sentence[end...]
        }
        return sentence.startIndex
    }

    /// Counts a segment's length, and keeps the segment when it has a letter or a digit to speak.
    private mutating func take(_ text: String, into segments: inout [Segment]) {
        if text.contains(where: { $0.isLetter || $0.isNumber }) {
            segments.append(Segment(text: text, offset: offset))
        }
        offset += text.utf16.count
    }
}
