import Foundation

/// Cuts text that arrives in pieces into segments that a model can speak one at a time.
///
/// A segment is a sentence, as Foundation finds sentences for the user's current locale.
/// The last sentence of the text so far can still grow: "It costs 3." can become "It costs 3.50."
/// So the splitter returns a sentence only when the start of the next sentence has arrived,
/// or when the text ends.
///
/// The end of a sentence is not certain while later text can remove it:
/// after "One. (", the text "two)." continues the sentence, and "Two)." starts a new one.
/// The splitter asks Foundation whether a small letter after the text so far would remove the end,
/// which is the one continuation that can, and it waits while the answer is yes.
/// So "One. " waits for a letter, and "One! " is certain when any character of the next sentence follows.
/// The end of a line is certain when a character follows the line.
///
/// Text that does not end a sentence, such as a long list without punctuation,
/// must not wait for its end, and the text that waits must not grow without a limit.
/// When ``maximumLength`` characters have no end of a sentence that is certain,
/// the splitter cuts them after the last whitespace in that length, or at that length when it has no whitespace.
/// The same limit is for a sentence that is complete.
/// Characters can have any number of code units, so the splitter also cuts at ``maximumUnitCount``
/// UTF-16 code units, between two characters. Every cut is between two characters of the text,
/// so a range of a segment is a range of characters in the text.
/// A character that alone is longer has no such cut: the splitter stops there, with ``failure``.
/// After each call, the splitter keeps no more than these limits, and the code units of one of its whole strings.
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

    /// The most UTF-16 code units of a segment that does not end a sentence.
    ///
    /// Ordinary text has one or two code units for each character, so this limit does not change its segments.
    /// It is for characters with many code units, such as a letter with combining marks without end.
    static let maximumUnitCount = 8 * maximumLength

    /// Strings that a cut at the limit does not divide, as UTF-16 code units.
    private let wholeStrings: [[UInt16]]
    /// Whether cuts must stay outside bracketed cues.
    private let keepsBracketedCues: Bool
    /// The text that is not in a returned segment yet.
    private var rest = ""
    /// The offset of `rest` in the whole text, in UTF-16 code units.
    private var offset = 0

    /// The error of a text that the splitter cannot cut. After it, the splitter returns no segment.
    private(set) var failure: SpeechSynthesisError?

    /// The UTF-16 code units of the text that is not in a returned segment yet.
    var waitingUnitCount: Int { rest.utf16.count }

    /// Creates a splitter.
    ///
    /// - Parameters:
    ///   - wholeStrings: Strings that a cut at the limit does not divide,
    ///     such as the control tokens of a model. A cut that would be inside one is after it,
    ///     so that segment is longer than the limit, or before it when a combining mark follows the string.
    ///     Such a cut waits for more text only while the text that has arrived ends with one of the strings
    ///     or with the start of one, from a place before the limit.
    ///     The strings have no whitespace,
    ///     and no two of them can overlap in a text.
    ///   - keepsBracketedCues: Whether to keep cues such as `[bursts out laughing]` whole.
    init(wholeStrings: [String] = [], keepsBracketedCues: Bool = false) {
        self.wholeStrings = wholeStrings.map { Array($0.utf16) }.filter { $0.count > 1 }
        self.keepsBracketedCues = keepsBracketedCues
    }

    /// Adds the next piece of the text, and returns the segments that are complete.
    ///
    /// The segments do not depend on where the pieces of the text end:
    /// a text gives the same segments in one piece and in many.
    mutating func add(_ text: String) -> [Segment] {
        guard failure == nil else { return [] }
        rest += text
        return takeSegments(isEnded: false)
    }

    /// Returns the text that remains when the text has ended, or no segment when no text remains.
    ///
    /// The ends of the sentences in the text that remains are certain now, so each sentence is a segment.
    mutating func finish() -> [Segment] {
        takeSegments(isEnded: true)
    }

    /// Takes the segments that are complete from the start of the text that waits.
    ///
    /// Each decision reads a limited part of the text, and only when all of that part has arrived,
    /// so the decision is the same wherever the pieces of the text end.
    private mutating func takeSegments(isEnded: Bool) -> [Segment] {
        var segments: [Segment] = []
        var start = rest.startIndex
        while start < rest.endIndex {
            let text = rest[start...]
            guard let limit = limit(of: text) else {
                failure = .invalidText(
                    "The text has a character of more than \(Self.maximumUnitCount) UTF-16 code units."
                )
                rest = ""
                return segments
            }
            let window = text[..<limit]
            let isFull = window.endIndex < text.endIndex
            let isFinal = isEnded && !isFull
            let probe = keepsBracketedCues ? maskingCues(in: window, isFinal: isFinal) : window
            func original(_ index: String.Index) -> String.Index {
                guard keepsBracketedCues else { return index }
                return window.utf16.index(start, offsetBy: probe.utf16.distance(from: probe.startIndex, to: index))
            }
            // Text after the limit does not make an end certain: it would not be there for every piece.
            if let boundary = sentenceEnd(in: probe, isFinal: isFinal) {
                let end = original(boundary)
                take(String(window[..<end]), into: &segments)
                start = end
                continue
            }
            // Text under the limit can still get the end of its sentence.
            guard isFull else { break }
            // A single unclosed cue can fill the UTF-16 limit with a few very long characters.
            // When there is nothing before it to take, the original limit still makes progress.
            var end = probe.isEmpty ? limit : original(probe.endIndex)
            if let space = probe.lastIndex(where: \.isWhitespace), space > probe.startIndex {
                end = original(probe.index(after: space))
            } else if !wholeStrings.isEmpty {
                // A string that starts before the cut can end after it.
                // Wait only while the text that has arrived can still become such a string.
                guard let place = cut(at: end, in: text, isEnded: isEnded) else { break }
                end = place
            }
            take(String(text[..<end]), into: &segments)
            start = end
        }
        rest = String(rest[start...])
        return segments
    }

    /// Hides the punctuation and spaces of cues only while choosing a cut.
    /// Each replacement has the original UTF-16 length so a cut has the same offset in both strings.
    /// A cue that might continue past the window shortens the probe to just before its opening bracket.
    /// A newline, a nested opening bracket, or more than 80 characters ends that wait.
    private func maskingCues(in text: Substring, isFinal: Bool) -> Substring {
        guard text.contains("[") else { return text }
        var probe = ""
        var start = text.startIndex
        for cue in text.matches(of: /\[[^\[\]\r\n]{0,80}(?:\]|\z)/) {
            probe += text[start ..< cue.range.lowerBound]
            guard cue.output.last == "]" else {
                if isFinal { probe += text[cue.range.lowerBound...] }
                return probe[...]
            }
            probe += String(repeating: "X", count: cue.output.utf16.count)
            start = cue.range.upperBound
        }
        probe += text[start...]
        return probe[...]
    }

    /// Returns the end of the part of a text that is within the limits of a segment.
    ///
    /// The end is after ``maximumLength`` characters, or before the character that passes
    /// ``maximumUnitCount`` UTF-16 code units.
    ///
    /// - Returns: `nil` when the first character alone passes that number.
    private func limit(of text: Substring) -> String.Index? {
        var end = text.startIndex
        var characterCount = 0
        var unitCount = 0
        while end < text.endIndex, characterCount < Self.maximumLength {
            let next = text.index(after: end)
            unitCount += text.utf16.distance(from: end, to: next)
            guard unitCount <= Self.maximumUnitCount else { break }
            end = next
            characterCount += 1
        }
        return end == text.startIndex && end < text.endIndex ? nil : end
    }

    /// Returns the end of the first sentence of a text, when later text cannot remove that end.
    ///
    /// The rules for sentences look past the characters that follow a full stop, to the next letter:
    /// "One. (two)." is one sentence, and "One. (Two)." is two.
    /// A small letter is the continuation that removes an end, so the function asks for the sentences
    /// of the text with a small letter after it. An end that is still there stays, whatever text follows.
    /// The end of the text itself is never such an end: the last sentence can still grow.
    ///
    /// - Parameters:
    ///   - text: The text, from the start of a sentence.
    ///   - isFinal: Whether the text has ended, and `text` is all that remains.
    ///     The ends of its sentences are then certain, and the end of the text is one.
    private func sentenceEnd(in text: Substring, isFinal: Bool) -> String.Index? {
        let probe = isFinal ? String(text) : text + "a" as String
        var end: String.Index?
        probe.enumerateSubstrings(in: probe.startIndex..., options: [.bySentences, .substringNotRequired]) {
            _,
            _,
            enclosingRange,
            stop in
            guard enclosingRange.lowerBound > probe.startIndex else { return }
            end = enclosingRange.lowerBound
            stop = true
        }
        guard let end else { return isFinal ? text.endIndex : nil }
        let place = text.utf16.index(text.startIndex, offsetBy: probe.utf16.distance(from: probe.startIndex, to: end))
        return place < text.endIndex || isFinal ? place : nil
    }

    /// Returns the place of a cut at the limit: the end of the whole string that the limit is inside, or the limit.
    /// When a combining mark follows the whole string, its end is inside a character, and the place is its start.
    ///
    /// - Returns: `nil` while the text has not ended and the text before its end, from a place before the limit,
    ///   is a whole string or the start of one. Text that cannot become a whole string across the limit
    ///   does not wait.
    private func cut(at limit: String.Index, in text: Substring, isEnded: Bool) -> String.Index? {
        let offset = text.utf16.distance(from: text.startIndex, to: limit)
        let longest = wholeStrings.map(\.count).max() ?? 0
        let units = Array(text.utf16.prefix(offset + longest))
        var canBecomeWhole = false
        for string in wholeStrings {
            for start in max(0, offset - string.count + 1) ..< offset {
                let arrived = units[start...].prefix(string.count)
                guard string.starts(with: arrived) else { continue }
                if arrived.count == string.count {
                    // Only the text after the string shows whether a character ends there.
                    guard units.count > start + string.count || isEnded else { return nil }
                    let end = text.utf16.index(text.startIndex, offsetBy: start + string.count)
                    if end.samePosition(in: text.base) != nil { return end }
                    return start > 0 ? text.utf16.index(text.startIndex, offsetBy: start) : limit
                }
                canBecomeWhole = true
            }
        }
        return canBecomeWhole && !isEnded ? nil : limit
    }

    /// Counts a segment's length, and keeps the segment when it has a letter or a digit to speak.
    private mutating func take(_ text: String, into segments: inout [Segment]) {
        if text.contains(where: { $0.isLetter || $0.isNumber }) {
            segments.append(Segment(text: text, offset: offset))
        }
        offset += text.utf16.count
    }
}
