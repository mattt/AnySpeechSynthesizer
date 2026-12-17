import Foundation

/// A text in Unicode Normalization Form C, with the places of its characters in the original text.
///
/// The system reports the range of a word in UTF-16 code units of a composed text:
/// for "Cafe" with a combining acute accent, which is five code units, it reported the word as `0 ..< 4`.
/// A caller highlights the text that it gave. So the system model speaks the composed text,
/// and it converts each range to the code units of the original.
struct NormalizedText {
    /// The text, with each character in Normalization Form C.
    let string: String

    /// The offsets of the boundaries between characters, in the composed text and in the original,
    /// or `nil` when the two texts have the same code units.
    private let boundaries: [(normalized: Int, original: Int)]?

    init(_ text: String) {
        var string = ""
        var boundaries = [(normalized: 0, original: 0)]
        var normalized = 0
        var original = 0
        var isChanged = false
        // A combining mark is in the character of its base, so no composition crosses a boundary.
        for character in text {
            let source = String(character)
            let composed = source.precomposedStringWithCanonicalMapping
            if !composed.utf16.elementsEqual(source.utf16) { isChanged = true }
            string += composed
            normalized += composed.utf16.count
            original += source.utf16.count
            boundaries.append((normalized, original))
        }
        self.string = isChanged ? string : text
        self.boundaries = isChanged ? boundaries : nil
    }

    /// Returns the range in the original text of a range in the composed text, in UTF-16 code units.
    ///
    /// A range that starts or ends inside a character grows to the whole character.
    func originalRange(of range: Range<Int>) -> Range<Int> {
        guard let boundaries else { return range }
        // The last boundary at or before the start of the range.
        var low = 0
        var high = boundaries.count - 1
        while low < high {
            let middle = (low + high + 1) / 2
            if boundaries[middle].normalized <= range.lowerBound { low = middle } else { high = middle - 1 }
        }
        let start = boundaries[low]
        // The first boundary at or after the end of the range.
        high = boundaries.count - 1
        while low < high {
            let middle = (low + high) / 2
            if boundaries[middle].normalized >= range.upperBound { high = middle } else { low = middle + 1 }
        }
        return start.original ..< max(boundaries[low].original, start.original)
    }
}
