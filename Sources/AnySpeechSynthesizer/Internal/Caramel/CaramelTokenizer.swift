// This file is adapted from Caramel-2 (https://huggingface.co/naklecha/caramel-2,
// revision c9d3330b16626cbbf49339387c67386326aed792),
// Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), licensed under the Apache License, Version 2.0.
// It ports `CaramelTokenizer` and its constants in `caramel.py`.
// This file was changed from the original:
// the code is rewritten in Swift; the byte-pair encoder is new code that replaces the `tokenizers` package,
// for a `tokenizer.json` file with the settings of Caramel-2's file;
// the encoder does not look for the file's special tokens in the text;
// and the pause tags are read only when the caller asks for them.
// See the NOTICE file.

#if MLX
    import Foundation

    /// Turns text into the token identifiers that Caramel-2 reads.
    ///
    /// The tokenizer reads a `tokenizer.json` file of Hugging Face's `tokenizers` package
    /// with the settings of Caramel-2's file: a byte-pair model with byte fallback,
    /// a normalizer that puts "▁" before the text and in place of each space, and no pre-tokenizer.
    /// The encoder gives the identifiers that `tokenizers` gives for text without the file's special tokens.
    /// It does not look for special tokens, such as `<s>`, in the text: it encodes their characters as text,
    /// so that a text cannot give the model a control token.
    struct CaramelTokenizer: Sendable {
        /// The token that starts every text.
        static let beginningOfText: Int32 = 1
        /// The token that ends the text and starts the audio.
        static let audioStart: Int32 = 101
        /// The pause tags and their tokens.
        static let pauseTokens: [(tag: String, token: Int32)] = [
            ("<p:200>", 73442), ("<p:500>", 73443), ("<p:900>", 73444),
        ]

        private struct Pair: Hashable {
            var left: Int32
            var right: Int32
        }

        /// The token of each character that the vocabulary has as a token of its own, by its Unicode scalar value.
        ///
        /// The keys are scalar values and not strings, because Swift strings are equal when they are
        /// canonically equivalent: the ohm sign (U+2126) and the Greek capital omega (U+03A9) are one key
        /// of a dictionary of strings, and they are two tokens of the file.
        private let scalarTokens: [UInt32: Int32]
        /// For a pair of tokens, the order of its merge and the token that the merge gives.
        private let merges: [Pair: (rank: Int32, token: Int32)]
        /// The token of each byte, for a character that is not in the vocabulary.
        private let byteTokens: [Int32]

        /// The parts of `tokenizer.json` that the encoder reads.
        private struct File: Decodable {
            struct Model: Decodable {
                var type: String
                var byte_fallback: Bool?
                var fuse_unk: Bool?
                var continuing_subword_prefix: String?
                var end_of_word_suffix: String?
                var ignore_merges: Bool?
                var dropout: Double?
            }

            struct Normalizer: Decodable, Equatable {
                struct Pattern: Decodable, Equatable {
                    var String: String?
                }
                var type: String
                var normalizers: [Normalizer]?
                var prepend: String?
                var pattern: Pattern?
                var content: String?
            }

            struct PreTokenizer: Decodable {}

            var model: Model
            var normalizer: Normalizer?
            var pre_tokenizer: PreTokenizer?
        }

        /// Reads a `tokenizer.json` file.
        ///
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/unsupportedConfiguration``
        ///   when the file has settings that the encoder does not have, or an error of the decoder.
        init(contentsOf url: URL) throws {
            try self.init(data: Data(contentsOf: url))
        }

        /// Reads the contents of a `tokenizer.json` file.
        init(data: Data) throws {
            let file = try JSONDecoder().decode(File.self, from: data)
            let model = file.model
            let expected = File.Normalizer(
                type: "Sequence",
                normalizers: [
                    File.Normalizer(type: "Prepend", prepend: "▁"),
                    File.Normalizer(type: "Replace", pattern: .init(String: " "), content: "▁"),
                ]
            )
            guard model.type == "BPE", model.byte_fallback == true, model.fuse_unk == true,
                model.continuing_subword_prefix == nil, model.end_of_word_suffix == nil,
                model.ignore_merges != true, model.dropout == nil,
                file.normalizer == expected, file.pre_tokenizer == nil
            else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The tokenizer file does not have the settings of Caramel-2's tokenizer."
                )
            }
            // The vocabulary and the merges are read with their keys as UTF-8 bytes.
            // `JSONDecoder` gives a dictionary of Swift strings, which joins canonically equivalent keys.
            // Foundation's own dictionary compares its string keys by their code units.
            guard let root = try JSONSerialization.jsonObject(with: data) as? NSDictionary,
                let fields = root["model"] as? NSDictionary,
                let entries = fields["vocab"] as? NSDictionary,
                let mergeList = fields["merges"] as? NSArray
            else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The tokenizer file has no vocabulary or no merges."
                )
            }
            var vocabulary: [[UInt8]: Int32] = [:]
            vocabulary.reserveCapacity(entries.count)
            var scalarTokens: [UInt32: Int32] = [:]
            for (key, value) in entries {
                guard let key = key as? NSString, let token = (value as? NSNumber)?.int32Value else {
                    throw SpeechSynthesisError.unsupportedConfiguration(
                        "The tokenizer file has a vocabulary entry that is not a string and a number."
                    )
                }
                let text = key as String
                vocabulary[Array(text.utf8)] = token
                if let scalar = text.unicodeScalars.first, text.unicodeScalars.count == 1 {
                    scalarTokens[scalar.value] = token
                }
            }
            guard vocabulary.count == entries.count else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The tokenizer file has vocabulary entries that the package cannot tell apart."
                )
            }
            self.scalarTokens = scalarTokens

            var merges: [Pair: (rank: Int32, token: Int32)] = [:]
            merges.reserveCapacity(mergeList.count)
            for (rank, merge) in mergeList.enumerated() {
                // The file writes a merge as "left right" or as an array of two strings.
                let parts: [String]
                if let pair = merge as? [NSString], pair.count == 2 {
                    parts = pair.map { $0 as String }
                } else if let line = merge as? NSString {
                    parts = (line as String).unicodeScalars.split(separator: " ", omittingEmptySubsequences: false)
                        .map { String(String.UnicodeScalarView($0)) }
                } else {
                    parts = []
                }
                guard parts.count == 2 else {
                    throw SpeechSynthesisError.unsupportedConfiguration(
                        "The tokenizer file has a merge that does not have two parts."
                    )
                }
                let (leftKey, rightKey) = (Array(parts[0].utf8), Array(parts[1].utf8))
                guard let left = vocabulary[leftKey], let right = vocabulary[rightKey],
                    let token = vocabulary[leftKey + rightKey]
                else {
                    throw SpeechSynthesisError.unsupportedConfiguration(
                        "The tokenizer file has a merge whose tokens are not in its vocabulary."
                    )
                }
                merges[Pair(left: left, right: right)] = (Int32(rank), token)
            }
            self.merges = merges
            byteTokens = try (0 ..< 256).map { byte in
                guard let token = vocabulary[Array(String(format: "<0x%02X>", byte).utf8)] else {
                    throw SpeechSynthesisError.unsupportedConfiguration(
                        "The tokenizer file has no token for the byte \(byte)."
                    )
                }
                return token
            }
        }

        /// Returns the tokens of a text: the token that starts a text, and then the text's own.
        ///
        /// The text is trimmed, and each run of whitespace becomes one space, as in `caramel.py`.
        ///
        /// - Parameters:
        ///   - text: The text to speak.
        ///   - readsPauseTags: Whether `<p:200>`, `<p:500>`, and `<p:900>` are pauses.
        ///     With `false`, the encoder reads their characters as text.
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/invalidText``
        ///   for a text with nothing but whitespace.
        func encode(_ text: String, readsPauseTags: Bool) throws -> [Int32] {
            let text = Self.collapsingWhitespace(text)
            guard !text.isEmpty else {
                throw SpeechSynthesisError.invalidText("The text is empty.")
            }
            var tokens = [Self.beginningOfText]
            guard readsPauseTags else {
                tokens += encodeWord(text)
                return tokens
            }
            let units = Array(text.utf16)
            var start = 0
            func addText(to end: Int) {
                let chunk = Self.collapsingWhitespace(String(decoding: units[start ..< end], as: UTF16.self))
                if !chunk.isEmpty { tokens += encodeWord(chunk) }
            }
            for range in Self.pauseTagRanges(in: units) {
                addText(to: range.lowerBound)
                let tag = String(decoding: units[range], as: UTF16.self)
                if let pause = Self.pauseTokens.first(where: { $0.tag == tag }) { tokens.append(pause.token) }
                start = range.upperBound
            }
            addText(to: units.count)
            return tokens
        }

        /// The ranges of the pause tags in a text, in UTF-16 code units, in order.
        static func pauseTagRanges(in units: [UInt16]) -> [Range<Int>] {
            // Every tag is "<p:", three digits, and ">", so no tag overlaps another.
            let tags = pauseTokens.map { Array($0.tag.utf16) }
            var ranges: [Range<Int>] = []
            var index = 0
            while index < units.count {
                if units[index] == 0x3C, let tag = tags.first(where: { units[index...].starts(with: $0) }) {
                    ranges.append(index ..< index + tag.count)
                    index += tag.count
                } else {
                    index += 1
                }
            }
            return ranges
        }

        /// Trims a text, and replaces each run of whitespace with one space.
        ///
        /// The whitespace is that of `\s` in Python's `re` module for a string,
        /// which `caramel.py` uses: the characters for which `str.isspace()` is true.
        static func collapsingWhitespace(_ text: String) -> String {
            var result = String.UnicodeScalarView()
            var pendingSpace = false
            for scalar in text.unicodeScalars {
                if isPythonWhitespace(scalar) {
                    pendingSpace = !result.isEmpty
                } else {
                    if pendingSpace { result.append(" ") }
                    pendingSpace = false
                    result.append(scalar)
                }
            }
            return String(result)
        }

        private static func isPythonWhitespace(_ scalar: Unicode.Scalar) -> Bool {
            switch scalar.value {
            case 0x09 ... 0x0D, 0x1C ... 0x20, 0x85, 0xA0, 0x1680, 0x2000 ... 0x200A, 0x2028, 0x2029, 0x202F, 0x205F,
                0x3000:
                true
            default:
                false
            }
        }

        // MARK: - Byte-pair encoding

        /// A symbol of the word in the merge loop, linked to its neighbors.
        private struct Symbol {
            var token: Int32
            var previous: Int
            var next: Int
            var isRemoved = false
        }

        /// A merge that waits in the queue. The lowest rank is first, and then the lowest position.
        private struct Candidate: Comparable {
            var rank: Int32
            var position: Int
            var token: Int32

            static func < (lhs: Candidate, rhs: Candidate) -> Bool {
                (lhs.rank, lhs.position) < (rhs.rank, rhs.position)
            }
        }

        /// Encodes one text with no special tokens, as the `tokenizers` package does for a file with no pre-tokenizer:
        /// the whole normalized text is one word.
        private func encodeWord(_ text: String) -> [Int32] {
            // The normalizer: "▁" before the text, and "▁" in place of each space.
            var scalars: [Unicode.Scalar] = ["\u{2581}"]
            for scalar in text.unicodeScalars { scalars.append(scalar == " " ? "\u{2581}" : scalar) }

            // One symbol for each character, or one for each of its bytes when the vocabulary does not have it.
            // The file has a token for every byte, so no character is unknown.
            var symbols: [Symbol] = []
            func add(_ token: Int32) {
                symbols.append(Symbol(token: token, previous: symbols.count - 1, next: symbols.count + 1))
            }
            for scalar in scalars {
                if let token = scalarTokens[scalar.value] {
                    add(token)
                } else {
                    for byte in String(scalar).utf8 { add(byteTokens[Int(byte)]) }
                }
            }
            symbols[symbols.count - 1].next = -1

            // The merges, in the order of `Word::merge_all` in `tokenizers`.
            var queue = Heap()
            for index in 0 ..< symbols.count - 1 {
                if let merge = merges[Pair(left: symbols[index].token, right: symbols[index + 1].token)] {
                    queue.insert(Candidate(rank: merge.rank, position: index, token: merge.token))
                }
            }
            while let top = queue.popMin() {
                let position = top.position
                guard !symbols[position].isRemoved, symbols[position].next != -1 else { continue }
                let next = symbols[position].next
                // An entry is out of date when the pair at its position no longer gives its token.
                guard
                    let current = merges[Pair(left: symbols[position].token, right: symbols[next].token)],
                    current.token == top.token
                else { continue }
                symbols[position].token = top.token
                symbols[position].next = symbols[next].next
                symbols[next].isRemoved = true
                if symbols[position].next != -1 { symbols[symbols[position].next].previous = position }

                let previous = symbols[position].previous
                if previous >= 0,
                    let merge = merges[Pair(left: symbols[previous].token, right: symbols[position].token)]
                {
                    queue.insert(Candidate(rank: merge.rank, position: previous, token: merge.token))
                }
                let following = symbols[position].next
                if following != -1,
                    let merge = merges[Pair(left: symbols[position].token, right: symbols[following].token)]
                {
                    queue.insert(Candidate(rank: merge.rank, position: position, token: merge.token))
                }
            }
            return symbols.filter { !$0.isRemoved }.map(\.token)
        }

        /// A binary heap of merge candidates, with the least first.
        private struct Heap {
            private var items: [Candidate] = []

            mutating func insert(_ item: Candidate) {
                items.append(item)
                var child = items.count - 1
                while child > 0 {
                    let parent = (child - 1) / 2
                    guard items[child] < items[parent] else { break }
                    items.swapAt(child, parent)
                    child = parent
                }
            }

            mutating func popMin() -> Candidate? {
                guard let first = items.first else { return nil }
                let last = items.removeLast()
                if !items.isEmpty {
                    items[0] = last
                    var parent = 0
                    while true {
                        var least = parent
                        for child in [2 * parent + 1, 2 * parent + 2]
                        where child < items.count && items[child] < items[least] {
                            least = child
                        }
                        guard least != parent else { break }
                        items.swapAt(parent, least)
                        parent = least
                    }
                }
                return first
            }
        }
    }
#endif
