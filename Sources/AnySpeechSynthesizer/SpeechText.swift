/// Text to speak, with the markup that it is written in.
///
/// Plain text needs no wrapper: a string literal is a `SpeechText`,
/// and each method of ``SpeechSynthesizer`` also takes a `String`.
/// Use this type for text with markup:
///
/// ```swift
/// try await synthesizer.speak(.ssml("<speak>One <break time=\"500ms\"/> two.</speak>"))
/// ```
///
/// A model lists the markup that it accepts in ``SpeechSynthesisCapabilities/markup``.
/// For markup that the model does not accept,
/// the synthesizer throws an error of the kind ``SpeechSynthesisError/Kind/unsupportedMarkup``.
/// A model never speaks markup aloud, and it never removes markup without an error.
public struct SpeechText: Sendable, Hashable {
    /// The syntax of the characters in a text.
    ///
    /// The package defines ``plain`` and ``ssml``.
    /// A model that has its own syntax, such as tags for pauses,
    /// adds a value for it in an extension.
    public struct Markup: RawRepresentable, Hashable, Sendable {
        /// The name of the markup, such as `ssml`.
        public let rawValue: String

        /// Creates a markup from its name.
        ///
        /// - Parameter rawValue: The name of the markup.
        public init(rawValue: String) {
            self.rawValue = rawValue
        }

        /// No markup: every character is text to speak.
        ///
        /// A model whose own syntax could occur in plain text does not obey it there.
        public static let plain = Markup(rawValue: "plain")

        /// Speech Synthesis Markup Language, a W3C standard.
        ///
        /// The text is a whole document with a `<speak>` root element.
        public static let ssml = Markup(rawValue: "ssml")
    }

    /// The characters of the text, with their markup if any.
    public var string: String

    /// The syntax of ``string``.
    public var markup: Markup

    /// Creates a text.
    ///
    /// - Parameters:
    ///   - string: The characters of the text.
    ///   - markup: The syntax of the characters. The default is plain text.
    public init(_ string: String, markup: Markup = .plain) {
        self.string = string
        self.markup = markup
    }

    /// Creates a text from a document in Speech Synthesis Markup Language.
    ///
    /// - Parameter document: A document with a `<speak>` root element.
    public static func ssml(_ document: String) -> SpeechText {
        SpeechText(document, markup: .ssml)
    }
}

extension SpeechText: ExpressibleByStringLiteral, ExpressibleByStringInterpolation {
    /// Creates a plain text from a string literal.
    ///
    /// - Parameter value: The characters of the text.
    public init(stringLiteral value: String) {
        self.init(value)
    }
}

extension SpeechText: CustomStringConvertible {
    /// The characters of the text, with their markup if any.
    public var description: String { string }
}
