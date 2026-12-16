import Foundation

extension SpeechSynthesizer {
    /// A voice of a speech synthesis model.
    ///
    /// Each model names its voices in its own way.
    /// The ``id`` is the model's name for the voice, and a model selects a voice by its `id` only.
    /// The other properties describe the voice for a person who chooses one.
    ///
    /// List a model's voices with ``SpeechSynthesizer/voices()``:
    ///
    /// ```swift
    /// let british = try await synthesizer.voices().first { voice in
    ///     voice.supports(Locale.Language(identifier: "en-GB"))
    /// }
    /// try await synthesizer.speak("Mind the gap.", voice: british)
    /// ```
    ///
    /// When you know the identifier, create the voice directly.
    /// A hosted service that has no list of voices needs this:
    ///
    /// ```swift
    /// let voice = SpeechSynthesizer.Voice(id: "com.apple.voice.compact.en-US.Samantha")
    /// ```
    ///
    /// A voice belongs to the model that listed it.
    /// The identifier of one model's voice means nothing to another model.
    ///
    /// Two voices are equal when all of their properties are equal.
    /// A voice that you create from an identifier alone is not equal to the voice that a model lists,
    /// so compare the ``id`` to find a voice in a list.
    public struct Voice: Sendable, Hashable, Identifiable {
        /// The gender that a model states for a voice.
        public enum Gender: String, Sendable, Hashable, CaseIterable {
            /// A female voice.
            case female
            /// A male voice.
            case male
        }

        /// A level of quality among the voices of one model.
        ///
        /// The package defines the three levels of the system's voices.
        /// A model with other levels adds values in an extension.
        public struct Quality: RawRepresentable, Hashable, Sendable {
            /// The name of the level, such as `enhanced`.
            public let rawValue: String

            /// Creates a level from its name.
            ///
            /// - Parameter rawValue: The name of the level.
            public init(rawValue: String) {
                self.rawValue = rawValue
            }

            /// The basic level, which needs the least storage.
            public static let `default` = Quality(rawValue: "default")
            /// A better level, which the user downloads.
            public static let enhanced = Quality(rawValue: "enhanced")
            /// The best level, which the user downloads.
            public static let premium = Quality(rawValue: "premium")
        }

        /// A property that a voice has or does not have.
        ///
        /// The package defines the traits of the system's voices.
        /// A model with other traits adds values in an extension.
        public struct Trait: RawRepresentable, Hashable, Sendable {
            /// The name of the trait, such as `personal`.
            public let rawValue: String

            /// Creates a trait from its name.
            ///
            /// - Parameter rawValue: The name of the trait.
            public init(rawValue: String) {
                self.rawValue = rawValue
            }

            /// The voice is a copy of the user's own voice, such as Personal Voice.
            public static let personal = Trait(rawValue: "personal")
            /// The voice is for amusement and does not sound like a person.
            public static let novelty = Trait(rawValue: "novelty")
        }

        /// The model's identifier for the voice.
        public var id: String

        /// The name of the voice, for a person to read.
        public var name: String

        /// The languages that the voice speaks.
        ///
        /// The array is empty when the model does not state them,
        /// such as for a voice that speaks the language of any text.
        public var languages: [Locale.Language]

        /// The gender that the model states for the voice, or `nil` when it states none.
        public var gender: Gender?

        /// The level of quality of the voice, or `nil` when the model has no levels.
        public var quality: Quality?

        /// The traits of the voice.
        public var traits: Set<Trait>

        /// Creates a voice.
        ///
        /// - Parameters:
        ///   - id: The model's identifier for the voice.
        ///   - name: The name of the voice. The default is the identifier.
        ///   - languages: The languages that the voice speaks.
        ///   - gender: The gender that the model states for the voice.
        ///   - quality: The level of quality of the voice.
        ///   - traits: The traits of the voice.
        public init(
            id: String,
            name: String? = nil,
            languages: [Locale.Language] = [],
            gender: Gender? = nil,
            quality: Quality? = nil,
            traits: Set<Trait> = []
        ) {
            self.id = id
            self.name = name ?? id
            self.languages = languages
            self.gender = gender
            self.quality = quality
            self.traits = traits
        }

        /// Whether the voice speaks a language.
        ///
        /// A voice supports a language when the language codes are the same
        /// and the voice has the region and the script that the language names.
        /// A language with no region, such as `en`, matches a voice for any region, such as `en-GB`.
        /// A script that an identifier does not state is the usual script of the language and region,
        /// so `zh-Hans` matches a voice for `zh-CN`.
        ///
        /// `Locale.Language` values are equal only when every component is the same:
        /// `en-GB` is equal to `en_GB`, and `en` is not equal to `en-GB`.
        /// So use this method, and not `languages.contains(_:)`, to choose voices for a user's language.
        ///
        /// - Parameter language: The language to look for.
        /// - Returns: `true` when one of ``languages`` matches the language.
        public func supports(_ language: Locale.Language) -> Bool {
            languages.contains { candidate in
                guard let code = language.languageCode, candidate.languageCode == code else { return false }
                if let region = language.region, candidate.region != region { return false }
                if let script = language.script {
                    // The maximal identifier states the usual script of the voice's language and region.
                    let usual = Locale.Language(identifier: candidate.maximalIdentifier).script
                    if (candidate.script ?? usual) != script { return false }
                }
                return true
            }
        }
    }
}
