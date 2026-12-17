import Foundation

/// Options that control how a model speaks one text.
///
/// The options are the same for every model, as `GenerationOptions` is in AnyLanguageModel.
/// Each has a default of `nil`, which leaves the choice to the model.
///
/// ```swift
/// let options = SynthesisOptions(rate: 1.25, volume: 0.8)
/// try await synthesizer.speak("The build finished.", options: options)
/// ```
///
/// A model states in ``SpeechSynthesisCapabilities`` whether it can change ``rate`` and ``pitch``.
/// A model ignores an option that it cannot apply, and synthesis does not fail:
/// a rate for a model that has one speed, or the custom options of another model.
/// Check the capabilities when the option matters to you.
/// A value that is out of range or not finite is an error of the kind
/// ``SpeechSynthesisError/Kind/unsupportedConfiguration`` for every model.
/// The package applies ``volume`` and ``sampleRate`` itself, so they work with every model.
///
/// A setting that only one model has goes in that model's custom options:
///
/// ```swift
/// var options = SynthesisOptions()
/// options[custom: SystemSpeechSynthesisModel.self] = .init(pitchMultiplier: 1.5)
/// ```
public struct SynthesisOptions: Sendable, Equatable {
    /// The speed of the speech, as a multiple of the voice's normal speed.
    ///
    /// A value of 1 is the normal speed, 2 is twice as fast, and 0.5 is half as fast.
    /// The value must be greater than 0. A model limits it to the range that the model supports.
    public var rate: Double?

    /// The pitch of the speech, as a multiple of the voice's normal pitch.
    ///
    /// A value of 1 is the normal pitch. The value must be greater than 0.
    /// A model limits it to the range that the model supports.
    public var pitch: Double?

    /// The gain of the speech, from 0, which is silence, through 1, which is the model's own level.
    ///
    /// The package multiplies each sample by this value,
    /// so the option has the same effect with every model.
    public var volume: Double?

    /// The language of the text.
    ///
    /// When a request has no voice, the model uses its default voice for this language,
    /// and a language for which the model has no voice is an error of the kind
    /// ``SpeechSynthesisError/Kind/unsupportedLanguage``.
    /// When a request has a voice, the voice decides, and the language causes no error.
    /// When this is also `nil`, the model uses its default voice,
    /// which for the system model follows the user's language.
    public var language: Locale.Language?

    /// The sample rate of the audio that the synthesizer returns, in hertz.
    ///
    /// The default of `nil` keeps the model's own rate, which differs between models and voices.
    /// With a value, the package resamples the model's audio to that rate.
    public var sampleRate: Double?

    private var customOptions = CustomOptionsStorage()

    /// Accesses the options that only one type of model has.
    ///
    /// ```swift
    /// var options = SynthesisOptions(rate: 1.25)
    /// options[custom: SystemSpeechSynthesisModel.self] = .init(pitchMultiplier: 1.5)
    /// ```
    ///
    /// A model reads the options for its own type and does not see those for another type,
    /// so one `SynthesisOptions` value can hold settings for several models.
    ///
    /// - Parameter modelType: The type of model that the options belong to.
    /// - Returns: The custom options for the type of model, or `nil` if none are set.
    public subscript<Model: SpeechSynthesisModel>(
        custom modelType: Model.Type
    ) -> Model.CustomSynthesisOptions? {
        get { customOptions[modelType] }
        set { customOptions[modelType] = newValue }
    }

    /// Creates options.
    ///
    /// - Parameters:
    ///   - rate: The speed of the speech, as a multiple of the voice's normal speed.
    ///   - pitch: The pitch of the speech, as a multiple of the voice's normal pitch.
    ///   - volume: The gain of the speech, from 0 through 1.
    ///   - language: The language of the text.
    ///   - sampleRate: The sample rate of the returned audio, in hertz.
    public init(
        rate: Double? = nil,
        pitch: Double? = nil,
        volume: Double? = nil,
        language: Locale.Language? = nil,
        sampleRate: Double? = nil
    ) {
        self.rate = rate
        self.pitch = pitch
        self.volume = volume
        self.language = language
        self.sampleRate = sampleRate
    }
}

/// A type that holds the options of one type of model.
///
/// Conform to this protocol to give your model settings that other models do not have.
/// A caller sets them through ``SynthesisOptions/subscript(custom:)``.
///
/// ```swift
/// extension MySpeechSynthesisModel {
///     public struct CustomSynthesisOptions: AnySpeechSynthesizer.CustomSynthesisOptions {
///         public var tone: String?
///     }
/// }
/// ```
///
/// The protocol has the role of `CustomGenerationOptions` in AnyLanguageModel.
public protocol CustomSynthesisOptions: Equatable, Sendable {}

extension Never: CustomSynthesisOptions {}

/// The custom options of each type of model, by the type's identity.
private struct CustomOptionsStorage: Sendable, Equatable {
    private struct Entry: Sendable {
        let value: any CustomSynthesisOptions
        let isEqual: @Sendable (any CustomSynthesisOptions) -> Bool

        init<Options: CustomSynthesisOptions>(_ value: Options) {
            self.value = value
            self.isEqual = { ($0 as? Options) == value }
        }
    }

    private var entries: [ObjectIdentifier: Entry] = [:]

    subscript<Model: SpeechSynthesisModel>(modelType: Model.Type) -> Model.CustomSynthesisOptions? {
        get { entries[ObjectIdentifier(modelType)]?.value as? Model.CustomSynthesisOptions }
        set { entries[ObjectIdentifier(modelType)] = newValue.map { Entry($0) } }
    }

    static func == (lhs: CustomOptionsStorage, rhs: CustomOptionsStorage) -> Bool {
        lhs.entries.count == rhs.entries.count
            && lhs.entries.allSatisfy { key, entry in
                rhs.entries[key].map { entry.isEqual($0.value) } ?? false
            }
    }
}

extension SynthesisOptions {
    /// Whether an option that a model cannot apply is an error.
    ///
    /// With `false`, a model ignores such an option, as the providers of AnyLanguageModel do.
    /// This is the one place that decides the rule: ``SpeechSynthesisRequest/validate(for:)``
    /// and ``SystemSpeechSynthesisModel`` read it.
    /// A value that is out of range or not finite is an error with either setting.
    static let unsupportedOptionsAreErrors = false
}
