import AVFoundation

/// A model that speaks with the system's speech synthesizer, `AVSpeechSynthesizer`.
///
/// The synthesizer and its basic voices are part of the operating system,
/// so this model needs no download and works offline.
/// It makes speech much faster than real time:
/// on an Apple M4 Max with macOS 27, a text of 19 minutes took 12 seconds.
///
/// ```swift
/// let synthesizer = SpeechSynthesizer(model: SystemSpeechSynthesisModel())
/// let audio = try await synthesizer.synthesize("Hello, world.")
/// ```
///
/// ## Voices
///
/// ``voices()`` returns the voices that are installed, which differ from one device to the next.
/// The user installs voices of a higher quality in the system's settings; an app cannot install them.
/// A voice's identifier is the identifier of its `AVSpeechSynthesisVoice`,
/// so you can go from one type to the other:
///
/// ```swift
/// let voice = SpeechSynthesizer.Voice(AVSpeechSynthesisVoice(language: "en-GB")!)
/// let systemVoice = AVSpeechSynthesisVoice(identifier: voice.id)
/// ```
///
/// A Personal Voice is in the list only after the user gives the app access.
/// Ask for it with `AVSpeechSynthesizer.requestPersonalVoiceAuthorization(completionHandler:)`.
/// Such a voice has the trait ``SpeechSynthesizer/Voice/Trait/personal``.
///
/// With no voice, the model uses the system's voice for ``SynthesisOptions/language``,
/// or for the user's language when that is `nil`.
///
/// ## Audio
///
/// The audio is mono, at the voice's own sample rate.
/// On macOS 27, most voices give 22.05 kHz, and the Eloquence voices, such as Eddy, give 16 kHz.
/// Set ``SynthesisOptions/sampleRate`` when you need one rate for every voice.
/// For an SSML text that names two voices with different rates,
/// the first voice sets the rate of the audio unless ``SynthesisOptions/sampleRate`` is set;
/// the synthesizer resamples the rest.
///
/// ## Options
///
/// - **Rate.** `AVSpeechUtterance` has a rate from 0 through 1 whose meaning depends on the voice.
///   The model converts ``SynthesisOptions/rate`` with a table that was measured on macOS 27
///   for voices such as Samantha, where the range is from 0.56 to 4 times the normal speed.
///   For other voices, the speed is approximate: with the same setting, Eddy is faster.
///   For an exact setting, use ``CustomSynthesisOptions/rate``.
/// - **Pitch.** ``SynthesisOptions/pitch`` is the utterance's pitch multiplier, limited to the range from 0.5 through 2.
/// - **Markup.** The model accepts plain text and SSML.
///   The system ignores an utterance's rate and pitch for SSML,
///   so with SSML the model ignores these two options, also as custom options; use the `<prosody>` element.
///   ``capabilities`` reports ``SpeechSynthesisCapabilities/adjustsRate`` and
///   ``SpeechSynthesisCapabilities/adjustsPitch`` as `true` all the same:
///   the two values are for the model and cannot differ by markup, and such a request gets no error.
///   A voice that an SSML text names in a `<voice>` element is the system's business.
///   On macOS 27, the system finds such a voice by its identifier, and not by a name such as Eddy.
///   For a value that it does not find, the system speaks with another voice and reports no error.
///   An unknown voice is an error only for the voice that you pass to the synthesizer.
///
/// ## The main thread
///
/// The system delivers audio on the main thread.
/// Synthesis does not complete while the main thread is blocked,
/// so do not wait for it with a semaphore or a run loop on the main thread.
///
/// The system does not wait for a consumer, and it has no way to slow down.
/// The model holds the audio that is not read yet,
/// which is 88 kB for each second of speech at 22.05 kHz.
///
/// ## macOS and iOS
///
/// The model uses the same code on both systems.
/// The statements about threads, rates, and sample rates above are measurements on macOS 27.
/// The package compiles for iOS, and nobody has run it there.
/// These parts depend on the system:
///
/// - The installed voices. A Mac has novelty voices and the Eloquence voices from the start.
/// - Where the user installs voices: the Accessibility settings, under the settings for spoken content.
/// - The audio session. iOS has one, and ``SpeechSynthesizer/speak(_:voice:options:)-(SpeechText,_,_)`` uses the app's.
public struct SystemSpeechSynthesisModel: SpeechSynthesisModel {
    /// A reason for which the system model is unavailable.
    public enum UnavailableReason: Sendable, Hashable {
        /// The system has no voice installed.
        case noVoicesInstalled
    }

    /// Settings of `AVSpeechUtterance` that other models do not have.
    ///
    /// ```swift
    /// var options = SynthesisOptions()
    /// options[custom: SystemSpeechSynthesisModel.self] = .init(rate: 0.55)
    /// ```
    public struct CustomSynthesisOptions: AnySpeechSynthesizer.CustomSynthesisOptions {
        /// The utterance's rate, from `AVSpeechUtteranceMinimumSpeechRate` through `AVSpeechUtteranceMaximumSpeechRate`.
        ///
        /// When this is set, the model uses it and ignores ``SynthesisOptions/rate``.
        /// A value outside the range, or one that is not finite, is an error of the kind
        /// ``SpeechSynthesisError/Kind/unsupportedConfiguration``.
        public var rate: Float?

        /// The utterance's pitch multiplier, from 0.5 through 2.
        ///
        /// When this is set, the model uses it and ignores ``SynthesisOptions/pitch``.
        /// A value outside the range, or one that is not finite, is an error of the kind
        /// ``SpeechSynthesisError/Kind/unsupportedConfiguration``.
        public var pitchMultiplier: Float?

        /// Creates custom options.
        ///
        /// - Parameters:
        ///   - rate: The utterance's rate.
        ///   - pitchMultiplier: The utterance's pitch multiplier.
        public init(rate: Float? = nil, pitchMultiplier: Float? = nil) {
            self.rate = rate
            self.pitchMultiplier = pitchMultiplier
        }
    }

    /// Creates a model.
    public init() {}

    /// Whether the system has a voice installed.
    public var availability: Availability<UnavailableReason> {
        AVSpeechSynthesisVoice.speechVoices().isEmpty ? .unavailable(.noVoicesInstalled) : .available
    }

    /// Plain text and SSML, with rate and pitch.
    ///
    /// The model applies the rate and the pitch to plain text only.
    /// For SSML text, the system ignores both, and the two values are still `true`.
    public var capabilities: SpeechSynthesisCapabilities {
        SpeechSynthesisCapabilities(markup: [.plain, .ssml], adjustsRate: true, adjustsPitch: true)
    }

    /// Returns the voices that are installed, in the system's order.
    public func voices() async throws -> [SpeechSynthesizer.Voice] {
        AVSpeechSynthesisVoice.speechVoices().map { SpeechSynthesizer.Voice($0) }
    }

    /// Makes an executor that speaks one text with a new `AVSpeechSynthesizer`.
    ///
    /// The method checks the request as the synthesizer does,
    /// so a direct call gets the same errors for an empty text, unsupported markup, and options out of range.
    ///
    /// - Throws: A ``SpeechSynthesisError`` of the kind
    ///   ``SpeechSynthesisError/Kind/unavailableModel`` when the system has no voice,
    ///   ``SpeechSynthesisError/Kind/voiceNotFound`` for a voice that is not installed,
    ///   ``SpeechSynthesisError/Kind/unsupportedLanguage`` for a request that has no voice
    ///   and a language for which no voice is installed,
    ///   ``SpeechSynthesisError/Kind/invalidText`` for SSML that the system cannot read,
    ///   or ``SpeechSynthesisError/Kind/unsupportedConfiguration`` for an option that is out of range.
    public func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
        try makeExecutor(for: request, systemVoiceCount: AVSpeechSynthesisVoice.speechVoices().count)
    }

    /// Makes an executor on a system with a number of installed voices.
    ///
    /// With no voice, the system gives no audio and no error, so the model refuses to speak.
    func makeExecutor(for request: SpeechSynthesisRequest, systemVoiceCount: Int) throws -> SystemSpeechExecutor {
        try request.validate(for: capabilities)
        guard systemVoiceCount > 0 else {
            throw SpeechSynthesisError.unavailableModel("The system has no voice installed.")
        }
        // The utterance has the composed text, and the executor converts the ranges of the markers.
        let text = NormalizedText(request.text.string)
        return SystemSpeechExecutor(utterance: try Self.utterance(for: request, string: text.string), text: text)
    }

    /// Checks the ranges of the model's own options, which do not depend on the text.
    static func checkCustomOptions(of request: SpeechSynthesisRequest) throws {
        let custom = request.options[custom: SystemSpeechSynthesisModel.self]
        if let rate = custom?.rate {
            guard (AVSpeechUtteranceMinimumSpeechRate ... AVSpeechUtteranceMaximumSpeechRate).contains(rate) else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The utterance's rate must be from \(AVSpeechUtteranceMinimumSpeechRate) "
                        + "through \(AVSpeechUtteranceMaximumSpeechRate); it is \(rate)."
                )
            }
        }
        if let pitch = custom?.pitchMultiplier {
            guard (0.5 ... 2).contains(pitch) else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The utterance's pitch multiplier must be from 0.5 through 2; it is \(pitch)."
                )
            }
        }
    }

    /// Makes the utterance for a request, with its voice and its settings.
    ///
    /// - Parameters:
    ///   - request: The request.
    ///   - string: The string for the utterance, or `nil` for the request's text in Normalization Form C.
    static func utterance(for request: SpeechSynthesisRequest, string: String? = nil) throws -> AVSpeechUtterance {
        let string = string ?? NormalizedText(request.text.string).string
        let options = request.options
        let custom = options[custom: SystemSpeechSynthesisModel.self]
        try checkCustomOptions(of: request)
        let rate = custom?.rate ?? options.rate.map { Self.utteranceRate(forSpeed: $0) }
        let pitch = custom?.pitchMultiplier ?? options.pitch.map { Float(min(max($0, 0.5), 2)) }

        let utterance: AVSpeechUtterance
        switch request.text.markup {
        case .ssml:
            // The system ignores an utterance's rate and pitch for SSML, so the model cannot apply them.
            guard (rate == nil && pitch == nil) || !SynthesisOptions.unsupportedOptionsAreErrors else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The system model ignores the rate and the pitch for SSML. Use the prosody element."
                )
            }
            guard let parsed = AVSpeechUtterance(ssmlRepresentation: string) else {
                throw SpeechSynthesisError.invalidText("The system cannot read the text as SSML.")
            }
            utterance = parsed
        case .plain:
            utterance = AVSpeechUtterance(string: string)
        default:
            throw SpeechSynthesisError.unsupportedMarkup(
                "The system model does not accept \(request.text.markup.rawValue) markup. It accepts: plain, ssml."
            )
        }

        if let voice = request.voice {
            guard let systemVoice = AVSpeechSynthesisVoice(identifier: voice.id) else {
                throw SpeechSynthesisError.voiceNotFound("The system has no voice with the identifier \(voice.id).")
            }
            utterance.voice = systemVoice
        } else if let language = options.language {
            guard let systemVoice = Self.systemVoice(for: language) else {
                throw SpeechSynthesisError.unsupportedLanguage(
                    "The system has no voice for the language \(language.minimalIdentifier)."
                )
            }
            utterance.voice = systemVoice
        }

        // An SSML utterance keeps its defaults: the system ignores its rate, and the model ignores the options.
        if request.text.markup == .plain {
            if let rate { utterance.rate = rate }
            if let pitch { utterance.pitchMultiplier = pitch }
        }
        // The package applies the volume, because the utterance's volume is not the same gain for every voice.
        utterance.volume = 1
        return utterance
    }

    /// Returns the system's voice for a language, or `nil` when it has none.
    ///
    /// The minimal identifier has no region when the region is the usual one for the language,
    /// so `fr-FR` becomes `fr`, for which the system can choose a voice for `fr-CA`.
    /// The method therefore asks with the region first when the language names one.
    private static func systemVoice(for language: Locale.Language) -> AVSpeechSynthesisVoice? {
        if let code = language.languageCode, let region = language.region,
            let voice = AVSpeechSynthesisVoice(language: "\(code.identifier)-\(region.identifier)")
        {
            return voice
        }
        return AVSpeechSynthesisVoice(language: language.minimalIdentifier)
    }

    /// The speed that each utterance rate gave, as a multiple of the speed at the default rate.
    ///
    /// Measured on macOS 27.0.1 with the voices Samantha (en-US) and Anna (de-DE), which agreed.
    private static let measuredSpeeds: [(rate: Float, speed: Double)] = [
        (0.0, 0.56), (0.1, 0.67), (0.2, 0.72), (0.3, 0.83), (0.4, 0.91), (0.5, 1.00),
        (0.6, 1.59), (0.7, 2.11), (0.8, 2.80), (0.9, 3.51), (1.0, 4.02),
    ]

    /// Returns the utterance rate for a multiple of the normal speed.
    ///
    /// The result is a linear interpolation in the measured table,
    /// and a speed outside the table gives the nearest end of the range.
    static func utteranceRate(forSpeed speed: Double) -> Float {
        let table = measuredSpeeds
        guard speed > table[0].speed else { return table[0].rate }
        for (lower, upper) in zip(table, table.dropFirst()) where speed <= upper.speed {
            let fraction = Float((speed - lower.speed) / (upper.speed - lower.speed))
            return lower.rate + fraction * (upper.rate - lower.rate)
        }
        return table[table.count - 1].rate
    }
}

extension SpeechSynthesizer.Voice {
    /// Creates a voice that describes a voice of the system.
    ///
    /// The identifier is the system voice's identifier,
    /// so `AVSpeechSynthesisVoice(identifier: voice.id)` returns the system voice again.
    ///
    /// - Parameter voice: A voice of `AVSpeechSynthesizer`.
    public init(_ voice: AVSpeechSynthesisVoice) {
        let gender: Gender? =
            switch voice.gender {
            case .female: .female
            case .male: .male
            default: nil
            }
        let quality: Quality =
            switch voice.quality {
            case .enhanced: .enhanced
            case .premium: .premium
            default: .default
            }
        var traits: Set<Trait> = []
        if voice.voiceTraits.contains(.isPersonalVoice) { traits.insert(.personal) }
        if voice.voiceTraits.contains(.isNoveltyVoice) { traits.insert(.novelty) }
        self.init(
            id: voice.identifier,
            name: voice.name,
            languages: [Locale.Language(identifier: voice.language)],
            gender: gender,
            quality: quality,
            traits: traits
        )
    }
}

extension SystemSpeechSynthesisModel: SettingsCheckingModel {
    /// The ranges of the model's own options. The voice and the language need the system, and they wait for the text.
    func checkSettings(of request: SpeechSynthesisRequest) throws {
        try Self.checkCustomOptions(of: request)
    }
}
