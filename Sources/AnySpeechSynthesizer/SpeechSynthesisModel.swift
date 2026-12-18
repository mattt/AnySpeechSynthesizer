/// A type that describes a speech synthesis engine and makes an executor for each text.
///
/// A ``SpeechSynthesizer`` works with any conforming type.
/// The package has ``SystemSpeechSynthesisModel``.
/// Your own model conforms in the same way,
/// whether it is part of the system, runs downloaded weights on the device, or calls a hosted service:
///
/// - A model that needs files reports them in ``availability``
///   and returns a request from ``assetInstallationRequest()``.
///   It never downloads in ``makeExecutor(for:)``.
/// - A model for a hosted service keeps its credentials and its `URLSession`,
///   and its executor returns the audio of the response as it arrives.
///
/// A model is a value that is cheap to create.
/// Creating a model does not load weights or use the network.
public protocol SpeechSynthesisModel: Sendable {
    /// The reasons for which this model can be unavailable.
    associatedtype UnavailableReason

    /// The options that only this type of model has.
    ///
    /// The default is `Never`, for a model with no options of its own.
    associatedtype CustomSynthesisOptions: AnySpeechSynthesizer.CustomSynthesisOptions = Never

    /// Whether the model is ready to synthesize speech.
    var availability: Availability<UnavailableReason> { get }

    /// The markup and the options that the model supports.
    ///
    /// The default is plain text only, with no change of rate or pitch.
    var capabilities: SpeechSynthesisCapabilities { get }

    /// The attribution and license of the model, for an app to show, or `nil` when the model needs none.
    ///
    /// The default is `nil`.
    var attribution: String? { get }

    /// Returns a request that installs the model's assets,
    /// or `nil` when the model needs none or they are installed.
    ///
    /// The default implementation returns `nil`.
    ///
    /// - Throws: An error when the model cannot run on this device.
    func assetInstallationRequest() async throws -> AssetInstallationRequest?

    /// Returns the voices that the model can speak with.
    ///
    /// A model returns its voices whether or not its assets are installed, if it can.
    /// The default implementation returns an empty array,
    /// for a model that cannot list its voices, such as a hosted service with no list.
    /// A caller of such a model creates a voice from its identifier.
    ///
    /// - Throws: An error when the model cannot list its voices, such as a service that is not reachable.
    func voices() async throws -> [SpeechSynthesizer.Voice]

    /// Makes an executor that speaks one text.
    ///
    /// The synthesizer checks the request with ``SpeechSynthesisRequest/validate(for:)``
    /// before it calls this method:
    /// the text is not empty, the model accepts its markup,
    /// and each common option that is set has a value in its range.
    /// The request then arrives unchanged, also with options that the model cannot apply.
    ///
    /// Ignore an option that the model cannot apply:
    /// a ``SynthesisOptions/rate`` for a model with one speed,
    /// or an option that works only for one markup or one delivery.
    /// Throw an error for what is wrong and not only unsupported:
    /// a voice that the model does not have,
    /// a language for which the model has no voice when the request has no voice,
    /// and a custom option with a value out of its range.
    ///
    /// When a request has no voice, the model uses its default voice for ``SynthesisOptions/language``.
    /// When the request has no language either, the model uses its own default voice.
    /// When a request has a voice, the voice decides, and the language is information about the text.
    ///
    /// The executor does not apply ``SynthesisOptions/volume`` or ``SynthesisOptions/sampleRate``;
    /// the synthesizer applies them to the audio that the executor returns.
    ///
    /// - Parameter request: The text, the voice, the options, and how the caller takes the audio.
    /// - Returns: An executor that has returned no audio yet.
    /// - Throws: An error when the model cannot serve the request.
    func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor
}

extension SpeechSynthesisModel {
    /// Plain text only, with no change of rate or pitch.
    public var capabilities: SpeechSynthesisCapabilities { SpeechSynthesisCapabilities() }

    /// No attribution.
    public var attribution: String? { nil }

    /// Returns `nil`, for a model that needs no assets.
    public func assetInstallationRequest() async throws -> AssetInstallationRequest? { nil }

    /// Returns an empty array, for a model that cannot list its voices.
    public func voices() async throws -> [SpeechSynthesizer.Voice] { [] }

    /// Whether the model is ready to synthesize speech.
    public var isAvailable: Bool {
        if case .available = availability {
            return true
        } else {
            return false
        }
    }
}

extension SpeechSynthesisModel where UnavailableReason == Never {
    /// Always available, for a model that has no reason to be unavailable.
    public var availability: Availability<UnavailableReason> { .available }
}

/// The markup and the options that a speech synthesis model supports.
///
/// The synthesizer reads ``markup`` before it asks a model for an executor,
/// and it refuses a text with markup that the model does not accept.
/// ``adjustsRate`` and ``adjustsPitch`` are information for a caller:
/// a model ignores a rate or a pitch that it cannot apply, and the synthesizer does not refuse the request.
/// The two values are for the model, and not for each markup in ``markup``,
/// so a model that reports `true` can still ignore the option for some text.
public struct SpeechSynthesisCapabilities: Sendable, Hashable {
    /// The markup that the model accepts.
    public var markup: Set<SpeechText.Markup>

    /// Whether the model applies ``SynthesisOptions/rate``.
    ///
    /// `true` does not mean that the model applies the rate to every text.
    /// ``SystemSpeechSynthesisModel`` reports `true` and applies the rate to plain text only:
    /// for SSML text, the system ignores the rate, and the request gets no error.
    /// To change the speed of SSML text, use the `<prosody>` element.
    public var adjustsRate: Bool

    /// Whether the model applies ``SynthesisOptions/pitch``.
    ///
    /// As for ``adjustsRate``, `true` does not mean every text:
    /// ``SystemSpeechSynthesisModel`` reports `true` and ignores the pitch for SSML text.
    public var adjustsPitch: Bool

    /// Creates capabilities.
    ///
    /// - Parameters:
    ///   - markup: The markup that the model accepts.
    ///   - adjustsRate: Whether the model applies ``SynthesisOptions/rate``, to some text or to all.
    ///   - adjustsPitch: Whether the model applies ``SynthesisOptions/pitch``, to some text or to all.
    public init(
        markup: Set<SpeechText.Markup> = [.plain],
        adjustsRate: Bool = false,
        adjustsPitch: Bool = false
    ) {
        self.markup = markup
        self.adjustsRate = adjustsRate
        self.adjustsPitch = adjustsPitch
    }
}

/// The text, the voice, and the options of one run of a model.
public struct SpeechSynthesisRequest: Sendable, Equatable {
    /// How the caller takes the audio of a run.
    ///
    /// Some models have modes that need the whole utterance before they return any of it,
    /// such as a choice among several takes.
    /// A model uses such a mode only when the delivery is ``whole``.
    public enum Delivery: Sendable, Hashable {
        /// The caller plays or forwards the audio while the model makes it.
        /// Return each piece as soon as it exists.
        ///
        /// ``SpeechSynthesizer/streamSynthesis(of:voice:options:)-(SpeechText,_,_)`` and
        /// ``SpeechSynthesizer/speak(_:voice:options:)-(SpeechText,_,_)`` use this delivery.
        case incremental

        /// The caller waits for all of the audio, for a file or one buffer.
        /// The time to the first piece does not matter.
        case whole
    }

    /// The text to speak.
    public var text: SpeechText

    /// The voice to speak with, or `nil` for the model's default voice.
    public var voice: SpeechSynthesizer.Voice?

    /// The options for the run.
    public var options: SynthesisOptions

    /// How the caller takes the audio.
    public var delivery: Delivery

    /// Creates a request.
    ///
    /// - Parameters:
    ///   - text: The text to speak.
    ///   - voice: The voice to speak with, or `nil` for the model's default voice.
    ///   - options: The options for the run.
    ///   - delivery: How the caller takes the audio.
    public init(
        text: SpeechText,
        voice: SpeechSynthesizer.Voice? = nil,
        options: SynthesisOptions = SynthesisOptions(),
        delivery: Delivery = .incremental
    ) {
        self.text = text
        self.voice = voice
        self.options = options
        self.delivery = delivery
    }
}

/// A type that speaks one text and returns the audio in pieces.
///
/// The synthesizer calls ``next()`` until it returns `nil` or throws.
/// The synthesizer's calls never overlap: it waits for one call to return before it makes the next.
/// An executor that you write does not need to support overlapping calls.
/// If you call an executor yourself, follow the same rule.
/// The executor of this package's system model is safe to call from more than one task:
/// every call returns, and the calls share the audio in an order that is not defined.
///
/// The synthesizer pulls the audio, so an executor that makes audio on demand
/// does no work that nobody waits for, and holds no audio that nobody has read.
/// An executor for an engine that cannot wait, such as the system's, holds the audio that is not read yet.
///
/// An executor has no method to cancel it.
/// To stop early, the synthesizer makes no more calls and releases the executor,
/// and a cancelled task cancels the call that is running.
/// Free the engine's resources in the executor's deinitializer,
/// and check `Task.isCancelled` between the steps of a long call.
///
/// Every piece of one run has the same channel count.
/// A piece can have any number of frames.
/// An engine normally keeps one sample rate.
/// When an engine changes its rate during a run, as the system does for SSML with two voices,
/// the synthesizer resamples the pieces to one rate:
/// the rate of ``SynthesisOptions/sampleRate``, or the rate of the first piece.
public protocol SpeechSynthesisExecutor: Sendable {
    /// Returns the next piece of speech, or `nil` after the last piece.
    ///
    /// - Returns: Audio with any number of frames, or `nil` when the text is spoken.
    /// - Throws: An error when the engine fails, or `CancellationError` when the task is cancelled.
    ///   After an error or `nil`, the synthesizer makes no more calls to the executor.
    func next() async throws -> AudioSamples?

    /// Returns the word markers that the engine has reported since the last call, and removes them.
    ///
    /// The synthesizer calls this method after each call to ``next()`` returns, also after the last.
    /// An executor whose engine reports when it speaks each word returns the new markers,
    /// or an empty array when there are none.
    /// A marker can be for audio that ``next()`` has not returned yet.
    /// Report a marker no later than the call after the one that returns the audio of the word,
    /// and report every marker before ``next()`` returns `nil`.
    ///
    /// An executor that learns only during a run whether its engine reports markers
    /// returns `nil` until the engine has reported the first one, and an array from then on.
    /// Such an executor returns `true` from ``mayReportWordMarkers``,
    /// so that the first marker has its piece of audio also when the engine reports it late.
    /// The system model does this, because the system does not report markers for every utterance.
    /// A marker whose range is not in the request's text, or whose time is not finite,
    /// ends the stream with an error of the kind ``SpeechSynthesisError/Kind/invalidResult``.
    /// A time before the start of the audio counts as the start, and a time after its end as its last frame.
    ///
    /// The default implementation returns `nil`, for an engine that gives no markers.
    ///
    /// - Returns: The new markers, or `nil` when the engine gives none for this text.
    func takeWordMarkers() -> [SpeechSynthesisWordMarker]?

    /// Whether ``takeWordMarkers()`` can return an array after it has returned `nil`.
    ///
    /// The synthesizer reads this property once, before its first call to ``next()``.
    /// Return `true` for an executor that learns only during a run whether its engine reports markers.
    /// The synthesizer then keeps each piece of audio until the next call to ``next()`` returns,
    /// as it does for an executor that has returned an array of markers.
    /// A first marker that the engine reports one call after the audio of its word is then in the piece
    /// of that word. With `false`, the synthesizer has returned that piece already, with no markers:
    /// the marker is in the next piece of the run, or in no piece when the run has no further audio.
    ///
    /// A stream of an executor that returns `true` gives each piece one call later.
    /// An executor that returns an array from its first call to ``takeWordMarkers()``,
    /// or `nil` from every call, does not need this property.
    ///
    /// The default implementation returns `false`.
    var mayReportWordMarkers: Bool { get }
}

extension SpeechSynthesisExecutor {
    /// Returns `false`, for an executor that has markers from its first call or never.
    public var mayReportWordMarkers: Bool { false }

    /// Returns `nil`, for an engine that gives no word markers.
    public func takeWordMarkers() -> [SpeechSynthesisWordMarker]? { nil }
}
