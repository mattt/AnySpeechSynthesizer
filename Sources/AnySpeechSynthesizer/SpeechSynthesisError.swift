import Foundation

/// An error in configuration, text, a voice, assets, playback, or a built-in model.
///
/// The package throws this error for its own checks, with every model,
/// and for a built-in model that fails.
/// The synthesizer does not change the type of another error:
///
/// - An error from your own model or executor is the error that it threw.
/// - A file system error from writing a file is that error, such as `CocoaError` or `POSIXError`.
/// - A network or file system error from an installation is that error.
/// - Task cancellation throws `CancellationError`.
///
/// Every error has a ``kind`` that names what went wrong
/// and a ``message`` that describes it.
/// ``underlyingError`` has the error that caused this one, if any.
///
/// Match an error by its kind:
///
/// ```swift
/// do {
///     try await synthesizer.speak(text, voice: voice)
/// } catch let error as SpeechSynthesisError where error.kind == .voiceNotFound {
///     print("Choose another voice: \(error.message)")
/// }
/// ```
///
/// The type has the shape of AnySpeechRecognizer's `SpeechRecognitionError`.
public struct SpeechSynthesisError: Error, Sendable, CustomStringConvertible, LocalizedError {
    /// What went wrong. More kinds can be added, so a `switch` over them needs a `default`.
    public struct Kind: Hashable, Sendable, CustomStringConvertible {
        /// The name of the kind, such as "Voice not found".
        public let description: String

        private init(_ description: String) {
            self.description = description
        }

        /// An option has a value that is out of range or not finite, or the package cannot write the file type.
        ///
        /// An option that a model cannot apply is not an error: the model ignores it.
        public static let unsupportedConfiguration = Kind("Unsupported configuration")
        /// The model cannot run on this device.
        public static let unavailableModel = Kind("Unavailable model")
        /// The request names a language and no voice, and the model has no voice for the language.
        public static let unsupportedLanguage = Kind("Unsupported language")
        /// The model has no voice with the requested identifier.
        public static let voiceNotFound = Kind("Voice not found")
        /// The text is empty, or its markup is not well formed.
        public static let invalidText = Kind("Invalid text")
        /// The model does not accept the markup of the text.
        public static let unsupportedMarkup = Kind("Unsupported markup")
        /// Required assets are absent.
        public static let missingAssets = Kind("Missing assets")
        /// A downloaded model file does not match its expected size or digest.
        public static let assetVerificationFailed = Kind("Asset verification failed")
        /// A model returned audio that is not consistent, or returned none.
        public static let invalidResult = Kind("Invalid result")
        /// The audio output stopped before the speech had played.
        public static let playbackInterrupted = Kind("Playback interrupted")
        /// A built-in model's engine or a system framework failed.
        public static let backendFailure = Kind("Backend failure")
    }

    /// What went wrong.
    public let kind: Kind

    /// A description of the error.
    public let message: String

    /// The error that caused this one, such as a system framework's.
    public let underlyingError: (any Error)?

    /// Creates a speech synthesis error.
    ///
    /// Prefer the static factories, such as ``voiceNotFound(_:)``,
    /// for the errors that they cover.
    ///
    /// - Parameters:
    ///   - kind: What went wrong.
    ///   - message: A description of the error.
    ///     If `nil`, the description is made from the kind and the underlying error.
    ///   - underlyingError: The error that caused this one.
    public init(
        kind: Kind,
        message: String? = nil,
        underlyingError: (any Error)? = nil
    ) {
        self.kind = kind
        self.message =
            message
            ?? underlyingError.map { "\(kind): \($0)" }
            ?? kind.description
        self.underlyingError = underlyingError
    }

    /// The message of the error.
    public var description: String { message }

    /// The message of the error.
    public var errorDescription: String? { message }
}

extension SpeechSynthesisError {
    /// An option has a value that is out of range or not finite, or the package cannot write the file type.
    /// - Parameter message: A description of the error.
    public static func unsupportedConfiguration(_ message: String) -> SpeechSynthesisError {
        SpeechSynthesisError(kind: .unsupportedConfiguration, message: message)
    }

    /// The model cannot run on this device.
    /// - Parameter message: A description of the error.
    public static func unavailableModel(_ message: String) -> SpeechSynthesisError {
        SpeechSynthesisError(kind: .unavailableModel, message: message)
    }

    /// The model has no voice for the requested language.
    /// - Parameter message: A description of the error.
    public static func unsupportedLanguage(_ message: String) -> SpeechSynthesisError {
        SpeechSynthesisError(kind: .unsupportedLanguage, message: message)
    }

    /// The model has no voice with the requested identifier.
    /// - Parameter message: A description of the error that names the voice.
    public static func voiceNotFound(_ message: String) -> SpeechSynthesisError {
        SpeechSynthesisError(kind: .voiceNotFound, message: message)
    }

    /// The text is empty, or its markup is not well formed.
    /// - Parameter message: A description of the error.
    public static func invalidText(_ message: String) -> SpeechSynthesisError {
        SpeechSynthesisError(kind: .invalidText, message: message)
    }

    /// The model does not accept the markup of the text.
    /// - Parameter message: A description of the error that names the markup.
    public static func unsupportedMarkup(_ message: String) -> SpeechSynthesisError {
        SpeechSynthesisError(kind: .unsupportedMarkup, message: message)
    }

    /// Required assets are absent; install them before synthesis.
    /// - Parameter message: A description of the error.
    public static func missingAssets(_ message: String) -> SpeechSynthesisError {
        SpeechSynthesisError(kind: .missingAssets, message: message)
    }

    /// A downloaded model file does not match its expected size or digest.
    /// - Parameter message: A description of the error that names the file.
    public static func assetVerificationFailed(_ message: String) -> SpeechSynthesisError {
        SpeechSynthesisError(kind: .assetVerificationFailed, message: message)
    }

    /// A model returned audio that is not consistent, or returned none.
    /// - Parameter message: A description of the error.
    public static func invalidResult(_ message: String) -> SpeechSynthesisError {
        SpeechSynthesisError(kind: .invalidResult, message: message)
    }

    /// The audio output stopped before the speech had played.
    /// - Parameter message: A description of the error.
    public static func playbackInterrupted(_ message: String) -> SpeechSynthesisError {
        SpeechSynthesisError(kind: .playbackInterrupted, message: message)
    }

    /// A built-in model's engine or a system framework failed.
    /// - Parameter underlying: The engine's error, which ``underlyingError`` returns.
    public static func backendFailure(underlying: any Error) -> SpeechSynthesisError {
        SpeechSynthesisError(
            kind: .backendFailure,
            message: "Speech synthesis failed: \(underlying.localizedDescription)",
            underlyingError: underlying
        )
    }
}
