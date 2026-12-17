import AVFoundation

/// Speech that arrives while a model makes it.
///
/// ``SpeechSynthesizer/streamSynthesis(of:voice:options:)-(SpeechText,_,_)`` returns this type.
/// The stream does no work until you iterate it.
/// Each iteration makes a new executor and speaks the text from its start.
/// For a text in pieces, each iteration iterates the sequence of the text again.
///
/// The stream checks the request when the first piece is asked for,
/// so an empty text or an unknown voice is an error from the first iteration step.
///
/// The stream asks the model for a piece only when you ask the stream for one.
/// With a model that makes audio on demand, a slow consumer does not make audio pile up.
/// The system model cannot wait: it holds the audio that you have not read yet.
///
/// When a model gives word markers, the stream returns a piece after the model has returned the next piece,
/// so that a marker that the model reports just after the audio of its word is in the correct piece.
///
/// To stop early, stop iterating or cancel the task.
/// A cancelled stream throws `CancellationError`, also when the model or the text's sequence
/// throws another error for the cancellation, such as `URLError.cancelled`.
/// All the pieces of one stream have one sample rate and channel count.
/// An error is the end of the stream: the iterator returns `nil` afterward.
public struct SynthesisStream: AsyncSequence, Sendable {
    /// A piece of speech with its position in the whole.
    public typealias Element = SynthesizedAudio

    /// A ``SpeechSynthesisError``, an error from the model, or `CancellationError`.
    public typealias Failure = any Error

    let model: any SpeechSynthesisModel
    let source: SynthesisPipeline.Source

    /// Creates an iterator with a new executor that speaks the text from its start.
    public func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(pipeline: SynthesisPipeline(model: model, source: source))
    }

    /// Asks the model for audio and returns it in the stream's format.
    public struct AsyncIterator: AsyncIteratorProtocol {
        private var pipeline: SynthesisPipeline

        init(pipeline: SynthesisPipeline) {
            self.pipeline = pipeline
        }

        /// Returns the next piece of speech.
        ///
        /// - Parameter actor: The actor that the caller runs on.
        /// - Returns: The next piece, or `nil` after the last one or after an error.
        /// - Throws: A ``SpeechSynthesisError``, an error from the model, or `CancellationError`.
        public mutating func next(
            isolation actor: isolated (any Actor)? = #isolation
        ) async throws -> SynthesizedAudio? {
            try await pipeline.next(isolation: actor)
        }
    }
}
