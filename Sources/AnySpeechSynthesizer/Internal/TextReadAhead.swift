import Synchronization

/// The reader of a text that arrives in pieces: a task that asks the text for its elements and keeps them
/// until the pipeline takes them.
///
/// The pipeline takes the elements that the reader has without a wait, at the start of each run,
/// and it waits only when it has no text for a run.
/// The task asks for the next element in two cases: when the pipeline waits for text,
/// and while the text that it has read is less than ``limit`` UTF-16 code units after the text
/// that the runs have taken. With a limit of 0, the task reads only for a pipeline that waits.
/// So the task reads further text while a model speaks, and it keeps no more than the limit
/// and one element.
///
/// The task is not a child of the task that iterates the stream, so that it can read while a model speaks.
/// The reader cancels the task when the pipeline releases the reader, and a cancelled wait of the pipeline
/// ends at once, also when the text's iterator does not return for a cancellation.
final class TextReadAhead: Sendable {
    /// The end of the text.
    enum End: Sendable {
        case finished
        /// The error that the text threw.
        case failed(any Error)
    }

    private struct State {
        /// The elements that the pipeline has not taken, in order.
        var elements: [String] = []
        var end: End?
        /// The UTF-16 code units of all the elements that the task has read.
        var readCount = 0
        /// The offset of the end of the text that the runs have taken, in UTF-16 code units.
        var takenCount = 0
        /// Whether the pipeline waits for text, which lets the task read above the limit.
        var pipelineIsWaiting = false
        var isCancelled = false
        /// The task, when it waits for the pipeline to take text.
        var reader: CheckedContinuation<Void, Never>?
        /// The pipeline, when it waits for text.
        var pipeline: CheckedContinuation<Void, any Error>?

        func mayRead(limit: Int) -> Bool {
            pipelineIsWaiting || readCount - takenCount < limit
        }
    }

    /// The state, which the task and the pipeline share. The task holds it, and it does not hold the reader.
    private final class Box: Sendable {
        let state = Mutex(State())
        let limit: Int

        init(limit: Int) {
            self.limit = limit
        }

        /// Returns when the task may ask for the next element, or `false` when the reader is cancelled.
        func waitToRead() async -> Bool {
            await withCheckedContinuation { continuation in
                let resumesNow = state.withLock { state in
                    if state.isCancelled || state.mayRead(limit: limit) { return true }
                    state.reader = continuation
                    return false
                }
                if resumesNow { continuation.resume() }
            }
            return state.withLock { !$0.isCancelled }
        }

        /// Keeps an element, or the end of the text, and resumes a pipeline that waits.
        func keep(_ element: String?, end: End? = nil) {
            let waiting = state.withLock { state -> CheckedContinuation<Void, any Error>? in
                if let element {
                    state.elements.append(element)
                    state.readCount += element.utf16.count
                }
                if let end { state.end = end }
                state.pipelineIsWaiting = false
                defer { state.pipeline = nil }
                return state.pipeline
            }
            waiting?.resume()
        }

        /// Resumes the task when it may read.
        func resumeReader(_ change: (inout State) -> Void) {
            let waiting = state.withLock { state -> CheckedContinuation<Void, Never>? in
                change(&state)
                guard state.isCancelled || state.mayRead(limit: limit) else { return nil }
                defer { state.reader = nil }
                return state.reader
            }
            waiting?.resume()
        }
    }

    private let box: Box
    private let task: Task<Void, Never>

    /// Starts the task that reads a text.
    ///
    /// - Parameters:
    ///   - limit: The UTF-16 code units of text that the task reads before the pipeline needs them.
    ///   - makeReader: Makes the function that returns the next element of the text.
    init(limit: Int, makeReader: @escaping @Sendable () -> SynthesisPipeline.TextReader) {
        let box = Box(limit: limit)
        self.box = box
        task = Task {
            let reader = makeReader()
            while await box.waitToRead() {
                do {
                    guard let element = try await reader(nil) else {
                        box.keep(nil, end: .finished)
                        return
                    }
                    box.keep(element)
                } catch {
                    box.keep(nil, end: .failed(error))
                    return
                }
            }
        }
    }

    deinit {
        cancel()
    }

    /// Stops the task. A text whose iterator returns for a cancellation is then released.
    func cancel() {
        task.cancel()
        box.resumeReader { $0.isCancelled = true }
    }

    /// Returns the elements that the task has read and the pipeline has not taken, without a wait,
    /// and the end of the text when the task has reached it.
    func take() -> (elements: [String], end: End?) {
        box.state.withLock { state in
            defer { state.elements = [] }
            return (state.elements, state.end)
        }
    }

    /// Records that the runs have taken the text up to an offset, so that the task can read further.
    func didTake(upTo offset: Int) {
        box.resumeReader { $0.takenCount = max($0.takenCount, offset) }
    }

    /// Waits until the task has an element or the end of the text.
    ///
    /// - Throws: `CancellationError` when the task that waits is cancelled, at once.
    func wait() async throws {
        let box = box
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                let result = box.state.withLock { state -> Result<Void, any Error>? in
                    if Task.isCancelled { return .failure(CancellationError()) }
                    if !state.elements.isEmpty || state.end != nil { return .success(()) }
                    state.pipeline = continuation
                    state.pipelineIsWaiting = true
                    return nil
                }
                if let result {
                    continuation.resume(with: result)
                } else {
                    box.resumeReader { _ in }
                }
            }
        } onCancel: {
            let waiting = box.state.withLock { state -> CheckedContinuation<Void, any Error>? in
                defer { state.pipeline = nil }
                return state.pipeline
            }
            waiting?.resume(throwing: CancellationError())
        }
    }
}
