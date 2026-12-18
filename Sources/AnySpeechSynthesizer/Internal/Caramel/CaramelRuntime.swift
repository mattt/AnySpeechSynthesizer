// This file is adapted from Caramel-2 (https://huggingface.co/naklecha/caramel-2,
// revision c9d3330b16626cbbf49339387c67386326aed792),
// Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), licensed under the Apache License, Version 2.0.
// It ports the loading of the files in `CaramelEngine.__init__`, and `CaramelEngine._get_schedule`,
// `_patches`, `_patches_batch`, the takes of `generate`, and the tone prefix of `_prepare_prefix` in `caramel.py`.
// This file was changed from the original:
// the code is rewritten in Swift for MLX Swift; a run is a value that makes one patch for each call,
// where the original has a generator; the noise comes from a key for each run and not from MLX's global state;
// the vocoder decodes a whole take a few patches at a time, where the original decodes it in one call;
// the code sets no memory limit; the thread, the sharing of the loaded weights, and the queue of runs are new;
// and the pieces of a stream get a slow automatic gain and a peak limiter,
// where the original returns the vocoder's samples.
// See the NOTICE file.

#if MLX
    import Foundation
    import MLX
    import Synchronization

    /// The global actor of the package's MLX work: loading the weights and making audio.
    ///
    /// A patch takes tens of milliseconds on the GPU,
    /// so the work runs on a thread of its own and not on Swift's cooperative pool,
    /// and callers suspend while it runs.
    /// The thread is the same for the life of the process.
    /// MLX keeps a compiled function's trace for each thread that calls it,
    /// and each new thread traces the function again,
    /// so a dispatch queue, whose worker threads come and go, would add traces without a limit.
    /// The actor has the shape of AnySoundIsolator's `InworldDevice`.
    @globalActor actor CaramelDevice {
        static let shared = CaramelDevice()

        /// The name of the thread that runs the work.
        static let threadName = "AnySpeechSynthesizer.Caramel"

        private let executor = ThreadExecutor(name: threadName)

        nonisolated var unownedExecutor: UnownedSerialExecutor { executor.asUnownedSerialExecutor() }
    }

    /// A serial executor that runs its jobs, in order, on one thread that it starts.
    ///
    /// The thread waits on a condition while there are no jobs and never ends,
    /// so the executor must live as long as the process.
    final class ThreadExecutor: SerialExecutor, @unchecked Sendable {
        // The condition guards `jobs`. The thread is set once in the initializer.
        private let condition = NSCondition()
        private var jobs: [UnownedJob] = []
        private var thread: Thread?

        init(name: String) {
            let thread = Thread { [unowned self] in run() }
            thread.name = name
            thread.qualityOfService = .userInitiated
            self.thread = thread
            thread.start()
        }

        func enqueue(_ job: consuming ExecutorJob) {
            let job = UnownedJob(job)
            condition.withLock {
                jobs.append(job)
                condition.signal()
            }
        }

        func checkIsolated() {
            precondition(Thread.current === thread, "The code is not on the executor's thread.")
        }

        private func run() -> Never {
            while true {
                let job = condition.withLock {
                    while jobs.isEmpty { condition.wait() }
                    return jobs.removeFirst()
                }
                job.runSynchronously(on: asUnownedSerialExecutor())
            }
        }
    }

    /// The loaded files of Caramel-2, which make the audio of one run at a time on the GPU.
    ///
    /// The runtime is isolated to ``CaramelDevice``, so loading and synthesis run on its thread.
    @CaramelDevice final class CaramelRuntime {
        /// The sample rate of the audio, in hertz.
        nonisolated let sampleRate: Double
        /// The queue of runs, which admits one run at a time.
        nonisolated let admission = CaramelAdmission()

        let configuration: CaramelConfiguration
        let tokenizer: CaramelTokenizer

        /// The parts of the runtime that hold arrays of MLX.
        ///
        /// They are in one value, so that the deinitializer can release them before it clears MLX's cache.
        private struct Parts {
            let model: CaramelAcousticModel
            let vocoder: CaramelVocoder
            let voices: [String: CaramelVoice]
            /// The two steps of a run. MLX compiles each once for the shapes of its inputs.
            let flowStep: ([MLXArray]) -> [MLXArray]
            let autoregressiveStep: ([MLXArray]) -> [MLXArray]
            var schedules: [Int: PreparedSchedule] = [:]
        }

        /// The parts, which are `nil` only in the deinitializer.
        private var parts: Parts?

        var model: CaramelAcousticModel { parts!.model }
        var vocoder: CaramelVocoder { parts!.vocoder }
        var voices: [String: CaramelVoice] { parts!.voices }

        /// A schedule with its values as arrays, so that a step takes them as inputs.
        struct PreparedSchedule {
            let schedule: CaramelSchedule
            /// One embedding for each step, each with the shape `[1, 1, hiddenSize]`.
            let timeEmbeddings: [MLXArray]
            /// The guidance weight of each step, as a float32 scalar.
            let weights: [MLXArray]
            /// The length of each step in time, as a float32 scalar.
            let timeSteps: [MLXArray]
        }

        /// Creates a runtime from loaded parts.
        ///
        /// - Parameter compiles: Whether MLX compiles the two steps. Tests of single steps turn it off.
        init(
            configuration: CaramelConfiguration,
            tokenizer: CaramelTokenizer,
            model: CaramelAcousticModel,
            vocoder: CaramelVocoder,
            voices: [String: CaramelVoice],
            compiles: Bool = true
        ) {
            self.configuration = configuration
            self.tokenizer = tokenizer
            sampleRate = Double(configuration.sampleRate)
            parts = Parts(
                model: model,
                vocoder: vocoder,
                voices: voices,
                flowStep: compiles ? compile(inputs: [], outputs: []) { model.flowStep($0) } : { model.flowStep($0) },
                autoregressiveStep: compiles
                    ? compile(inputs: [], outputs: []) { model.autoregressiveStep($0) }
                    : { model.autoregressiveStep($0) }
            )
            BufferCacheLimit.acquire()
        }

        /// Loads the five files of a checkpoint from a directory.
        ///
        /// - Throws: A ``SpeechSynthesisError`` when a file is not one that the package runs,
        ///   or an MLX error when a file cannot be read.
        convenience init(contentsOf directory: URL) throws {
            typealias Path = CaramelCheckpoint.Path
            let configuration = try CaramelConfiguration(contentsOf: directory.appending(path: Path.configuration))
            let tokenizer = try CaramelTokenizer(contentsOf: directory.appending(path: Path.tokenizer))
            let (model, vocoder, voices) = try Device.withDefaultDevice(.gpu) {
                // Each reader is the one owner of its file's arrays, so that it can release them.
                let model = try CaramelAcousticModel(
                    configuration: configuration,
                    weights: CaramelWeights(
                        try loadArrays(url: directory.appending(path: Path.model)),
                        dtype: .bfloat16,
                        file: Path.model
                    )
                )
                let vocoder = try CaramelVocoder(
                    rates: configuration.vocoderRates,
                    featureSize: configuration.featureSize,
                    weights: CaramelWeights(
                        try loadArrays(url: directory.appending(path: Path.vocoder)),
                        dtype: .float32,
                        file: Path.vocoder
                    )
                )
                let voiceWeights = CaramelWeights(
                    try loadArrays(url: directory.appending(path: Path.voices)),
                    dtype: .bfloat16,
                    file: Path.voices
                )
                var voices: [String: CaramelVoice] = [:]
                for voice in CaramelSpeechSynthesisModel.voices {
                    voices[voice.id] = try CaramelVoice(
                        voiceWeights,
                        identifier: voice.id,
                        configuration: configuration
                    )
                }
                try voiceWeights.finish()
                return (model, vocoder, voices)
            }
            self.init(
                configuration: configuration,
                tokenizer: tokenizer,
                model: model,
                vocoder: vocoder,
                voices: voices
            )
        }

        // The last owner can be on any thread.
        // An isolated deinitializer releases the compiled functions and the weights on the thread of `CaramelDevice`,
        // where MLX traced the functions.
        // It releases them before it clears MLX's cache. Swift releases stored properties after the body
        // of a deinitializer, so without this order the buffers of the weights would go into the cache
        // after it was cleared, and stay there.
        isolated deinit {
            parts = nil
            BufferCacheLimit.release()
        }

        /// Returns the schedule for a number of steps, with the time embeddings that the estimator computes once.
        func schedule(stepCount: Int) -> PreparedSchedule {
            if let prepared = parts?.schedules[stepCount] { return prepared }
            let schedule = CaramelSchedule(stepCount: stepCount)
            let table = model.estimator.timeTable(schedule.times)
            let prepared = PreparedSchedule(
                schedule: schedule,
                timeEmbeddings: (0 ..< stepCount).map { table[$0] },
                weights: schedule.weights.map { MLXArray($0) },
                timeSteps: schedule.timeSteps.map { MLXArray($0) }
            )
            eval(prepared.timeEmbeddings + prepared.weights + prepared.timeSteps)
            parts?.schedules[stepCount] = prepared
            return prepared
        }

        /// The text that the model reads for a segment: the tone in parentheses, and then the segment.
        static func prompt(for text: String, tone: String) -> String {
            let text = CaramelTokenizer.collapsingWhitespace(text)
            return tone.isEmpty ? text : "(\(tone))\(text)"
        }

        /// The tokens of a segment, with the token that starts the audio at the end.
        func tokens(for text: String, tone: String, readsPauseTags: Bool) throws -> [Int32] {
            try tokenizer.encode(Self.prompt(for: text, tone: tone), readsPauseTags: readsPauseTags)
                + [CaramelTokenizer.audioStart]
        }

        /// The noise that the patches of a run start from, with the shape `[patches, 1, patchSize, featureSize]`.
        ///
        /// The original seeds MLX's global state and draws from it once.
        /// The global state splits its key and draws with the second part, so this function does the same with a key
        /// of its own, and a run does not depend on other code that draws random numbers.
        func noise(seed: UInt64, patchCount: Int) -> MLXArray {
            let (_, key) = MLXRandom.split(key: MLXRandom.key(seed))
            return MLXRandom.normal(
                [patchCount, 1, configuration.patchSize, configuration.featureSize],
                dtype: model.dtype,
                key: key
            )
        }

        /// Starts the run of one segment: the model reads the voice and the text.
        ///
        /// - Parameters:
        ///   - tokens: The tokens from ``tokens(for:tone:readsPauseTags:)``.
        ///   - voice: The identifier of a voice.
        ///   - noise: Noise in place of the run's own, for a comparison with the original.
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/voiceNotFound``
        ///   for a voice that the file of the voices does not have, or of the kind
        ///   ``SpeechSynthesisError/Kind/invalidText`` for more tokens than the model reads in one run.
        func makeGeneration(
            tokens: [Int32],
            voice: String,
            seed: UInt64,
            stepCount: Int,
            noise: MLXArray? = nil
        ) throws -> CaramelGeneration {
            guard let voice = voices[voice] else {
                throw SpeechSynthesisError.voiceNotFound("Caramel-2 has no voice with the identifier \(voice).")
            }
            return try Device.withDefaultDevice(.gpu) {
                let prefill = try model.prefill(tokens: tokens, voice: voice)
                let noise = noise ?? self.noise(seed: seed, patchCount: prefill.patchLimit)
                let previous = MLXArray.zeros(
                    [1, configuration.patchSize, configuration.featureSize],
                    dtype: model.dtype
                )
                eval([prefill.hidden, prefill.residual, previous, noise] + prefill.caches)
                return CaramelGeneration(
                    hidden: prefill.hidden,
                    residual: prefill.residual,
                    previous: previous,
                    caches: prefill.caches,
                    noise: noise,
                    prefixLength: prefill.prefixLength,
                    patchLimit: prefill.patchLimit,
                    schedule: schedule(stepCount: stepCount)
                )
            }
        }

        /// Makes the next patch of a run, or returns `nil` when the run has ended.
        ///
        /// A run ends when the model decides to stop after its third patch, or at the run's limit of patches.
        ///
        /// - Returns: A patch with the shape `[1, patchSize, featureSize]`.
        func nextPatch(of generation: inout CaramelGeneration) -> MLXArray? {
            guard !generation.isFinished else { return nil }
            let (flowStep, autoregressiveStep) = (parts!.flowStep, parts!.autoregressiveStep)
            return Device.withDefaultDevice(.gpu) {
                let schedule = generation.schedule
                let conditions = model.flowConditions(hidden: generation.hidden, residual: generation.residual)
                let previous = model.flowPrevious(generation.previous)
                var patch = generation.noise[generation.patchCount]
                for step in schedule.schedule.skippedSteps ..< schedule.schedule.stepCount {
                    patch =
                        flowStep([
                            patch, conditions, schedule.timeEmbeddings[step], previous, schedule.weights[step],
                            schedule.timeSteps[step],
                        ])[0]
                }
                let position = MLXArray(Int32(generation.prefixLength + generation.patchCount))
                let output = autoregressiveStep([generation.hidden, patch, position] + generation.caches)
                let stop = output[0]
                generation.hidden = output[1]
                generation.residual = output[2]
                generation.caches = Array(output[3...])
                generation.previous = patch
                eval([stop, patch, generation.hidden, generation.residual] + generation.caches)
                generation.patchCount += 1
                generation.lastStopDecision = stop.item(Int32.self)
                let stops = generation.patchCount > 3 && generation.lastStopDecision == 1
                if stops || generation.patchCount >= generation.patchLimit { generation.isFinished = true }
                return patch
            }
        }

        /// Starts several takes of one segment, which the model makes in one batch.
        ///
        /// The model reads the voice and the text once. Take `k` starts from the noise of the seed `seed + k`,
        /// so the first take starts from the noise of a run with one take.
        ///
        /// - Parameters:
        ///   - tokens: The tokens from ``tokens(for:tone:readsPauseTags:)``.
        ///   - voice: The identifier of a voice.
        ///   - count: The number of takes.
        /// - Throws: The errors of ``makeGeneration(tokens:voice:seed:stepCount:noise:)``.
        func makeTakes(
            tokens: [Int32],
            voice: String,
            seed: UInt64,
            stepCount: Int,
            count: Int
        ) throws -> CaramelTakes {
            guard let voice = voices[voice] else {
                throw SpeechSynthesisError.voiceNotFound("Caramel-2 has no voice with the identifier \(voice).")
            }
            return try Device.withDefaultDevice(.gpu) {
                let prefill = try model.prefill(tokens: tokens, voice: voice)
                func each(_ array: MLXArray) -> MLXArray { repeated(array, count: count, axis: 0) }
                let noise = concatenated(
                    (0 ..< count).map { self.noise(seed: seed &+ UInt64($0), patchCount: prefill.patchLimit) },
                    axis: 1
                )
                let previous = MLXArray.zeros(
                    [count, configuration.patchSize, configuration.featureSize],
                    dtype: model.dtype
                )
                let generation = CaramelGeneration(
                    hidden: each(prefill.hidden),
                    residual: each(prefill.residual),
                    previous: previous,
                    caches: prefill.caches.map(each),
                    noise: noise,
                    prefixLength: prefill.prefixLength,
                    patchLimit: prefill.patchLimit,
                    schedule: schedule(stepCount: stepCount)
                )
                eval([generation.hidden, generation.residual, previous, noise] + generation.caches)
                return CaramelTakes(generation: generation, count: count)
            }
        }

        /// Makes the next patch of every take, and marks the takes that the model ends.
        ///
        /// The takes end as in the original's `_patches_batch`: a take ends when the model decides to stop
        /// after its third patch. When half of the takes have ended, the others get a limit of patches
        /// from the median length of the ended takes, and a take that reaches a limit did not stop by itself.
        func advance(_ takes: inout CaramelTakes) {
            guard !takes.isFinished else { return }
            let (flowStep, autoregressiveStep) = (parts!.flowStep, parts!.autoregressiveStep)
            Device.withDefaultDevice(.gpu) {
                let schedule = takes.generation.schedule
                let conditions = model.flowConditions(
                    hidden: takes.generation.hidden,
                    residual: takes.generation.residual
                )
                let previous = model.flowPrevious(takes.generation.previous)
                var patch = takes.generation.noise[takes.generation.patchCount]
                for step in schedule.schedule.skippedSteps ..< schedule.schedule.stepCount {
                    patch =
                        flowStep([
                            patch, conditions, schedule.timeEmbeddings[step], previous, schedule.weights[step],
                            schedule.timeSteps[step],
                        ])[0]
                }
                let position = MLXArray(Int32(takes.generation.prefixLength + takes.generation.patchCount))
                let output = autoregressiveStep(
                    [takes.generation.hidden, patch, position] + takes.generation.caches
                )
                let stop = output[0]
                takes.generation.hidden = output[1]
                takes.generation.residual = output[2]
                takes.generation.caches = Array(output[3...])
                takes.generation.previous = patch
                eval([stop, patch, takes.generation.hidden, takes.generation.residual] + takes.generation.caches)
                takes.generation.patchCount += 1
                takes.record(patch: patch, stops: stop.asArray(Int32.self))
            }
        }

        /// Returns to the system the GPU buffers that MLX keeps for reuse.
        func releaseBuffers() {
            Memory.clearCache()
        }
    }

    /// The state of the run of one segment. It belongs to the thread of ``CaramelDevice``.
    struct CaramelGeneration {
        /// The hidden state of the base model, which decides the next patch and when to stop.
        var hidden: MLXArray
        /// The hidden state of the residual model.
        var residual: MLXArray
        /// The patch before the next one, or zeros before the first.
        var previous: MLXArray
        /// The key and value caches of both language models, each of a fixed size.
        var caches: [MLXArray]
        /// The noise of every patch that the run can make.
        let noise: MLXArray
        let prefixLength: Int
        /// The most patches of the run.
        let patchLimit: Int
        let schedule: CaramelRuntime.PreparedSchedule
        /// The number of patches that the run has made.
        var patchCount = 0
        /// The model's stop decision for the newest patch: 1 to stop.
        var lastStopDecision: Int32 = 0
        var isFinished = false
    }

    /// The takes of one segment, which the model makes in one batch. They belong to the thread of ``CaramelDevice``.
    struct CaramelTakes {
        /// The state of the batch. Its arrays have one row for each take.
        var generation: CaramelGeneration
        let count: Int
        /// The patches of each take, each with the shape `[1, patchSize, featureSize]`.
        private(set) var patches: [[MLXArray]]
        /// Whether the model ended each take by itself.
        private(set) var stopped: [Bool]
        /// The numbers of patches of the takes that have ended, in the order in which they ended.
        private(set) var finishedLengths: [Int] = []
        /// The most patches of a take. It becomes less when half of the takes have ended.
        private(set) var limit: Int
        private(set) var isFinished = false

        init(generation: CaramelGeneration, count: Int) {
            self.generation = generation
            self.count = count
            patches = [[MLXArray]](repeating: [], count: count)
            stopped = [Bool](repeating: false, count: count)
            limit = generation.patchLimit
        }

        /// The limit of patches after some takes have ended, as the original computes it:
        /// 1.35 times the median length of the ended takes, and 4 patches more.
        ///
        /// - Returns: The new limit, or `nil` while fewer than half of the takes have ended.
        static func limit(finishedLengths: [Int], count: Int, patchLimit: Int) -> Int? {
            guard finishedLengths.count >= (count + 1) / 2, !finishedLengths.isEmpty else { return nil }
            return min(patchLimit, Int(CaramelSignal.median(finishedLengths.map(Double.init)) * 1.35) + 4)
        }

        /// Adds the newest patch of the batch to the takes that have not ended.
        ///
        /// - Parameters:
        ///   - patch: The patch of every take, with the shape `[count, patchSize, featureSize]`.
        ///   - stops: The model's stop decision for each take: 1 to stop.
        mutating func record(patch: MLXArray, stops: [Int32]) {
            let made = generation.patchCount
            for take in 0 ..< count where !stopped[take] {
                patches[take].append(patch[take ..< take + 1])
                if made > 3, stops[take] == 1 {
                    stopped[take] = true
                    finishedLengths.append(made)
                }
            }
            if let limit = Self.limit(finishedLengths: finishedLengths, count: count, patchLimit: generation.patchLimit)
            {
                self.limit = limit
            }
            if stopped.allSatisfy({ $0 }) || made >= limit { isFinished = true }
        }
    }

    /// A queue that admits one caller at a time, in the order in which the callers arrive.
    ///
    /// A mutex guards the queue, so that a cancellation handler can remove a caller from it without an actor.
    /// Each continuation leaves the queue under the mutex, so it has one owner,
    /// and it is resumed after the mutex is released.
    /// The type is the `Admission` of AnySoundIsolator's Inworld executor.
    final class CaramelAdmission: Sendable {
        private typealias Waiter = CheckedContinuation<Void, any Error>

        private struct State {
            var isBusy = false
            var waiting: [(id: UUID, waiter: Waiter)] = []
        }

        private let state = Mutex(State())

        /// The number of callers that wait for the caller in progress.
        var waitingCount: Int { state.withLock { $0.waiting.count } }

        /// Whether a caller is admitted.
        var isBusy: Bool { state.withLock { $0.isBusy } }

        /// Waits until the callers that arrived earlier have left.
        ///
        /// - Parameter admitsCancelledTaskWhenFree: Whether a cancelled task is admitted when no caller is.
        ///   With `true`, the caller does its own check for a cancellation after this method,
        ///   where it can free what it holds. A cancelled task never waits in the queue.
        /// - Throws: `CancellationError` when the task is cancelled before the caller is admitted.
        func enter(admitsCancelledTaskWhenFree: Bool = false) async throws {
            let id = UUID()
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { (waiter: Waiter) in
                    let admitted: Result<Void, any Error>? = state.withLock { state in
                        if admitsCancelledTaskWhenFree, !state.isBusy {
                            state.isBusy = true
                            return .success(())
                        }
                        // The handler sets the flag before it runs,
                        // so a caller that it did not find in the queue sees the flag.
                        if Task.isCancelled { return .failure(CancellationError()) }
                        guard state.isBusy else {
                            state.isBusy = true
                            return .success(())
                        }
                        state.waiting.append((id, waiter))
                        return nil
                    }
                    if let admitted { waiter.resume(with: admitted) }
                }
            } onCancel: {
                let waiter = state.withLock { state -> Waiter? in
                    guard let index = state.waiting.firstIndex(where: { $0.id == id }) else { return nil }
                    return state.waiting.remove(at: index).waiter
                }
                waiter?.resume(throwing: CancellationError())
            }
        }

        /// Admits the next caller, or marks the queue as free.
        func leave() {
            let next = state.withLock { state -> Waiter? in
                guard !state.waiting.isEmpty else {
                    state.isBusy = false
                    return nil
                }
                return state.waiting.removeFirst().waiter
            }
            next?.resume()
        }
    }

    /// Limits MLX's cache of free GPU buffers while a runtime is loaded.
    ///
    /// MLX keeps the buffers that a computation frees, up to a limit that is its memory limit by default.
    /// The original sets the limit to 256 MB for the process. The limit is one setting for the process,
    /// so the package lowers it only while a runtime is loaded, and then puts back the limit that it found,
    /// as AnySoundIsolator does.
    private enum BufferCacheLimit {
        static let byteCount = 256 << 20

        private struct State {
            var users = 0
            var previous: Int?
        }

        private static let state = Mutex(State())

        static var userCount: Int { state.withLock { $0.users } }

        static func acquire() {
            state.withLock { state in
                state.users += 1
                guard state.users == 1 else { return }
                let current = Memory.cacheLimit
                if current > byteCount {
                    state.previous = current
                    Memory.cacheLimit = byteCount
                }
            }
        }

        static func release() {
            state.withLock { state in
                state.users -= 1
                guard state.users == 0 else { return }
                // Leave a limit that the app set in the meantime as it is.
                if let previous = state.previous, Memory.cacheLimit == byteCount {
                    Memory.cacheLimit = previous
                }
                state.previous = nil
                Memory.clearCache()
            }
        }
    }

    extension CaramelRuntime {
        /// The runtime of one directory of files, while something uses it, and the load that callers share.
        private struct Entry {
            weak var runtime: CaramelRuntime?
            let load = SharedWork<CaramelRuntime>()
        }

        /// A directory of files: its location and the identities of the five files as they were verified.
        ///
        /// The identities are part of the key, so that files which replace others at the same location,
        /// while a run still uses the first, get a runtime of their own.
        private struct Key: Hashable {
            let directory: URL
            let identities: [String: CaramelAssetStore.FileIdentity]
        }

        private nonisolated static let entries = Mutex<[Key: Entry]>([:])

        /// The runtimes that stay loaded for a time after their last run, with the mark of the newest hold.
        private nonisolated static let held = Mutex<[ObjectIdentifier: (runtime: CaramelRuntime, mark: UUID)]>([:])

        /// The time that the weights stay loaded after the last executor of a runtime is released.
        ///
        /// A text that arrives in pieces has a new executor for each sentence, one after the other.
        /// Without the hold, each sentence would load the weights again, and a gap would come before its audio.
        nonisolated static let idleLifetime: Duration = .seconds(30)

        /// Returns the runtime for a directory of files, which the executors that exist at the same time share.
        ///
        /// Callers that ask for files that are not loaded share one load, and they wait for it without a lock.
        /// Cancelling one caller ends its wait; the load stops when no caller waits for it.
        ///
        /// The load reads the files by their paths, some time after the store compared them with its record.
        /// So the function compares the identity of each file with the verified one before the load and after it.
        /// A file that was replaced in between, such as the file of the voices, never reaches a runtime.
        ///
        /// - Parameters:
        ///   - directory: The directory of the five files.
        ///   - identities: The identity of each file as the store verified it, by its path.
        ///   - load: Loads the files. Tests replace it.
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/assetVerificationFailed``
        ///   when a file at the location is not the verified one before or after the load, or the error of the load.
        nonisolated static func shared(
            contentsOf directory: URL,
            identities: [String: CaramelAssetStore.FileIdentity],
            load: @escaping @Sendable (URL) async throws -> CaramelRuntime = load(contentsOf:)
        ) async throws -> CaramelRuntime {
            let directory = directory.resolvingSymlinksInPath().standardizedFileURL
            let key = Key(directory: directory, identities: identities)
            let work = entries.withLock { entries in
                // Remove the entries of earlier files at this location that nothing uses.
                for (other, entry) in entries where other.directory == key.directory && other != key {
                    if entry.runtime == nil, !entry.load.isRunning, entry.load.callerCount == 0 {
                        entries[other] = nil
                    }
                }
                let entry = entries[key] ?? Entry()
                entries[key] = entry
                return entry.load
            }
            return try await work.value {
                // The work looks at the table itself.
                // A caller that looked before it waited could miss a load that ended in between,
                // and then load a second copy of the weights.
                if let loaded = entries.withLock({ $0[key]?.runtime }) { return loaded }
                func check() throws {
                    for (path, identity) in identities
                    where CaramelAssetStore.fileIdentity(directory.appending(path: path)) != identity {
                        throw SpeechSynthesisError.assetVerificationFailed(
                            "The model file \(path) is not the file that was verified. Install the model's files again."
                        )
                    }
                }
                try check()
                let runtime = try await load(directory)
                try check()
                entries.withLock { $0[key]?.runtime = runtime }
                return runtime
            }
        }

        /// Keeps a runtime loaded for a time, counted from this call.
        nonisolated static func hold(_ runtime: CaramelRuntime, for duration: Duration = idleLifetime) {
            let id = ObjectIdentifier(runtime)
            let mark = UUID()
            held.withLock { $0[id] = (runtime, mark) }
            Task {
                try? await Task.sleep(for: duration)
                // A newer hold has another mark, and it keeps the runtime.
                let released = held.withLock { held -> CaramelRuntime? in
                    guard held[id]?.mark == mark else { return nil }
                    return held.removeValue(forKey: id)?.runtime
                }
                withExtendedLifetime(released) {}
            }
        }

        /// Ends every hold now, for tests. A runtime that nothing else uses is then released.
        nonisolated static func endHolds() {
            let released = held.withLock { held in
                defer { held.removeAll() }
                return held.values.map(\.runtime)
            }
            withExtendedLifetime(released) {}
        }

        /// The number of runtimes that exist, for tests.
        nonisolated static var count: Int { BufferCacheLimit.userCount }

        /// Loads the files of a directory on ``CaramelDevice``.
        private nonisolated static func load(contentsOf directory: URL) async throws -> CaramelRuntime {
            try await CaramelRuntime(contentsOf: directory)
        }

        /// Whether a runtime for a directory is loaded, for tests.
        nonisolated static func isLoaded(contentsOf directory: URL) -> Bool {
            let directory = directory.resolvingSymlinksInPath().standardizedFileURL
            return entries.withLock { entries in
                entries.contains { $0.key.directory == directory && $0.value.runtime != nil }
            }
        }
    }

    /// Speaks the segments of one request, one after the other, and returns the audio in pieces of two patches.
    ///
    /// The pieces have the gain and the limiter of ``CaramelStreamLevel``, unless the plan turns them off.
    /// The executor's state belongs to ``CaramelDevice``.
    /// It enters the runtime's queue with its first call and leaves it when the run ends or the executor is released,
    /// so the runtime holds the caches of one run at a time.
    /// Calls that overlap run one at a time, in the order in which they reached the executor.
    @CaramelDevice final class CaramelSpeechExecutor: SpeechSynthesisExecutor {
        /// The number of patches in a piece of audio: 320 milliseconds, as in the original's `stream`.
        static let patchesPerPiece = 2

        /// The most patches that the vocoder decodes in one call for a whole take: 0.64 seconds of audio.
        ///
        /// The vocoder's memory for one call grows with the patches of the call,
        /// so this number limits the memory of a long take.
        /// For a take of 320 patches, MLX's peak was 3.0 GB with 4 patches in a call, 5.1 GB with 16,
        /// and 10.2 GB with all in one call, and 4 or 8 patches took the least time.
        nonisolated static let patchesPerDecodedPiece = 4

        /// A step of a whole run, which a test can follow.
        enum WholeRunStep: Sendable, Equatable {
            /// The model made a patch of every take that has not ended. The value is the number of such steps.
            case patches(Int)
            /// The vocoder decoded a piece of a take. The values are the take's index and its decoded frames.
            case decoded(take: Int, frames: Int)
        }

        /// A function that the executor calls after each step of a whole run, for tests.
        /// The executor checks for a cancellation after the call.
        var afterWholeRunStep: (@Sendable (WholeRunStep) -> Void)?

        private let runtime: CaramelRuntime
        private let plan: CaramelPlan
        /// The index of the segment that the next run speaks.
        private var segmentIndex = 0
        private var generation: CaramelGeneration?
        private var vocoderState: CaramelVocoder.StreamState?
        /// The gain and the limiter of the stream, or `nil` for a plan without them.
        /// One value serves all the runs of the stream, also those of the executors before this one and after it.
        /// The limiter's gain goes from one run to the next, and the automatic gain starts each run anew.
        private nonisolated let streamState: CaramelStreamState?
        private var isAdmitted = false
        private var isFinished = false
        /// The queue of this executor's calls.
        private nonisolated let calls = CaramelAdmission()

        /// Creates an executor.
        ///
        /// - Parameters:
        ///   - streamState: The state of the stream that the executor's audio is a part of.
        ///     The default is the state of a new stream.
        ///   - streamGainInDecibels: The gain at the start of each run of a stream, when the state has no level yet.
        ///     Tests pass another value.
        nonisolated init(
            runtime: CaramelRuntime,
            plan: CaramelPlan,
            streamState: CaramelStreamState = CaramelStreamState(),
            streamGainInDecibels: Double = CaramelStreamLevel.gainInDecibels
        ) {
            self.runtime = runtime
            self.plan = plan
            self.streamState = plan.appliesStreamGain ? streamState : nil
            if plan.appliesStreamGain {
                streamState.makeLevel(sampleRate: runtime.sampleRate, gainInDecibels: streamGainInDecibels)
            }
        }

        // The last owner can be on any thread. The deinitializer frees the run's caches on the thread of
        // `CaramelDevice`, lets the next run start, and keeps the weights loaded for the sentence that may follow.
        isolated deinit {
            end()
            CaramelRuntime.hold(runtime)
        }

        func next() async throws -> AudioSamples? {
            // A call in a cancelled task must end the run and free the runtime's turn, as every error does.
            // So a cancelled task that finds no other call enters, and the check below throws inside the scope
            // that ends the run. A cancelled task behind another call throws here: that call owns the run.
            try await calls.enter(admitsCancelledTaskWhenFree: true)
            defer { calls.leave() }
            guard !isFinished else { return nil }
            do {
                try Task.checkCancellation()
                if !isAdmitted {
                    // The wait ends with `CancellationError` when the task is cancelled.
                    try await runtime.admission.enter()
                    isAdmitted = true
                }
                try Task.checkCancellation()
                if plan.isWhole { return try nextWholeRun() }
                while true {
                    if generation == nil {
                        guard segmentIndex < plan.segments.count else {
                            end()
                            return nil
                        }
                        let tokens = try runtime.tokens(
                            for: plan.segments[segmentIndex],
                            tone: plan.tone,
                            readsPauseTags: plan.readsPauseTags
                        )
                        segmentIndex += 1
                        generation = try runtime.makeGeneration(
                            tokens: tokens,
                            voice: plan.voice,
                            seed: plan.seed,
                            stepCount: plan.steps
                        )
                        vocoderState = CaramelVocoder.StreamState()
                        streamState?.withLevel { $0.startRun() }
                        try Task.checkCancellation()
                    }
                    var patches: [MLXArray] = []
                    while patches.count < Self.patchesPerPiece, let patch = runtime.nextPatch(of: &generation!) {
                        patches.append(patch)
                        try Task.checkCancellation()
                    }
                    if generation?.isFinished == true { generation = nil }
                    guard !patches.isEmpty else { continue }
                    var samples = runtime.vocoder.decode(concatenated(patches, axis: 1), state: &vocoderState)
                    // The original's `stream` returns the vocoder's samples. The gain and the limiter are this package's.
                    if let streamState { samples = streamState.withLevel { $0.apply(to: samples) } ?? samples }
                    return AudioSamples(samples, sampleRate: runtime.sampleRate)
                }
            } catch {
                end()
                throw error
            }
        }

        /// Makes the next run whole: its takes, the choice among them, and the mastering of the chosen take,
        /// unless the plan has no mastering.
        ///
        /// This is `generate` of the original for one text. The takes are a batch of the model,
        /// the vocoder decodes each take in pieces of ``patchesPerDecodedPiece`` patches,
        /// and the scores and the mastering compute on the CPU.
        ///
        /// - Returns: The audio of the run, or `nil` after the last run.
        private func nextWholeRun() throws -> AudioSamples? {
            guard segmentIndex < plan.segments.count else {
                end()
                return nil
            }
            let tokens = try runtime.tokens(
                for: plan.segments[segmentIndex],
                tone: plan.tone,
                readsPauseTags: plan.readsPauseTags
            )
            segmentIndex += 1
            guard let voice = runtime.voices[plan.voice] else {
                throw SpeechSynthesisError.voiceNotFound("Caramel-2 has no voice with the identifier \(plan.voice).")
            }
            // The latent frames of each take, with the shape `[1, frames, featureSize]`.
            var latents: [(frames: MLXArray, stopped: Bool)] = []
            if plan.takes > 1 {
                var takes = try runtime.makeTakes(
                    tokens: tokens,
                    voice: plan.voice,
                    seed: plan.seed,
                    stepCount: plan.steps,
                    count: plan.takes
                )
                try Task.checkCancellation()
                var count = 0
                while !takes.isFinished {
                    runtime.advance(&takes)
                    count += 1
                    afterWholeRunStep?(.patches(count))
                    try Task.checkCancellation()
                }
                latents = zip(takes.patches, takes.stopped).map { (concatenated($0, axis: 1), $1) }
            } else {
                var generation = try runtime.makeGeneration(
                    tokens: tokens,
                    voice: plan.voice,
                    seed: plan.seed,
                    stepCount: plan.steps
                )
                try Task.checkCancellation()
                var patches: [MLXArray] = []
                while let patch = runtime.nextPatch(of: &generation) {
                    patches.append(patch)
                    afterWholeRunStep?(.patches(patches.count))
                    try Task.checkCancellation()
                }
                // The original counts one take as a take that stopped.
                latents = [(concatenated(patches, axis: 1), true)]
            }
            var takes: [CaramelTakeSelector.Take] = []
            // The original decodes a take in one call. A long take then needs gigabytes for one matrix,
            // so each take is decoded in pieces here, and a cancellation ends the run between two pieces.
            let framesPerPiece = Self.patchesPerDecodedPiece * runtime.configuration.patchSize
            for (index, (frames, stopped)) in latents.enumerated() {
                let samples = try runtime.vocoder.decode(frames, framesPerPiece: framesPerPiece) { decoded in
                    afterWholeRunStep?(.decoded(take: index, frames: decoded))
                    try Task.checkCancellation()
                }
                takes.append(
                    CaramelTakeSelector.Take(
                        latents: frames.asType(.float32).asArray(Float.self),
                        featureSize: runtime.configuration.featureSize,
                        samples: samples,
                        stopped: stopped
                    )
                )
            }
            latents = []
            runtime.releaseBuffers()
            let best = CaramelTakeSelector.best(of: takes, reference: voice.vector, sampleRate: runtime.sampleRate)
            guard plan.mastersLoudness else {
                return AudioSamples(takes[best].samples, sampleRate: runtime.sampleRate)
            }
            let mastered = CaramelMastering.master(takes[best].samples, sampleRate: runtime.sampleRate)
            return AudioSamples(mastered.samples, sampleRate: runtime.sampleRate)
        }

        /// Frees the run's state, and lets the next run start.
        private func end() {
            isFinished = true
            let hadState = generation != nil || vocoderState != nil
            generation = nil
            vocoderState = nil
            if isAdmitted {
                isAdmitted = false
                runtime.admission.leave()
            }
            if hadState || segmentIndex > 0 { runtime.releaseBuffers() }
        }
    }
#endif
