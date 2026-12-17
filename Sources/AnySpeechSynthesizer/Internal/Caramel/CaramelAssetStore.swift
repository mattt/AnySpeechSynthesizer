#if MLX
    import CryptoKit
    import Foundation
    import HuggingFace
    import Synchronization

    /// The files of a model on Hugging Face, pinned to a revision, and each to a size and a SHA-256 digest.
    struct CaramelCheckpoint: Sendable, Hashable, Codable {
        /// One file of the checkpoint.
        struct File: Sendable, Hashable, Codable {
            /// The path of the file in the repository.
            var path: String
            /// The size of the file in bytes.
            var size: Int64
            /// The lowercase hexadecimal SHA-256 digest of the file.
            var sha256: String
            /// The name of the file's blob in the Hugging Face cache when it is not the SHA-256 digest.
            ///
            /// The cache names a blob by the ETag of the file: the SHA-256 digest for a file in LFS,
            /// and the Git blob identifier for another file.
            var blob: String?

            /// The name of the file's blob in the Hugging Face cache.
            var blobName: String { blob ?? sha256 }
        }

        /// The Hugging Face repository, as an owner and a name.
        var repository: String
        /// The commit that pins the files.
        var revision: String
        /// The files, in the order in which an installation downloads them.
        var files: [File]

        /// The number of bytes in all the files.
        var size: Int64 { files.reduce(0) { $0 + $1.size } }

        /// Caramel-2 at the revision that the port was checked against.
        ///
        /// The sizes and the digests of the three weight files are those of Hugging Face's LFS records.
        /// The digests of `tokenizer.json` and `config.json` were computed from the files at this revision
        /// on 2026-12-16. Those two files are not in LFS, so their blobs have the names of their Git blobs.
        static let caramel2 = CaramelCheckpoint(
            repository: "naklecha/caramel-2",
            revision: "c9d3330b16626cbbf49339387c67386326aed792",
            files: [
                File(
                    path: Path.configuration,
                    size: 4_171,
                    sha256: "8e1d5c0363d9cc824d7ac4030c7e67234c4a518566d9ad15b9275b634d2b937e",
                    blob: "8903ba49add9fe4118f1141b97dee45fc9b61028"
                ),
                File(
                    path: Path.tokenizer,
                    size: 3_676_772,
                    sha256: "f8984687e4a92a3503d521396d454b7d68e9fdaab2a0288eb3536c7c1aa4bc20",
                    blob: "41a5c2a8dba4058dd1ad73fb898abf5e4f64f0f9"
                ),
                File(
                    path: Path.voices,
                    size: 1_789_343,
                    sha256: "d7d9b56e15e1a2be6a4200cfae415a86f3c91ef6122a85a1a35ff747dd6f76f1"
                ),
                File(
                    path: Path.vocoder,
                    size: 182_957_428,
                    sha256: "ca9f684d651c06ce388a091300afac81675102c10a11b39f4454adc721fe1e73"
                ),
                File(
                    path: Path.model,
                    size: 2_201_743_416,
                    sha256: "8b450164f911c252e4bf3c6814acc4baf7c1c77d9c991fa0c129da07a87ff08a"
                ),
            ]
        )

        /// The paths of the files that the runtime reads.
        enum Path {
            static let configuration = "config.json"
            static let tokenizer = "tokenizer.json"
            static let voices = "voices.safetensors"
            static let vocoder = "vocoder.safetensors"
            static let model = "model.safetensors"
        }
    }

    /// Locates, checks, and installs a checkpoint in the Hugging Face cache.
    ///
    /// The store follows AnySoundIsolator's `InworldAssetStore`, for a checkpoint of several files.
    /// swift-huggingface downloads each file at the pinned revision into the cache,
    /// at `<cache>/models--<owner>--<name>/snapshots/<revision>/<path>`, and the runtime loads the files in place.
    ///
    /// After every file matches its size and its SHA-256 digest,
    /// the store writes one verification marker in its own directory.
    /// The marker records the identity of each file that was hashed:
    /// its device, file number, size, and times of modification and of status change.
    /// A status check then compares the files with the marker and computes no digest,
    /// so it is fast enough to run before each run of the model.
    /// A file that was replaced or edited in place has another identity;
    /// the checkpoint then reads as not installed, and the next installation hashes its files again.
    /// Callers that install the same checkpoint at the same time share one download.
    final class CaramelAssetStore: Sendable {
        /// The local state of a checkpoint.
        enum Status: Sendable, Hashable {
            /// Every file is present and recorded as verified.
            case installed
            /// A file is absent, has the wrong size, or is not verified.
            case missing
        }

        /// The record that an installation writes after the files pass verification.
        struct VerificationMarker: Sendable, Hashable, Codable {
            var checkpoint: CaramelCheckpoint
            /// The directory of the verified files.
            var directory: String
            /// The identity of each file that was hashed, by its path in the repository,
            /// so that a file that is replaced or edited in place reads as unverified.
            var identities: [String: FileIdentity]
        }

        /// What the file system records about one state of a file's contents.
        ///
        /// A write to the file changes its times, and a new file has another number.
        /// The time of status change cannot be set back, as the time of modification can.
        struct FileIdentity: Sendable, Hashable, Codable {
            var device: Int64
            var number: UInt64
            var size: Int64
            /// The time of the last modification, in nanoseconds.
            var modified: Int64
            /// The time of the last status change, in nanoseconds.
            var changed: Int64

            init(_ info: stat) {
                device = Int64(info.st_dev)
                number = UInt64(info.st_ino)
                size = Int64(info.st_size)
                modified = Int64(info.st_mtimespec.tv_sec) * 1_000_000_000 + Int64(info.st_mtimespec.tv_nsec)
                changed = Int64(info.st_ctimespec.tv_sec) * 1_000_000_000 + Int64(info.st_ctimespec.tv_nsec)
            }
        }

        private final class Installation: Sendable {
            let work = SharedWork<URL>()
            let progress: Progress
            init(byteCount: Int64) { progress = Progress(totalUnitCount: byteCount) }
        }

        /// The store that every model uses, so that every caller in a process shares downloads.
        static let shared = CaramelAssetStore()

        /// Returns the cache directory for model files.
        ///
        /// `HF_HUB_CACHE` and `HF_HOME` keep their usual meaning.
        /// A Mac app outside the sandbox shares `~/.cache/huggingface/hub` with other tools.
        /// A sandboxed app uses `Application Support/AnySpeechSynthesizer/HuggingFace/hub` in its container,
        /// because the system can purge `Library/Caches` when storage is low.
        /// The store excludes that directory from backups when it installs a file.
        static func defaultCacheDirectory(
            environment: [String: String] = ProcessInfo.processInfo.environment,
            applicationSupport: URL = .applicationSupportDirectory,
            home: URL = URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
        ) -> URL {
            if let hubCache = environment["HF_HUB_CACHE"] {
                return URL(fileURLWithPath: NSString(string: hubCache).expandingTildeInPath)
            }
            if let hfHome = environment["HF_HOME"] {
                return URL(fileURLWithPath: NSString(string: hfHome).expandingTildeInPath).appending(path: "hub")
            }
            #if os(macOS)
                if environment["APP_SANDBOX_CONTAINER_ID"] == nil {
                    return home.appending(path: ".cache/huggingface/hub", directoryHint: .isDirectory)
                }
            #endif
            return packageCacheDirectory(applicationSupport: applicationSupport)
        }

        /// The cache directory that the package owns, for sandboxed apps.
        static func packageCacheDirectory(applicationSupport: URL = .applicationSupportDirectory) -> URL {
            applicationSupport.appending(path: "AnySpeechSynthesizer/HuggingFace/hub", directoryHint: .isDirectory)
        }

        /// `Application Support/AnySpeechSynthesizer/Verified`, in the app's container when the app is sandboxed.
        static var defaultMarkerDirectory: URL {
            URL.applicationSupportDirectory
                .appending(path: "AnySpeechSynthesizer/Verified", directoryHint: .isDirectory)
        }

        let cache: HubCache
        let markerDirectory: URL
        private let client: HubClient
        private let installations = Mutex<[String: Installation]>([:])
        /// Runs verification, which blocks its thread.
        let files = BlockingFileWork(label: "AnySpeechSynthesizer.CaramelAssetStore")

        /// Creates a store without file system or network access.
        ///
        /// The client sends no access token, because the checkpoint is public.
        ///
        /// - Parameters:
        ///   - cacheDirectory: The Hugging Face cache that holds model files.
        ///   - markerDirectory: The directory for verification markers.
        ///   - session: The session for downloads. Tests add `URLProtocol` stubs.
        ///   - host: The Hub server.
        init(
            cacheDirectory: URL = defaultCacheDirectory(),
            markerDirectory: URL = defaultMarkerDirectory,
            session: URLSession = URLSession(configuration: .default),
            host: URL = HubClient.defaultHost
        ) {
            let cache = HubCache(cacheDirectory: cacheDirectory)
            self.cache = cache
            self.markerDirectory = markerDirectory.standardizedFileURL
            client = HubClient(session: session, host: host, tokenProvider: .none, cache: cache)
        }

        /// The directory of a checkpoint's files in the cache, whether or not the files are there.
        func directory(for checkpoint: CaramelCheckpoint) -> URL {
            cache.snapshotsDirectory(repo: Self.repo(checkpoint), kind: .model)
                .appending(path: checkpoint.revision, directoryHint: .isDirectory)
        }

        /// The location of one file of a checkpoint in the cache, whether or not the file is there.
        func fileURL(for file: CaramelCheckpoint.File, of checkpoint: CaramelCheckpoint) -> URL {
            directory(for: checkpoint).appending(path: file.path)
        }

        /// The verification marker of a checkpoint in this store's cache.
        ///
        /// The name includes a digest of the checkpoint and of the directory of its files,
        /// so different checkpoints, and caches in different directories, never share a marker.
        func markerURL(for checkpoint: CaramelCheckpoint) -> URL {
            var subject = "\(checkpoint.repository)\n\(checkpoint.revision)\n"
            for file in checkpoint.files {
                subject += "\(file.path)\n\(file.size)\n\(file.sha256)\n"
            }
            subject += directory(for: checkpoint).standardizedFileURL.path
            let digest = SHA256.hash(data: Data(subject.utf8)).prefix(8).map { String(format: "%02x", $0) }.joined()
            let name = checkpoint.repository.replacing("/", with: "--")
            return markerDirectory.appending(path: "\(name)--\(checkpoint.revision)--\(digest).json")
        }

        /// Checks the verification marker against the size and the identity of each file,
        /// without network access and without computing a digest.
        func status(of checkpoint: CaramelCheckpoint) -> Status {
            verifiedIdentities(of: checkpoint) == nil ? .missing : .installed
        }

        /// The identities of a checkpoint's files as they were verified, by their paths,
        /// or `nil` when a file is absent, has the wrong size, or is not the file that was verified.
        ///
        /// The runtime loads the files with these identities, and refuses a file that has another.
        func verifiedIdentities(of checkpoint: CaramelCheckpoint) -> [String: FileIdentity]? {
            guard let data = try? Data(contentsOf: markerURL(for: checkpoint)),
                let marker = try? JSONDecoder().decode(VerificationMarker.self, from: data),
                marker.checkpoint == checkpoint,
                marker.directory == directory(for: checkpoint).standardizedFileURL.path
            else { return nil }
            var identities: [String: FileIdentity] = [:]
            for file in checkpoint.files {
                guard let identity = Self.fileIdentity(fileURL(for: file, of: checkpoint)),
                    identity.size == file.size, identity == marker.identities[file.path]
                else { return nil }
                identities[file.path] = identity
            }
            return identities
        }

        /// Whether an installation of the checkpoint is running in this store.
        func isInstalling(_ checkpoint: CaramelCheckpoint) -> Bool {
            installations.withLock { $0[key(for: checkpoint)]?.work.isRunning == true }
        }

        /// The byte progress of the checkpoint's current or most recent installation.
        func progress(for checkpoint: CaramelCheckpoint) -> Progress {
            installation(for: checkpoint).progress
        }

        /// Downloads the files that are not in the cache, verifies every file, and records them as verified.
        ///
        /// A checkpoint that is already installed returns without network access or digest computation.
        /// A file that another tool put in the cache is verified and not downloaded again.
        /// A file that fails verification is removed, so that a later installation downloads it again.
        ///
        /// - Returns: The directory of the files in the cache.
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/assetVerificationFailed``,
        ///   a download error, a file system error, or `CancellationError`.
        @discardableResult
        func install(_ checkpoint: CaramelCheckpoint) async throws -> URL {
            let installation = installation(for: checkpoint)
            return try await installation.work.value { [self] in
                let directory = directory(for: checkpoint)
                let progress = installation.progress
                if status(of: checkpoint) == .installed {
                    progress.completedUnitCount = checkpoint.size
                    return directory
                }
                excludePackageCacheFromBackup()
                try? FileManager.default.removeItem(at: markerURL(for: checkpoint))
                progress.completedUnitCount = 0
                var completed: Int64 = 0
                for file in checkpoint.files {
                    // swift-huggingface needs a progress object of its own for each download.
                    let part = Progress(totalUnitCount: file.size)
                    let base = completed
                    let observation = part.observe(\.completedUnitCount) { part, _ in
                        progress.completedUnitCount = base + min(part.completedUnitCount, file.size)
                    }
                    defer { observation.invalidate() }
                    do {
                        // A file in the cache at the pinned revision returns without a request.
                        _ = try await client.downloadFile(
                            at: file.path,
                            from: Self.repo(checkpoint),
                            revision: checkpoint.revision,
                            progress: part
                        )
                    } catch let error as URLError where error.code == .cancelled && Task.isCancelled {
                        throw CancellationError()
                    }
                    try Task.checkCancellation()
                    completed += file.size
                    progress.completedUnitCount = completed
                }
                try await verifyAndRecord(checkpoint)
                progress.completedUnitCount = checkpoint.size
                return directory
            }
        }

        /// Verifies the files in the cache and writes their verification marker, on the store's file queue.
        ///
        /// The digests read every byte of the files, which takes seconds for the 2.2 GB of the weights,
        /// so the work runs on a dispatch queue and not on the caller's actor or Swift's cooperative pool.
        /// It runs in the caller's task and checks for cancellation before each block.
        ///
        /// - Parameters:
        ///   - checkpoint: The checkpoint whose files are in the cache.
        ///   - beforeRecording: Runs after the digests and before the record. Tests replace it.
        /// - Throws: A ``SpeechSynthesisError`` of the kind ``SpeechSynthesisError/Kind/assetVerificationFailed``,
        ///   a file system error, or `CancellationError`.
        func verifyAndRecord(
            _ checkpoint: CaramelCheckpoint,
            beforeRecording: @Sendable () throws -> Void = {}
        ) async throws {
            try await files.run { [self] in
                // Verify the pinned locations, not the returned ones,
                // so that a response for another commit cannot satisfy the checkpoint.
                var identities: [String: FileIdentity] = [:]
                for file in checkpoint.files {
                    identities[file.path] = try verify(file, of: checkpoint)
                }
                try beforeRecording()
                // The digest of the last file ends seconds after the digest of the first.
                // A file that was replaced in that time is not the file that was hashed.
                for file in checkpoint.files
                where Self.fileIdentity(fileURL(for: file, of: checkpoint)) != identities[file.path] {
                    throw SpeechSynthesisError.assetVerificationFailed(
                        "The model file \(file.path) changed while the files were verified."
                    )
                }
                try FileManager.default.createDirectory(at: markerDirectory, withIntermediateDirectories: true)
                let record = VerificationMarker(
                    checkpoint: checkpoint,
                    directory: directory(for: checkpoint).standardizedFileURL.path,
                    identities: identities
                )
                try JSONEncoder().encode(record).write(to: markerURL(for: checkpoint), options: .atomic)
            }
        }

        /// Checks the size and the SHA-256 digest of one file in the cache,
        /// and removes the file's entry when either is wrong.
        ///
        /// The identity comes from the open file that is hashed, before and after the digest,
        /// and the location must still name that file afterward.
        /// A file that changes during the check is not recorded as verified.
        ///
        /// - Returns: The identity of the file that was hashed.
        private func verify(_ file: CaramelCheckpoint.File, of checkpoint: CaramelCheckpoint) throws -> FileIdentity {
            let location = fileURL(for: file, of: checkpoint)
            guard Self.fileIdentity(location) != nil, let reader = try? FileHandle(forReadingFrom: location),
                let identity = Self.fileIdentity(descriptor: reader.fileDescriptor)
            else {
                throw SpeechSynthesisError.assetVerificationFailed(
                    "The model file \(file.path) is not in the cache at the pinned revision."
                )
            }
            defer { try? reader.close() }
            func reject(_ reason: String) -> SpeechSynthesisError {
                discard(file, with: identity, of: checkpoint)
                return .assetVerificationFailed("The model file \(file.path) failed verification: \(reason)")
            }
            guard identity.size == file.size else {
                throw reject("expected \(file.size) bytes, received \(identity.size) bytes.")
            }
            let digest = try Self.sha256(of: reader)
            guard Self.fileIdentity(descriptor: reader.fileDescriptor) == identity,
                Self.fileIdentity(location) == identity
            else {
                throw SpeechSynthesisError.assetVerificationFailed(
                    "The model file \(file.path) changed while it was verified."
                )
            }
            guard digest == file.sha256 else {
                throw reject("expected SHA-256 \(file.sha256), received \(digest).")
            }
            return identity
        }

        /// Removes the entry of a file that failed verification from the snapshot.
        ///
        /// The cache is shared: other snapshots and other tools link to its blobs.
        /// A broken entry can link to the blob of another file, which is good where it belongs.
        /// So the blob is removed only when it is this file's own blob, by its name in the cache,
        /// and it is the file that failed. A later installation then downloads it again.
        /// A blob with another name stays, and the installation makes a new entry for the file.
        ///
        /// - Parameters:
        ///   - file: The file of the checkpoint.
        ///   - identity: The identity of the file that failed verification.
        private func discard(
            _ file: CaramelCheckpoint.File,
            with identity: FileIdentity,
            of checkpoint: CaramelCheckpoint
        ) {
            let entry = fileURL(for: file, of: checkpoint)
            let target = entry.resolvingSymlinksInPath()
            let blobs = cache.blobsDirectory(repo: Self.repo(checkpoint), kind: .model).resolvingSymlinksInPath()
            if target.deletingLastPathComponent().path == blobs.path, target.lastPathComponent == file.blobName,
                Self.fileIdentity(target) == identity
            {
                try? FileManager.default.removeItem(at: target)
            }
            try? FileManager.default.removeItem(at: entry)
        }

        /// Keeps the files in the package's own cache out of device backups.
        /// The store leaves a shared cache, which other tools manage, as it is.
        private func excludePackageCacheFromBackup() {
            var directory = Self.packageCacheDirectory()
            guard cache.cacheDirectory.standardizedFileURL == directory.standardizedFileURL else { return }
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try? directory.setResourceValues(values)
        }

        private func key(for checkpoint: CaramelCheckpoint) -> String {
            markerURL(for: checkpoint).path
        }

        private func installation(for checkpoint: CaramelCheckpoint) -> Installation {
            installations.withLock { installations in
                let key = key(for: checkpoint)
                if let existing = installations[key] { return existing }
                let created = Installation(byteCount: checkpoint.size)
                installations[key] = created
                return created
            }
        }

        private static func repo(_ checkpoint: CaramelCheckpoint) -> Repo.ID {
            Repo.ID(rawValue: checkpoint.repository) ?? Repo.ID(namespace: "", name: checkpoint.repository)
        }

        /// The identity of the regular file at a location, following symbolic links.
        static func fileIdentity(_ url: URL) -> FileIdentity? {
            var info = stat()
            guard stat(url.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
            return FileIdentity(info)
        }

        /// The identity of an open regular file.
        static func fileIdentity(descriptor: Int32) -> FileIdentity? {
            var info = stat()
            guard fstat(descriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
            return FileIdentity(info)
        }

        /// The lowercase hexadecimal SHA-256 digest of a file's contents.
        static func sha256(of url: URL) throws -> String {
            let reader = try FileHandle(forReadingFrom: url)
            defer { try? reader.close() }
            return try sha256(of: reader)
        }

        /// The lowercase hexadecimal SHA-256 digest of an open file, from its current position to its end.
        static func sha256(of reader: FileHandle) throws -> String {
            var hasher = SHA256()
            // Each read returns an autoreleased buffer.
            // A pool for each block keeps the memory of the whole file from staying resident.
            while try autoreleasepool(invoking: {
                try Task.checkCancellation()
                guard let block = try reader.read(upToCount: 1 << 20), !block.isEmpty else { return false }
                hasher.update(data: block)
                return true
            }) {}
            return hasher.finalize().map { String(format: "%02x", $0) }.joined()
        }
    }

    /// Runs file work that blocks its thread on a serial dispatch queue.
    ///
    /// The actor's executor is the queue, so the work holds neither the caller's actor
    /// nor a thread of Swift's cooperative pool.
    /// The work runs in the caller's task, so it sees the task's cancellation,
    /// and no continuation is left waiting when the task is cancelled.
    actor BlockingFileWork {
        /// The queue that runs the work. Tests suspend it.
        nonisolated let queue: DispatchSerialQueue

        nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

        init(label: String) {
            queue = DispatchSerialQueue(label: label)
        }

        func run<T: Sendable>(_ work: @Sendable () throws -> T) throws -> T {
            try work()
        }
    }

    /// A progress object for one caller that follows the progress of a shared installation.
    ///
    /// Each caller has its own object because a `Progress` can have only one parent,
    /// and a caller can add an installation's progress to its own.
    final class MirroredProgress: Sendable {
        let progress: Progress
        private let observation: Mutex<NSKeyValueObservation?>

        init(following source: Progress) {
            let progress = Progress(totalUnitCount: source.totalUnitCount)
            self.progress = progress
            // The first call is at registration, so no change falls between a read of the count and the observation.
            observation = Mutex(
                source.observe(\.completedUnitCount, options: [.initial]) { source, _ in
                    progress.completedUnitCount = source.completedUnitCount
                }
            )
        }

        deinit {
            observation.withLock { $0?.invalidate() }
        }
    }
#endif
