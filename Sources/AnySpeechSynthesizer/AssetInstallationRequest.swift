import Foundation

/// A request to download and install the assets that a model needs.
///
/// A request is the only place where the package uses the network for a local model.
/// Creating a request does not start a download;
/// call ``downloadAndInstall()`` to start it.
/// The type has the same shape as the `AssetInstallationRequest` types
/// of AnySpeechRecognizer and AnySoundIsolator.
public final class AssetInstallationRequest: NSObject, ProgressReporting, Sendable {
    /// The progress of the installation.
    ///
    /// The total is the size of what the request installs, and not always the size of the download.
    /// For Caramel-2, it is the number of bytes of all the model's files.
    /// A file that is in the cache already counts in full without a transfer,
    /// so the request can download less than the total, or nothing.
    public let progress: Progress

    private let install: @Sendable () async throws -> Void

    /// Creates a request for a model's assets.
    ///
    /// - Parameters:
    ///   - progress: A progress object that the operation updates.
    ///   - downloadAndInstall: The operation to run when the caller asks for the installation.
    public init(progress: Progress, downloadAndInstall: @escaping @Sendable () async throws -> Void) {
        self.progress = progress
        self.install = downloadAndInstall
    }

    /// Downloads and installs the assets.
    ///
    /// - Throws: The error of the operation, which the request does not change,
    ///   or `CancellationError`.
    ///   A `URLError` with the code `cancelled` in a cancelled task becomes `CancellationError`,
    ///   as in AnySpeechRecognizer.
    public func downloadAndInstall() async throws {
        try Task.checkCancellation()
        do {
            try await install()
        } catch let error as URLError where error.code == .cancelled && Task.isCancelled {
            throw CancellationError()
        }
        try Task.checkCancellation()
    }
}
