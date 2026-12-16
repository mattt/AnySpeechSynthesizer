import AVFoundation

/// Creates audio files for writing.
enum AudioFile {
    /// The path extensions of the file types that the synthesizer writes.
    static let writableExtensions: Set<String> = ["wav", "caf", "m4a"]

    /// Checks a destination before any work is done,
    /// and returns the location that the output replaces.
    ///
    /// The location has its symbolic links resolved,
    /// so output through a link replaces the file that the link names and keeps the link.
    static func destination(_ url: URL) throws -> URL {
        guard url.isFileURL, writableExtensions.contains(url.pathExtension.lowercased()) else {
            throw SpeechSynthesisError.unsupportedConfiguration(
                "\(url.lastPathComponent) must have the extension wav, caf, or m4a."
            )
        }
        let location = url.resolvingSymlinksInPath().standardizedFileURL
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: location.path, isDirectory: &isDirectory), isDirectory.boolValue {
            throw SpeechSynthesisError.unsupportedConfiguration("\(url.lastPathComponent) is a directory.")
        }
        return location
    }

    /// Creates a file whose type comes from the path extension of its location.
    ///
    /// WAV and CAF files hold Float32 samples, so they hold the synthesizer's output exactly.
    /// An M4A file holds AAC, which is smaller and not exact.
    static func create(_ url: URL, format: AVAudioFormat) throws -> AVAudioFile {
        var settings: [String: Any] = [
            AVSampleRateKey: format.sampleRate,
            AVNumberOfChannelsKey: Int(format.channelCount),
        ]
        switch url.pathExtension.lowercased() {
        case "wav", "caf":
            settings[AVFormatIDKey] = kAudioFormatLinearPCM
            settings[AVLinearPCMBitDepthKey] = 32
            settings[AVLinearPCMIsFloatKey] = true
            settings[AVLinearPCMIsBigEndianKey] = false
            settings[AVLinearPCMIsNonInterleaved] = false
        default:
            settings[AVFormatIDKey] = kAudioFormatMPEG4AAC
        }
        do {
            return try AVAudioFile(
                forWriting: url,
                settings: settings,
                commonFormat: .pcmFormatFloat32,
                interleaved: false
            )
        } catch {
            throw SpeechSynthesisError.backendFailure(underlying: error)
        }
    }
}

/// An output file that is written next to its destination and moved there after success.
///
/// Until the move, the destination is not opened or changed,
/// so a failure cannot damage a file that was there before.
/// The type is the one in AnySoundIsolator, with this package's errors.
struct StagedAudioFile {
    /// The location that the finished file replaces.
    let destination: URL
    /// The location of the file while it is written.
    ///
    /// It is in the destination's directory, so the move stays on one volume and is atomic.
    /// It keeps the destination's extension, which selects the file type.
    let temporary: URL
    private let file: AVAudioFile

    init(destination: URL, format: AVAudioFormat) throws {
        self.destination = destination
        let name = ".\(destination.deletingPathExtension().lastPathComponent).\(UUID().uuidString)"
        self.temporary = destination.deletingLastPathComponent()
            .appending(path: name)
            .appendingPathExtension(destination.pathExtension)
        do {
            self.file = try AudioFile.create(temporary, format: format)
        } catch {
            // A failed creation can leave an empty file.
            try? FileManager.default.removeItem(at: temporary)
            throw error
        }
    }

    func write(_ buffer: AVAudioPCMBuffer) throws {
        do {
            try file.write(from: buffer)
        } catch {
            throw SpeechSynthesisError.backendFailure(underlying: error)
        }
    }

    /// Closes the file and moves it to its destination, which replaces a file that is there.
    ///
    /// The file is closed first, so that its header is written.
    func replaceDestination() throws {
        file.close()
        guard rename(temporary.path, destination.path) == 0 else {
            throw SpeechSynthesisError.backendFailure(
                underlying: POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            )
        }
    }

    /// Closes and removes the temporary file. The destination does not change.
    func discard() {
        file.close()
        try? FileManager.default.removeItem(at: temporary)
    }
}
