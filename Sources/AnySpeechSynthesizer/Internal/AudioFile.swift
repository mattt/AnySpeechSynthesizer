import AVFoundation

/// Checks destinations and creates audio files for writing.
enum AudioFile {
    /// The path extensions of the file types that the synthesizer writes.
    static let writableExtensions: Set<String> = ["wav", "caf", "m4a"]

    /// The sample rates that `AVAudioFile` writes, in hertz.
    ///
    /// It limits another rate to this range and reports no error, so the file would play at a wrong speed.
    static let writableSampleRates = 8_000.0 ... 192_000.0

    /// Checks the sample rate that a caller asks for, before any work is done.
    ///
    /// An M4A file has fewer rates, and the encoder reports the others at the first write.
    static func checkSampleRate(_ sampleRate: Double) throws {
        guard writableSampleRates.contains(sampleRate) else {
            throw SpeechSynthesisError.unsupportedConfiguration(
                "The sample rate of a file must be from \(Int(writableSampleRates.lowerBound)) "
                    + "through \(Int(writableSampleRates.upperBound)) Hz; it is \(sampleRate)."
            )
        }
    }

    /// Checks a destination before any work is done,
    /// and returns the location that the output replaces.
    ///
    /// The location has its symbolic links resolved,
    /// so output through a link replaces the file that the link names and keeps the link.
    /// The link and the file that it names must have the same extension,
    /// because the extension that the caller wrote selects the file type.
    static func destination(_ url: URL) throws -> URL {
        let fileExtension = url.pathExtension.lowercased()
        guard url.isFileURL, writableExtensions.contains(fileExtension) else {
            throw SpeechSynthesisError.unsupportedConfiguration(
                "\(url.lastPathComponent) must have the extension wav, caf, or m4a."
            )
        }
        let location = url.resolvingSymlinksInPath().standardizedFileURL
        guard location.pathExtension.lowercased() == fileExtension else {
            throw SpeechSynthesisError.unsupportedConfiguration(
                "\(url.lastPathComponent) is a link to \(location.lastPathComponent), which has another extension."
            )
        }
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: location.path, isDirectory: &isDirectory), isDirectory.boolValue {
            throw SpeechSynthesisError.unsupportedConfiguration("\(url.lastPathComponent) is a directory.")
        }
        return location
    }

    /// Creates a file whose type comes from the path extension of its location.
    ///
    /// A WAV file holds 16-bit integers, which is the usual form of a WAV file of speech
    /// and the form that most programs read. `AVAudioFile` converts the samples and limits them to full scale.
    /// A CAF file holds Float32 samples, so it holds the synthesizer's output exactly.
    /// An M4A file holds AAC, which is smaller and not exact.
    ///
    /// - Throws: The error of `AVAudioFile`, unchanged, or a ``SpeechSynthesisError`` of the kind
    ///   ``SpeechSynthesisError/Kind/unsupportedConfiguration`` when the file cannot have the format's sample rate.
    static func create(_ url: URL, format: AVAudioFormat) throws -> AVAudioFile {
        var settings: [String: Any] = [
            AVSampleRateKey: format.sampleRate,
            AVNumberOfChannelsKey: Int(format.channelCount),
        ]
        switch url.pathExtension.lowercased() {
        case "wav":
            settings[AVFormatIDKey] = kAudioFormatLinearPCM
            settings[AVLinearPCMBitDepthKey] = 16
            settings[AVLinearPCMIsFloatKey] = false
            settings[AVLinearPCMIsBigEndianKey] = false
            settings[AVLinearPCMIsNonInterleaved] = false
        case "caf":
            settings[AVFormatIDKey] = kAudioFormatLinearPCM
            settings[AVLinearPCMBitDepthKey] = 32
            settings[AVLinearPCMIsFloatKey] = true
            settings[AVLinearPCMIsBigEndianKey] = false
            settings[AVLinearPCMIsNonInterleaved] = false
        default:
            settings[AVFormatIDKey] = kAudioFormatMPEG4AAC
        }
        let file = try AVAudioFile(
            forWriting: url,
            settings: settings,
            commonFormat: .pcmFormatFloat32,
            interleaved: false
        )
        // The rate can be a model's own, which no earlier check has seen.
        guard file.processingFormat.sampleRate == format.sampleRate else {
            throw SpeechSynthesisError.unsupportedConfiguration(
                "The file cannot have the sample rate \(format.sampleRate) Hz; "
                    + "the nearest rate is \(file.processingFormat.sampleRate) Hz."
            )
        }
        return file
    }
}

/// An output file that is written next to its destination and moved there after success.
///
/// The initializer reserves the temporary file, which is empty until the first write.
/// The reservation shows, before a model does any work,
/// that the destination's directory exists and can be written to.
/// Until the move, the destination is not opened or changed,
/// so a failure cannot damage a file that was there before.
///
/// Errors from the file system and from `AVAudioFile` arrive unchanged.
struct StagedAudioFile {
    /// The location that the finished file replaces.
    let destination: URL
    /// The location of the file while it is written.
    ///
    /// It is in the destination's directory, so the move stays on one volume and is atomic.
    /// It keeps the destination's extension, which selects the file type.
    let temporary: URL
    private var file: AVAudioFile?

    /// Reserves an empty temporary file next to the destination.
    ///
    /// - Throws: The error of the file system, such as a `CocoaError` for a directory that does not exist.
    init(destination: URL) throws {
        self.destination = destination
        let name = ".\(destination.deletingPathExtension().lastPathComponent).\(UUID().uuidString)"
        self.temporary = destination.deletingLastPathComponent()
            .appending(path: name)
            .appendingPathExtension(destination.pathExtension)
        try Data().write(to: temporary, options: .withoutOverwriting)
    }

    /// Writes a buffer. The first write gives the file its format.
    mutating func write(_ buffer: AVAudioPCMBuffer) throws {
        if file == nil {
            file = try AudioFile.create(temporary, format: buffer.format)
        }
        try file?.write(from: buffer)
    }

    /// Closes the file and moves it to its destination, which replaces a file that is there.
    ///
    /// The file is closed first, so that its header is written.
    /// The method checks for cancellation after the close, which can take time for a large file.
    /// This is the last check: a cancellation after it does not prevent the move.
    ///
    /// - Throws: `CancellationError` when the task is cancelled before the move,
    ///   or a `POSIXError` when the move fails.
    func replaceDestination() throws {
        file?.close()
        try Task.checkCancellation()
        guard rename(temporary.path, destination.path) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }

    /// Closes and removes the temporary file. The destination does not change.
    func discard() {
        file?.close()
        try? FileManager.default.removeItem(at: temporary)
    }
}
