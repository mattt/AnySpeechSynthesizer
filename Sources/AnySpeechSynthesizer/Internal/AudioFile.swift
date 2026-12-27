import AVFoundation

/// Checks destinations and creates audio files for writing.
enum AudioFile {
    /// The path extensions of the file types that the synthesizer writes.
    static let writableExtensions: Set<String> = ["wav", "caf", "m4a"]

    /// The sample rates that `AVAudioFile` writes, in hertz.
    ///
    /// It limits another rate to this range and reports no error, so the file would play at a wrong speed.
    static let writableSampleRates = 8_000.0 ... 192_000.0

    /// The sample rates of an M4A file, in hertz, which are those of the system's AAC encoder.
    ///
    /// `kAudioFormatProperty_AvailableEncodeSampleRates` gives these rates on macOS 27.
    /// With another rate, `AVAudioFile` writes a nearby one of these, or fails at the first write
    /// with an error that does not name the rate.
    static let aacSampleRates: [Double] = [8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000]

    /// Checks that a file can have a sample rate. The path extension of its location selects the file type.
    static func checkSampleRate(_ sampleRate: Double, for url: URL) throws {
        if url.pathExtension.lowercased() == "m4a" {
            guard aacSampleRates.contains(sampleRate) else {
                let rates = aacSampleRates.map { String(Int($0)) }.joined(separator: ", ")
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The sample rate of an m4a file must be one of \(rates) Hz; it is \(sampleRate)."
                )
            }
            return
        }
        guard writableSampleRates.contains(sampleRate) else {
            throw SpeechSynthesisError.unsupportedConfiguration(
                "The sample rate of a file must be from \(Int(writableSampleRates.lowerBound)) "
                    + "through \(Int(writableSampleRates.upperBound)) Hz; it is \(sampleRate)."
            )
        }
        // The header of a WAV file holds an integer, and `AVAudioFile` drops the fraction with no error.
        guard url.pathExtension.lowercased() != "wav" || sampleRate == sampleRate.rounded() else {
            throw SpeechSynthesisError.unsupportedConfiguration(
                "The sample rate of a wav file must be a whole number of hertz; it is \(sampleRate)."
            )
        }
    }

    /// Checks a destination before any work is done,
    /// and returns the location that the output replaces.
    ///
    /// The location has its symbolic links resolved,
    /// so output through a link replaces the file that the link names and keeps the link.
    /// If that file does not exist, the output creates it.
    /// The link and the file that it names must have the same extension,
    /// because the extension that the caller wrote selects the file type.
    static func destination(_ url: URL) throws -> URL {
        let fileExtension = url.pathExtension.lowercased()
        guard url.isFileURL, writableExtensions.contains(fileExtension) else {
            throw SpeechSynthesisError.unsupportedConfiguration(
                "\(url.lastPathComponent) must have the extension wav, caf, or m4a."
            )
        }
        let location = try resolvingLinks(in: url)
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

    /// Follows the symbolic links in a location, also when the file at the end does not exist.
    ///
    /// `resolvingSymlinksInPath()` returns a path unchanged when its last file does not exist,
    /// so the method uses it for the directory and follows the last component itself.
    ///
    /// - Throws: A `POSIXError` with the code `ELOOP` for more links than the system follows,
    ///   such as two links that name each other.
    private static func resolvingLinks(in url: URL) throws -> URL {
        var location = url
        for _ in 0 ... MAXSYMLINKS {
            let directory = location.deletingLastPathComponent().resolvingSymlinksInPath().standardizedFileURL
            location = directory.appending(path: location.lastPathComponent)
            guard let target = try? FileManager.default.destinationOfSymbolicLink(atPath: location.path) else {
                return location
            }
            // A relative target starts at the directory that holds the link.
            location = target.hasPrefix("/") ? URL(filePath: target) : directory.appending(path: target)
        }
        throw POSIXError(.ELOOP)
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
        // The rate can be a model's own, which no earlier check has seen.
        try checkSampleRate(format.sampleRate, for: url)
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
        // `AVAudioFile` can limit the rate with no error.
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
        // The name does not contain the destination's name, which can have the greatest length that is allowed.
        let name = ".speech.\(UUID().uuidString)"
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
