import AVFoundation
import AnySpeechSynthesizer
import Foundation
import Synchronization

// The code of the README's usage examples, so that the compiler checks them.
// Nothing calls these functions. When you change an example in the README, change it here too.

private protocol ExamplePlayer {
    func scheduleBuffer(_ buffer: AVAudioPCMBuffer) async
}

private func readmeFiles(chapter: String) async throws {
    let synthesizer = SpeechSynthesizer()
    try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"))
    try await synthesizer.synthesize(chapter, to: URL(filePath: "chapter.m4a"))

    let audio = try await synthesizer.synthesize("Hello, world.")
    print(audio.duration, audio.buffer.format.sampleRate)
}

private func readmeStream(synthesizer: SpeechSynthesizer, chapter: String, player: any ExamplePlayer) async throws {
    for try await audio in synthesizer.streamSynthesis(of: chapter) {
        await player.scheduleBuffer(audio.buffer)
    }
}

private func readmePlayback(synthesizer: SpeechSynthesizer) async throws {
    try await synthesizer.speak("The build finished.")
}

private func readmeVoices(synthesizer: SpeechSynthesizer) async throws {
    let voices = try await synthesizer.voices()
    let british = voices.first { voice in
        voice.languages.contains(Locale.Language(identifier: "en-GB")) && !voice.traits.contains(.novelty)
    }
    try await synthesizer.speak("Mind the gap.", voice: british)

    let samantha = SpeechSynthesizer.Voice(id: "com.apple.voice.compact.en-US.Samantha")
    try await synthesizer.speak("Hello.", voice: samantha)
}

private func readmeOptions(synthesizer: SpeechSynthesizer, chapter: String) async throws {
    let options = SynthesisOptions(rate: 1.25, volume: 0.8, sampleRate: 48_000)
    try await synthesizer.synthesize(chapter, to: URL(filePath: "chapter.wav"), options: options)
}

private func readmeCustomOptions() {
    var options = SynthesisOptions()
    options[custom: SystemSpeechSynthesisModel.self] = .init(pitchMultiplier: 1.5)
    _ = options
}

private func readmeMarkup(synthesizer: SpeechSynthesizer) async throws {
    try await synthesizer.speak(.ssml("<speak>One <break time=\"500ms\"/> two.</speak>"))
}

private func readmeModel() async throws {
    let synthesizer = SpeechSynthesizer(model: SystemSpeechSynthesisModel())
    guard synthesizer.isAvailable else { return }
    if let request = try await synthesizer.assetInstallationRequest() {
        try await request.downloadAndInstall()
    }
}

private func readmeErrors(synthesizer: SpeechSynthesizer, text: String, voice: SpeechSynthesizer.Voice) async throws {
    do {
        try await synthesizer.speak(text, voice: voice)
    } catch let error as SpeechSynthesisError where error.kind == .voiceNotFound {
        print("Choose another voice: \(error.message)")
    }
}

private func readmeSystemVoice() {
    let voice = SpeechSynthesizer.Voice(AVSpeechSynthesisVoice(language: "en-GB")!)
    let systemVoice = AVSpeechSynthesisVoice(identifier: voice.id)
    _ = systemVoice
}

private struct ToneModel: SpeechSynthesisModel {
    var availability: Availability<Never> { .available }

    func voices() async throws -> [SpeechSynthesizer.Voice] {
        [SpeechSynthesizer.Voice(id: "a4", name: "A4")]
    }

    func makeExecutor(for request: SpeechSynthesisRequest) async throws -> any SpeechSynthesisExecutor {
        ToneExecutor()
    }
}

private final class ToneExecutor: SpeechSynthesisExecutor {
    private let remaining = Mutex(10)

    func next() async throws -> AudioSamples? {
        let isDone = remaining.withLock { count in
            count -= 1
            return count < 0
        }
        guard !isDone else { return nil }
        let samples = (0 ..< 2_400).map { frame in
            Float(0.25 * sin(2 * Double.pi * 440 * Double(frame) / 24_000))
        }
        return AudioSamples(samples, sampleRate: 24_000)
    }
}

private func readmeCustomModel() {
    let synthesizer = SpeechSynthesizer(model: ToneModel())
    _ = synthesizer
}
