import AVFoundation
import AnySpeechSynthesizer
import Foundation
import Synchronization
import Testing

// The code of the README's usage examples, so that the compiler checks them.
// Nothing calls these functions. When you change an example in the README, change it here too.

private func readmeFiles(chapter: String) async throws {
    let synthesizer = SpeechSynthesizer()
    try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"))
    try await synthesizer.synthesize(chapter, to: URL(filePath: "chapter.m4a"))

    let audio = try await synthesizer.synthesize("Hello, world.")
    print(audio.duration, audio.samples.sampleRate)
}

private func readmeStream(
    synthesizer: SpeechSynthesizer,
    chapter: String,
    enqueue: (AVAudioPCMBuffer) -> Void
) async throws {
    for try await audio in synthesizer.streamSynthesis(of: chapter) {
        enqueue(try audio.makeBuffer())
    }
}

private func readmeWordMarkers(synthesizer: SpeechSynthesizer) async throws {
    let text = "One two three."
    let audio = try await synthesizer.synthesize(text)
    for marker in audio.wordMarkers ?? [] {
        guard let range = marker.range(in: text) else { continue }
        let seconds = Double(marker.framePosition) / audio.samples.sampleRate
        print(text[range], seconds)
    }
}

private func readmeTextInPieces(synthesizer: SpeechSynthesizer) async throws {
    let (text, continuation) = AsyncStream.makeStream(of: String.self)
    let speech = Task { try await synthesizer.speak(text) }

    continuation.yield("The answer is for")
    continuation.yield("ty-two. Do you want")
    continuation.yield(" to know why?")
    continuation.finish()
    try await speech.value
}

private func readmeEnqueue(_ buffer: AVAudioPCMBuffer, on player: AVAudioPlayerNode) {
    player.scheduleBuffer(buffer, completionHandler: nil)
}

private func readmePlayback(synthesizer: SpeechSynthesizer) async throws {
    try await synthesizer.speak("The build finished.")
}

private func readmeVoices(synthesizer: SpeechSynthesizer) async throws {
    let voices = try await synthesizer.voices()
    let british = voices.first { voice in
        voice.supports(Locale.Language(identifier: "en-GB")) && !voice.traits.contains(.novelty)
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
    if let request = try await synthesizer.assetInstallationRequest() {
        try await request.downloadAndInstall()
    }
    guard synthesizer.isAvailable else { return }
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
        if let voice = request.voice, voice.id != "a4" {
            throw SpeechSynthesisError.voiceNotFound("The model has no voice with the identifier \(voice.id).")
        }
        return ToneExecutor()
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

@Suite struct ReadmeExampleTests {
    @Test func theToneModelSpeaksAndRefusesAVoiceThatItDoesNotHave() async throws {
        let synthesizer = SpeechSynthesizer(model: ToneModel())
        let audio = try await synthesizer.synthesize("Hello.")
        #expect(audio.samples.frameCount == 24_000)
        #expect(try await synthesizer.synthesize("Hello.", voice: .init(id: "a4")).samples == audio.samples)
        do {
            _ = try await synthesizer.synthesize("Hello.", voice: .init(id: "c5"))
            Issue.record("No error was thrown.")
        } catch let error as SpeechSynthesisError {
            #expect(error.kind == .voiceNotFound)
        }
    }
}

#if MLX
    private func readmeCaramel() async throws {
        let synthesizer = SpeechSynthesizer(model: CaramelSpeechSynthesisModel())
        if let request = try await synthesizer.assetInstallationRequest() {
            print("Installing \(request.progress.totalUnitCount) bytes")
            try await request.downloadAndInstall()
        }
        try await synthesizer.speak("Hey, um... I'm Caramel. This is actually my voice.")
    }

    private func readmeCaramelTone(synthesizer: SpeechSynthesizer) async throws {
        var options = SynthesisOptions()
        options[custom: CaramelSpeechSynthesisModel.self] = .init(tone: .happy)
        try await synthesizer.speak("I can't believe you remembered.", options: options)
    }

    private func readmeCaramelTakes(synthesizer: SpeechSynthesizer) async throws {
        var options = SynthesisOptions()
        options[custom: CaramelSpeechSynthesisModel.self] = .init(takes: 2)
        try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"), options: options)
        options[custom: CaramelSpeechSynthesisModel.self] = .init(mastersLoudness: false)
    }

    private func readmeCaramelPauses(synthesizer: SpeechSynthesizer) async throws {
        try await synthesizer.speak(.caramel("I did. <p:500> I still can't believe it."))
    }

    private func readmeCaramelControlTokens(synthesizer: SpeechSynthesizer, reply: String) async throws {
        let text = CaramelSpeechSynthesisModel.removingControlTokens(from: reply)
        try await synthesizer.speak(SpeechText(text))
    }
#endif

#if ZONOS3
    private func readmeZonos3() async throws {
        let synthesizer = SpeechSynthesizer(model: Zonos3SpeechSynthesisModel())
        var options = SynthesisOptions()
        options[custom: Zonos3SpeechSynthesisModel.self] = .init(
            instructions: "Amused, whispering a secret at first, then laughing out loud.",
            seed: 11
        )
        let text =
            "[soft, exasperated sigh] [whispering conspiratorially] The kettle has opinions again... "
            + "[bursts out laughing] [louder, still laughing] and this time, "
            + "[incredulous emphasis] the neighbors can hear them!"
        try await synthesizer.synthesize(text, to: URL(filePath: "kettle.wav"), options: options)
    }
#endif
