import AnySpeechSynthesizer
import Foundation

// The first example of the README, with the imports that the README gives and no others.
// Nothing calls this function. When you change the example in the README, change it here too.

private func readmeFirstExample() async throws {
    let synthesizer = SpeechSynthesizer()
    try await synthesizer.synthesize("Hello, world.", to: URL(filePath: "hello.wav"))
}
