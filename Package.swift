// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "AnySpeechSynthesizer",
    platforms: [.macOS(.v26), .iOS(.v26)],
    products: [
        .library(name: "AnySpeechSynthesizer", targets: ["AnySpeechSynthesizer"])
    ],
    targets: [
        .target(name: "AnySpeechSynthesizer"),
        .testTarget(name: "AnySpeechSynthesizerTests", dependencies: ["AnySpeechSynthesizer"]),
    ],
    swiftLanguageModes: [.v6]
)
