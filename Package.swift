// swift-tools-version: 6.3

import PackageDescription

let package = Package(
    name: "AnySpeechSynthesizer",
    platforms: [.macOS(.v26), .iOS(.v26)],
    products: [
        .library(name: "AnySpeechSynthesizer", targets: ["AnySpeechSynthesizer"]),
        .executable(name: "speak", targets: ["speak"]),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.8.2")
    ],
    targets: [
        .target(name: "AnySpeechSynthesizer"),
        .executableTarget(
            name: "speak",
            dependencies: [
                "AnySpeechSynthesizer",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "Sources/CLI"
        ),
        .testTarget(name: "AnySpeechSynthesizerTests", dependencies: ["AnySpeechSynthesizer"]),
        .testTarget(name: "SpeakTests", dependencies: ["speak"]),
    ],
    swiftLanguageModes: [.v6]
)
