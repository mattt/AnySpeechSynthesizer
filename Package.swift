// swift-tools-version: 6.3

import PackageDescription

let package = Package(
    name: "AnySpeechSynthesizer",
    platforms: [.macOS(.v26), .iOS(.v26)],
    products: [
        .library(name: "AnySpeechSynthesizer", targets: ["AnySpeechSynthesizer"]),
        .executable(name: "speak", targets: ["speak"]),
    ],
    traits: [
        .trait(
            name: "MLX",
            description: "Adds CaramelSpeechSynthesisModel, which runs Caramel-2 with MLX."
        ),
        .trait(
            name: "ZONOS3",
            description: "Adds Zonos3SpeechSynthesisModel, which streams ZONOS3-Small speech from a local server."
        ),
        .default(enabledTraits: []),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.8.2"),
        // The MLX trait is the only user of these two packages.
        // The range of MLX Swift is AnySoundIsolator's, so that one app can use both packages.
        // It starts at 0.31.4, the version that AnyDecisionModel's MLX trait resolves through MLX Swift LM.
        // SwiftPM compiles MLX's Metal shaders from MLX Swift 0.31.6, which needs Swift 6.3.
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.31.4" ..< "0.34.0"),
        .package(url: "https://github.com/huggingface/swift-huggingface", from: "1.0.1"),
    ],
    targets: [
        .target(
            name: "AnySpeechSynthesizer",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift", condition: .when(traits: ["MLX"])),
                .product(name: "HuggingFace", package: "swift-huggingface", condition: .when(traits: ["MLX"])),
            ]
        ),
        .executableTarget(
            name: "speak",
            dependencies: [
                "AnySpeechSynthesizer",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "Sources/CLI"
        ),
        .testTarget(
            name: "AnySpeechSynthesizerTests",
            dependencies: [
                "AnySpeechSynthesizer",
                .product(name: "MLX", package: "mlx-swift", condition: .when(traits: ["MLX"])),
                .product(name: "HuggingFace", package: "swift-huggingface", condition: .when(traits: ["MLX"])),
            ],
            // Values from Caramel-2's Python code, which the tests of the MLX trait read.
            resources: [.copy("Caramel/Fixtures")]
        ),
        .testTarget(name: "SpeakTests", dependencies: ["speak"]),
    ],
    swiftLanguageModes: [.v6]
)
