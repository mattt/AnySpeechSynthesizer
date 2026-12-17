#if MLX
    import Foundation
    import MLX

    /// The tensors of one weight file, which the parts of a model take by name.
    ///
    /// The reader checks the shape of each tensor that a part takes,
    /// and ``finish()`` checks that every tensor of the file was taken, and then reads the tensors from the file.
    /// Together they do what `load_weights(strict=True)` does in Python:
    /// a file with a missing tensor, another shape, or a tensor that the model does not know is refused.
    final class CaramelWeights {
        /// The tensors that no part has taken as one of a joined weight.
        private var arrays: [String: MLXArray]
        private let names: Set<String>
        private var taken: Set<String> = []
        /// The arrays that the model keeps, which ``finish()`` computes.
        private var given: [MLXArray] = []
        /// The data type that every tensor is converted to.
        private let dtype: DType
        /// The name of the file, for error messages.
        private let file: String
        /// Makes a tensor of a name and a shape, for a reader that has no file.
        private let make: ((String, [Int]) -> MLXArray)?
        /// The name and the shape of each tensor that a reader with no file made.
        private(set) var made: [String: [Int]] = [:]

        init(_ arrays: [String: MLXArray], dtype: DType, file: String) {
            self.arrays = arrays
            names = Set(arrays.keys)
            self.dtype = dtype
            self.file = file
            make = nil
        }

        /// Creates a reader with no file, for tests.
        ///
        /// The reader makes each tensor that a part asks for with a shape, and records its name and shape in ``made``.
        /// It computes no array, so a test can build a model of any size and read the names and the shapes.
        init(dtype: DType, making make: @escaping (String, [Int]) -> MLXArray) {
            arrays = [:]
            names = []
            self.dtype = dtype
            file = "the test"
            self.make = make
        }

        /// Whether the file has a tensor.
        func contains(_ name: String) -> Bool { arrays[name] != nil }

        /// Takes a tensor, with any shape.
        func array(_ name: String) throws -> MLXArray {
            let array = try part(name, shape: nil)
            given.append(array)
            return array
        }

        /// Takes a tensor that must have one shape.
        func array(_ name: String, shape: [Int]) throws -> MLXArray {
            let array = try part(name, shape: shape)
            given.append(array)
            return array
        }

        /// Takes the values of a small tensor in float32, converted from the file's own type and no other.
        func values(_ name: String, shape: [Int]) throws -> [Float] {
            if let make {
                made[name] = shape
                return make(name, shape).asType(.float32).asArray(Float.self)
            }
            guard let array = arrays[name] else {
                throw SpeechSynthesisError.unsupportedConfiguration("\(file) has no tensor with the name \(name).")
            }
            guard array.shape == shape else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The tensor \(name) in \(file) has the shape \(array.shape); the model needs \(shape)."
                )
            }
            taken.insert(name)
            return array.asType(.float32).asArray(Float.self)
        }

        /// Takes the weights of several linear layers that read one input, as the weight of one layer.
        ///
        /// One product with the joined weight gives the outputs of all the layers.
        /// The original joins the same weights when it loads the file,
        /// and the one product rounds as the original does, where a product for each layer does not.
        ///
        /// - Parameters:
        ///   - names: The names of the tensors, in the order of their outputs.
        ///   - outputs: The output size of each layer.
        ///   - input: The input size of every layer.
        func joined(_ names: [String], outputs: [Int], input: Int) throws -> MLXArray {
            let parts = try zip(names, outputs).map { name, output in
                try part(name, shape: [output, input])
            }
            let array = concatenated(parts, axis: 0)
            guard make == nil else { return array }
            // The joined weight is computed now, and the reader lets go of its parts,
            // so that the model's memory does not hold both for every layer at one time.
            eval(array)
            for name in names { arrays[name] = nil }
            return array
        }

        private func part(_ name: String, shape: [Int]?) throws -> MLXArray {
            if let make, let shape {
                made[name] = shape
                return make(name, shape).asType(dtype)
            }
            guard let array = arrays[name] else {
                throw SpeechSynthesisError.unsupportedConfiguration("\(file) has no tensor with the name \(name).")
            }
            if let shape, array.shape != shape {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "The tensor \(name) in \(file) has the shape \(array.shape); the model needs \(shape)."
                )
            }
            taken.insert(name)
            return array.dtype == dtype ? array : array.asType(dtype)
        }

        /// Checks that the model took every tensor of the file, and computes the arrays that the model keeps.
        ///
        /// An array reads its file when it is computed.
        ///
        /// - Parameter isIgnored: Whether the model leaves a tensor of the file unread by design.
        func finish(ignoring isIgnored: (String) -> Bool = { _ in false }) throws {
            guard make == nil else { return }
            let unused = names.subtracting(taken).filter { !isIgnored($0) }
            guard unused.isEmpty else {
                throw SpeechSynthesisError.unsupportedConfiguration(
                    "\(file) has \(unused.count) tensors that the model does not use, such as \(unused.sorted()[0])."
                )
            }
            eval(given)
            given = []
        }
    }
#endif
