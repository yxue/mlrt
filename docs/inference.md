# LLM Inference Engine

A from-scratch C++ LLM inference engine built with Bazel.

## Project Structure

```
llm/
├── MODULE.bazel          # Bazel module definition & dependencies
├── .bazelrc              # Compiler flags & build profiles
├── .bazelversion         # Pinned Bazel version (8.2.1)
├── BUILD                 # Root BUILD (empty, targets in sub-packages)
│
├── core/                 # Core data structures
│   ├── tensor.h/cc       # Multi-dimensional tensor with dtype support
│   └── tensor_test.cc    # Unit tests
│
├── ops/                  # Math operations
│   ├── math_ops.h/cc     # MatMul, Softmax, RMSNorm, Add, SiLU
│   └── math_ops_test.cc  # Unit tests
│
├── model/                # Transformer model
│   ├── config.h          # Model hyperparameters (LLaMA-style defaults)
│   ├── transformer.h/cc  # Forward pass (attention, FFN, residuals)
│   └── weights.h/cc      # Weight loading from disk
│
├── tokenizer/            # Text tokenization
│   └── tokenizer.h/cc    # Abstract tokenizer + SentencePiece loader
│
└── engine/               # Inference engine
    ├── sampler.h/cc       # Token sampling (greedy, top-k, top-p)
    ├── engine.h/cc        # High-level Generate(prompt) → text API
    └── main.cc            # CLI entrypoint
```

## Quick Start

```bash
# Build everything
bazel build //...

# Run tests
bazel test //...

# Run the inference engine
bazel run //engine:main -- --model_dir=/path/to/model --prompt="Hello"

# Build with optimizations
bazel build //... --config=release
```

## Dependencies

Managed via [Bzlmod](https://bazel.build/external/overview#bzlmod) (`MODULE.bazel`):

| Library      | Version   | Purpose                          |
|-------------|-----------|----------------------------------|
| abseil-cpp  | 20250127.1| Strings, logging, status, spans  |
| googletest  | 1.17.0    | Unit testing                     |
| glog        | 0.7.1     | Logging                          |
| gflags      | 2.2.2     | Command-line flags               |
| rules_cc    | 0.1.1     | C++ build rules                  |
| protobuf    | 29.3      | Model format serialization       |

## Roadmap

- [ ] Tensor: views, slicing, broadcasting
- [ ] Ops: optimized SIMD matmul, multi-threaded
- [ ] Model: full transformer forward pass
- [ ] Weights: safetensors / GGUF loader
- [ ] Tokenizer: BPE / SentencePiece integration
- [ ] Sampler: temperature, top-k, top-p (nucleus)
- [ ] KV cache for incremental decoding
- [ ] Quantization (INT8, INT4)
- [ ] Metal / Accelerate backend for macOS
