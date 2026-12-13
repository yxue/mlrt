# mlrt
ML Runtime

This project tries to implement a distributed ML runtime.

## Python environment

Dependencies are managed with [uv](https://docs.astral.sh/uv/).
The project uses Python 3.13 and PyTorch.

```sh
uv sync --locked
uv run --locked python src/rl/grpo.py
```

The GRPO example computes a loss and runs backpropagation on synthetic data. It
prints the device, loss, and gradient norm. It uses MPS when PyTorch detects an
available MPS device, and CPU otherwise.

`uv run` automatically uses the project-local `.venv`. For an interactive shell:

```sh
source .venv/bin/activate
```

Check PyTorch and Apple Silicon GPU availability:

```sh
uv run --locked python -c "import torch; print(torch.__version__); print('MPS:', torch.backends.mps.is_available())"
```

Add dependencies with `uv add <package>` and keep `uv.lock` in version control.
PyTorch uses the default PyPI distribution, following the
[uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/).

## Unit tests

```sh
uv sync --locked
uv run --locked pytest -q
```

Tests cover group advantages (sample standard deviation), the K3 KL estimator,
per-token broadcasting, PPO clipping for both advantage signs, and gradients.

## C++ inference

See the [Bazel inference project](docs/inference.md) for build and test commands.
The CLI is currently a stub.

Open the [tokenization notebook](examples/llm/llm.ipynb) with
`examples/llm/` as the working directory to read the bundled text files.
The notebook also requires `tiktoken` for GPT-2 tokenization.

On macOS, if libc++ reports an unsupported deployment target, run
`bazel test //core:all //ops:all --macos_minimum_os=13.0`.
Both test targets are currently placeholders without test cases.
