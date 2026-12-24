# Code style

The repository enforces most of its style rules with tools, so run them instead of learning the rules by heart:

```bash
bash format.sh ci
```

CI also runs mypy on Python 3.10, 3.11 and 3.12. `format.sh` does not run mypy, so a type error can still fail your pull request even after the local run passes.

## Rules enforced by lint

These rules are specific to this repository and are the ones new contributors hit most often.

- Use `import regex as re`. `import re` is forbidden.
- Log with `from vllm.logger import logger`. `init_logger(__name__)` is forbidden in `vllm_ascend/` modules because their log records are silently dropped: vLLM registers a log handler only for the `vllm` namespace.
- Never combine context managers with `and` or `or` in a `with` statement. Only one of them is entered, which is almost always a bug. Nest the statements instead.
- A function longer than 100 lines needs a docstring or a comment that explains it. Splitting the function is usually the better fix.
- Every directory with Python files under `vllm_ascend/` has an `__init__.py`.
- File names contain no spaces.
- Markdown files follow the repository's `.markdownlint.yaml`, and GitHub Actions workflow files are linted with `actionlint` and `shellcheck`.

The remaining hooks come from common tools: `ruff` for imports, unused code and Python upgrades, `clang-format` for C and C++, `codespell` and `typos` for spelling. They are configured in [`pyproject.toml`](https://github.com/vllm-project/vllm-ascend/blob/main/pyproject.toml) and [`.pre-commit-config.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.pre-commit-config.yaml).

## Python conventions

These conventions are checked in review, not by a tool.

- **Imports**: keep all imports at the top of the file. The valid exceptions are circular imports (use an inline import), lazy loading for worker and isolation processes, and imports that are only needed for type checking (wrap them in `if TYPE_CHECKING:`).
- **Global variables**: do not add new global variables. Pass dependencies through function parameters. Constants named in `ALL_UPPER_CASE` and immutable configuration objects are allowed. If mutable module-level state is unavoidable, explain its lifetime and concurrency implications in the pull request.
- **Constants and naming**: follow the surrounding module. Introduce a named constant when a number's meaning is not clear where it is used, and use names that describe functionality rather than implementation details.
- **Synchronization with the device**: a `tensor.item()` call on a device tensor copies data from the NPU to the host and blocks until the copy finishes. In a hot path this can stall the scheduler. Keep values on the device, batch the reads, or use a device-side operation such as `torch.argmax`. See [Runtime Guard](../../user_guide/feature_guide/runtime_guard.md) for the pattern that defers a host-side wait. Document any `item()` call that you cannot avoid.

## Naming

- **Classes**: `PascalCase`, for example `NPUModelRunner`
- **Functions and methods**: `snake_case`, for example `forward_pass`
- **Constants**: `ALL_UPPER_CASE`
- **Variables**: `snake_case`, for example `token_ids`

## Tests

Test files mirror the path of the source they cover and start with `test_`: `vllm_ascend/worker/device_metadata.py` is tested by `tests/ut/worker/test_device_metadata.py`. [Write and run tests](./testing.md) covers the test conventions.
