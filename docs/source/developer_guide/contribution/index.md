# Contribute to vLLM Ascend

vLLM Ascend is the hardware plugin that runs vLLM on Ascend NPUs. It is developed in the open. Bug reports, tests, operators, model support, and documentation fixes all come from contributors.

This page is the starting point. It shows where each kind of work is documented and what happens to a pull request from the day you open it to the day it merges.

## Find the page for your change

| You want to | Read |
| --- | --- |
| Report a bug or request a feature | [Issue Workflow Guidelines](../../community/issue-workflow-guidelines.md) |
| Fix a bug or add a feature | [Set up a development environment](./setup.md), then [Code style](./code_style.md) |
| Add or change a test | [Write and run tests](./testing.md) |
| Understand a CI result or a failure | [How CI works](./ci.md) |
| Run one E2E test on your pull request | [Run E2E tests on a PR](./e2e_ci_test.md) |
| Run a nightly or weekly test case | [Nightly and weekly CI tests](./nightly_ci_test.md) |
| Add or debug a multi-node test | [Multi-node CI tests](./multi_node_test.md) |
| Collect a performance profile from a pull request | [Profile from a PR comment](./ci_profiling.md) |
| Collect CI benchmark results for local analysis | [Collect performance results](./performance_results.md) |
| Add a Triton or TileLang operator | [Operator contribution quality bar](./operator_quality_bar.md), then [Triton operators](./triton_operators.md) or [TileLang operators](./contributing_tilelang_operators.md) |
| Add support for a model | The [model adapter skill](https://github.com/vllm-project/vllm-ascend/tree/main/.agents/skills/vllm-ascend-model-adapter). The model registry is [`vllm_ascend/models/__init__.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/__init__.py). |
| Change a vLLM behavior from the plugin | [Patch](../Design_Documents/patch.md) |
| Write or fix documentation | [Writing documentation](./doc_writing.md) |
| Add or change coding agent instructions or skills | [Editing agent instructions](./editing_agent_instructions.md) |
| Change a dependency version | [Dependency version management](./dependency_version_management.md) |

## The life of a pull request

Every pull request goes through the same stages. The bots and the maintainers do their part. Your part is to do the local work, start CI, and answer what the gate comment asks for.

| Stage | What you do | What to expect |
| --- | --- | --- |
| 1. Set up | Install the lint tools. For tests, start a container. | [Set up a development environment](./setup.md) |
| 2. Make the change | Follow the code style. Add a test, and register a new test file. | [Code style](./code_style.md), [Write and run tests](./testing.md) |
| 3. Check locally | Run `bash format.sh ci` and the unit tests that cover the change. | mypy only runs in CI. |
| 4. Open the pull request | Give the title a change-type tag. Fill in the description, including the release note decision. | CI starts automatically and a bot posts a welcome comment. For PRs targeting `main`, CI Gate Status updates only the `- vLLM main:` line after a suite reports a result. |
| 5. Run CI | Comment `/ci run` after every push. Comment `/ci e2e <path>` while iterating on one test. | Without a label, the lint checks and the recommended unit tests run. The E2E suite runs when a maintainer adds a label. |
| 6. Review | Answer review comments. Ask for a test label if nobody has added one. | Every changed file needs an approval from one of its owners. The author does not count. |
| 7. Merge | Resolve conflicts. | The `ci-gate` check passes when CI and the owner approvals are in place. A maintainer merges. |

[Submit a pull request](./pull_requests.md) describes stages 4 to 7 in detail. [How CI works](./ci.md) describes stage 5.

## Using an AI coding agent

Start with the [root `AGENTS.md`](https://github.com/vllm-project/vllm-ascend/blob/main/AGENTS.md). It contains the project-wide rules and links to the guides for each task. Follow the instructions for every area your change affects, even if you only edit a caller in another directory.

When you contribute with an agent, you are still the author of the pull request. Read the diff, run the checks, and report only the tests that were actually run.

## Community

- [Slash Commands](../../community/slash-commands.md): every command you can post on a pull request or issue, with its syntax and who may use it.
- [AI Review](../../community/ai-review.md): the optional AI code review of a pull request.
- [Versioning Policy](../../community/versioning_policy.md): the plugin versions, the release compatibility matrix, and the branch policy.
- [Governance](../../community/governance.md): how the project is run and how maintainers are nominated.
- [Contributors](../../community/contributors.md): who has contributed.
