# Test Design Guidance

Read this before adding or modifying tests. The repository testing guide
(`docs/source/developer_guide/contribution/testing.md`) covers how to *run* tests and what
evidence a PR needs; this file covers how to *decide what to test*.

## Design before you write

Before touching test files, answer four questions in one or two sentences each:

1. What does the module or function promise — its inputs, outputs, and error contract?
2. Which failure mode is this test meant to catch? "It raises instead of returning garbage" is a
   failure mode; "call it once and assert something" is not.
3. What is the cheapest level that can catch it: a pure unit test, an existing integration test,
   or does it genuinely need NPU hardware?
4. Is that level already covered by an existing test? If yes, extend that test instead of adding
   a sibling.

If the answers are unclear, the code probably needs a smaller surface before it needs a test.

## Reuse before create

- Search `tests/ut` for the module name and for the behavior you are about to assert.
- Reuse fixtures from the nearest `conftest.py` rather than rebuilding models, configs, or mock
  NPUs inside a new file.
- Add a case to an existing test function or class when the setup is identical; new files are for
  new modules, not for new assertions about old ones.

## Test behavior with intent

- Assert observable outcomes through public APIs (return values, raised exceptions, emitted
  warnings), not private helpers or intermediate state.
- Skip assertions that only restate the wiring ("the object was constructed", "the mock was
  called once") unless that call *is* the contract.
- Mock at the boundary (device, distributed state, external services), never around the logic
  under test.

## Keep it minimal

- One behavior per test, with the smallest setup that triggers it.
- A failing assertion should name the behavior in the test name; a reader should know what broke
  from the test id alone.
- Prefer deleting a redundant test over keeping two that cover the same path; coverage gates are
  a floor, not a target.

## When hardware is required

E2E, multi-card, and performance tests need real NPU hardware. Do not emulate them with mocks to
"complete coverage" — state in the PR which behavior is delegated to CI instead, as described in
the root `AGENTS.md`.
