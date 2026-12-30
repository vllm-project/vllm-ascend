# L0 General Defect Baseline

Apply these checks when L0 is assigned. Report only concrete, discrete,
actionable defects introduced, worsened, made newly reachable, or left unfixed
in behavior the PR claims to address. A default severity assumes the stated
failure is reachable and its impact is established.

## Defect checks

- `general#runtime-crash` [Default: MUST-FIX]: For a changed execution path,
  parser, loader or dispatch branch, trace valid inputs, lookups, divisors,
  shapes, dtypes and devices to the modified operation. Report a supported
  input that reaches an unhandled exception or an operation incompatible
  with its inputs. Include a changed function that returns `None` for an
  unsupported or failed operation when a caller does not handle `None` and
  later raises on its result.
- `general#logic-boundary` [Default: MUST-FIX]: For a changed condition,
  loop, slice or fallback, trace supported boundaries, including empty,
  single-element and padded cases where applicable. Report branches or
  indices that produce incorrect behavior, including an incomplete fix for
  the PR's stated case or a missed sibling path sharing the same defect. Also
  report a missing fallback that forces callers to add their own `None`
  handling for an unsupported or failed operation.
- `general#contract-break` [Default: MUST-FIX]: For a changed signature,
  return value, exception, default or shared configuration, compare live
  callers, subclasses and upstream interfaces at the relevant revision.
  Report a supported consumer that still relies on an incompatible contract.
  This includes returning `None` where a caller or subclass expects a value
  or an explicit failure.
- `general#state-lifecycle` [Default: MUST-FIX]: For changes to caches,
  buffers, locks, handles, asynchronous tasks or request-scoped state,
  follow allocation, reuse, retirement and cleanup through consecutive
  requests and reachable error paths. Report resource leaks, stale state
  affecting another request, or storage reused while in flight.
- `general#concurrency-order` [Default: MUST-FIX]: For changes to threads,
  async tasks, rank guards or collectives, trace shared writes, locking and
  entry order across participating tasks or ranks. Report a supported
  schedule or topology that admits a race, deadlock or mismatched collective.
- `general#silent-corruption` [Default: MUST-FIX]: For changes to error
  handling, fallback routing, slicing or numerical conversion, compare output
  values, order and error signaling to the supported contract. Report broad
  exception catching (`except Exception`) that swallows real errors,
  unannounced fallback to a legacy/inferior/mock path that hides a failing
  setting or operation, logging an error and continuing with corrupt state,
  returning `None` as a successful result for a failed operation, or any
  reachable path returning incorrect data as a normal result.
- `general#test-validity` [Default: SHOULD-FIX]: For an added or modified
  test, trace its selection, fixture wiring, executed branch and assertions
  against real production behavior. Report a test that mocks a non-production
  backend/config so the real path is never exercised, skips in the claimed
  mode, would still pass with the claimed behavior broken, or omits a
  critical error/negative branch introduced by the PR.
- `general#claim-mismatch` [Default: SHOULD-FIX]: When the PR adds or edits
  a code comment, docstring, error message, feature doc, or release note that
  makes a concrete factual claim about behavior, preconditions, switches, or
  skipped work, verify it against the actual implementation. Report direct
  factual contradictions.

## Evidence bar & Do Not Report

- Do not speculate that a change "might" disrupt another component — name the
  exact affected caller, branch, or consumer verified in source.
- Prefer no finding over a weak or low-confidence finding. Once you confirm a
  defect, keep scanning the rest of your assigned scope so no real defect is
  missed.
- Do NOT report:
    - Mechanical formatting, sorting, and lint issues already enforced by CI.
    - Pure naming, style, comment-prose, or refactoring preferences.
    - Unrelated pre-existing problems the PR neither worsens nor makes newly
    reachable.
    - Hypothetical risks without a supported trigger or concrete source
    evidence.
