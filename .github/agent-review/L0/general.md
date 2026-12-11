# L0 General Defect Baseline

Apply these checks to every review. A default severity assumes the stated
failure is reachable and its impact is established.

- `general#runtime-crash` [Default: MUST-FIX]: For a changed execution path,
  parser, loader or dispatch branch, trace valid inputs, lookups, divisors,
  shapes, dtypes and devices to the modified operation. Report a supported
  input that reaches an unhandled exception or an operation incompatible
  with its inputs.
- `general#logic-boundary` [Default: MUST-FIX]: For a changed condition,
  loop, slice or fallback, trace supported boundaries, including empty,
  single-element and padded cases where applicable. Report branches or
  indices that produce incorrect behavior, including an incomplete fix for
  the PR's stated case.
- `general#contract-break` [Default: MUST-FIX]: For a changed signature,
  return value, exception, default or shared configuration, compare live
  callers, subclasses and upstream interfaces at the relevant revision.
  Report a supported consumer that still relies on an incompatible contract.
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
  values, order and error signaling to the supported contract. Report a real
  failure that is hidden or a reachable path that returns incorrect data as
  a successful result.
- `general#test-validity` [Default: SHOULD-FIX]: For an added or modified
  test, trace its selection, executed branch and assertion for the behavior
  it claims to cover. Report a test that cannot reach the target, skips in
  the claimed mode or would still pass with the claimed behavior broken.

## Do Not Report

- Mechanical formatting, sorting and lint issues already enforced by CI.
- Pure naming, style and refactoring preferences.
- An unrelated pre-existing problem the PR neither worsens nor makes newly reachable.
- A hypothetical problem with no supported trigger or concrete source evidence.
