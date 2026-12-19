# Moon sampling on Ascend A2 and A3

Moon filters FP32 logits before the V2 sampler draws a token. On a single
Ascend 910B3 (A2) or 910_9382 (A3), the worker can select Moon automatically
for small Top-K requests, including requests that also set Top-P.
No extra sampling flag or list of batch sizes is required.

## When it runs

The tested configuration uses CANN 9.2.2, a build with custom operators,
one worker, a vocabulary of 248,320 tokens and `FULL_DECODE_ONLY` graphs.
The model may run in BF16. The filter receives FP32 logits after the model
has produced them.

The A2 distribution wheel targets `ascend910b1` at build time. The
worker checks the actual chip at startup. Only a 910B3 can use this
route with an A2 wheel. A 910B1, other unvalidated chips and builds
without the device operator keep the stock filter.

For example, on a server with that configuration, use the following
sampling parameters with the OpenAI client:

```python
response = client.completions.create(
    model=model_id,
    prompt="Explain matrix multiplication in one paragraph.",
    temperature=1.0,
    top_p=0.95,
    max_tokens=40,
    extra_body={"top_k": 20},
)
```

The worker checks the whole active batch. Each of its 1 to 128 rows must
have a Top-K value from 1 through 31. Top-P can vary by request.
If one request disables Top-K or sets it to 32 or higher, the whole batch
uses the standard filter. Standalone Top-P also uses the standard filter.

## Fallback and output

Eager execution, speculative decoding, grammar masks, batch-invariant
execution, additional ranks and unsupported devices keep the standard
route. The worker also skips Moon if the operator is unavailable or if
the input metadata or tensor layout is unsuitable.

Top-K includes all scores tied at the cutoff. When Top-P splits a group
of equal scores, the higher token IDs survive first. Moon preserves
selected logits and replaces masked logits with negative infinity. As
with the reference comparison, each input row should have a finite
maximum and no NaNs or positive infinities.

To check the active route in an NPU profile, look for `moon_device_scan`,
`moon_device_finish` and either `moon_repair_k` or `moon_repair_p`.
The last kernel inspects each row and skips rows already completed.
Seeing that kernel in a trace alone does not mean every row needed repair.
For a comparison, use the same model, graph settings, active batch
composition and sampling parameters on both builds. A change to eager
execution also changes model execution time.
