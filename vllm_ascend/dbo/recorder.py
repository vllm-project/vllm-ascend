"""No-op flight-recorder shim.

The DBO diagnostics stack is out of scope for this PR; every call site keeps
working (all probes are disabled), so behavior equals ``DBO_DIAG=0``.
"""


class DBOContractError(RuntimeError):
    pass


class _NoOp:
    def __call__(self, *a, **k):
        return None

    def __getattr__(self, name):
        return _NoOp()

    def __getitem__(self, key):
        return _NoOp()

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0


def __getattr__(name):  # noqa: D401
    return _NoOp()
