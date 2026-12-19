# GDN RecoverSSM on the r220 image

The r220 image runs vLLM 0.34 with an editable vllm-ascend checkout at
`d610a1b537101753367b08e8ecdfd976182d8c4e`. To prepare a patch for that
checkout, run the following command in a full source clone containing this
tool and the merge commits for #25160 and #25161.

```bash
bash tools/image_versions/r220/build_recoverssm_patch.sh > /tmp/recoverssm.patch
```

Copy the generated patch into the container at `/tmp/recoverssm.patch`.
Check the base revision and apply it in the editable checkout.

```bash
cd /vllm-workspace/vllm-ascend
test "$(git rev-parse HEAD)" = d610a1b537101753367b08e8ecdfd976182d8c4e &&
    git apply --check /tmp/recoverssm.patch &&
    git apply /tmp/recoverssm.patch
```

Use the container's normal Ascend environment. Check `python -c 'import ssl'`
before running pytest. For disaggregated serving, also check that Python can
load the Mooncake transfer engine in the same environment.

```bash
python -c 'import ssl; from mooncake.engine import TransferEngine; print(ssl.OPENSSL_VERSION)'
```

If the loader reports a missing OpenSSL symbol, prepend a compatible OpenSSL
library directory to the process's `LD_LIBRARY_PATH`. The tested openEuler
environment used an OpenSSL 3.5.6 build compatible with both Python and the
system LDAP library used by Mooncake.

On an available Ascend 950DT device, exercise the input layouts, replay records
and accepted-prefix updates with the two operator suites. Set
`ASCEND_RT_VISIBLE_DEVICES` to the device allocated for the test.

```bash
suite=tests/e2e/nightly/single_node/ops/tilelang
python -m pytest --confcutdir="$suite" -q \
    "$suite/test_tilelang_gdn_recoverssm.py" \
    "$suite/test_tilelang_gdn_commit.py"
```
