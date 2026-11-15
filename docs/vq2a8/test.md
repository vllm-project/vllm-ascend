[root@controller vllm-ascend-vq2a8]# ( set -euo pipefail; WHEEL=wheelhouse/pyarrow-25.0.1-cp311-cp311-manylinux_2_28_aarch64.whl; SHA256=880523be3d29efcf83d3998835d206118ccf35e3871dbd2fb60408cf6b007a80; printf '%s  %s\n' "$SHA256" "$WHEEL" | sha256sum --check; python -m pip install --no-index --no-deps "$WHEEL";  python -m pip install --timeout 120 --retries 5   -r tools/tests/requirements-evalscope.txt   "numpy==1.26.4" "pyarrow==25.0.1"; 
python - <<'PY'
from importlib.metadata import version
import numpy
import pyarrow
import datasets
from evalscope.config import TaskConfig

for package in ("evalscope", "numpy", "pyarrow", "datasets"):
    print(f"{package}=={version(package)}")
PY
 python -m pip check; )
wheelhouse/pyarrow-25.0.1-cp311-cp311-manylinux_2_28_aarch64.whl: OK
Processing ./wheelhouse/pyarrow-25.0.1-cp311-cp311-manylinux_2_28_aarch64.whl
pyarrow is already installed with the same version as the provided wheel. Use --force-reinstall to force an installation of the wheel.
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager. It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv
Looking in indexes: https://repo.huaweicloud.com/repository/pypi/simple, https://mirrors.huaweicloud.com/ascend/repos/pypi
Requirement already satisfied: numpy==1.26.4 in /usr/local/python3.11.10/lib/python3.11/site-packages (1.26.4)
Requirement already satisfied: pyarrow==25.0.1 in /usr/local/python3.11.10/lib/python3.11/site-packages (25.0.1)
Collecting evalscope==1.12.0 (from -r tools/tests/requirements-evalscope.txt (line 1))
  Using cached https://repo.huaweicloud.com/repository/pypi/packages/cb/c8/5471127c8b570b3512d4d4c05e926e710606906c1631032718503442679f/evalscope-1.12.0-py3-none-any.whl (4.6 MB)
Requirement already satisfied: aiohttp in /usr/local/python3.11.10/lib/python3.11/site-packages (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1)) (3.14.4)
Collecting colorlog (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1))
  Using cached https://repo.huaweicloud.com/repository/pypi/packages/d4/19/0b6647bf5e331521e55d2b63bfbdc210bd9cd605189273f03614a05f702d/colorlog-6.12.0-py3-none-any.whl (12 kB)
Requirement already satisfied: docstring_parser in /usr/local/python3.11.10/lib/python3.11/site-packages (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1)) (0.18.0)
Collecting dotenv (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1))
  Using cached https://repo.huaweicloud.com/repository/pypi/packages/b2/b7/545d2c10c1fc15e48653c91efde329a790f2eecfbbf2bd16003b5db2bab0/dotenv-0.9.9-py2.py3-none-any.whl (1.9 kB)
Collecting editdistance (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1))
  Using cached https://repo.huaweicloud.com/repository/pypi/packages/a0/3a/0b13c7864c93b1e9b9952bd2a33c5ef3c4fd1bf70a5fad6924789e70e5eb/editdistance-0.8.1-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl (409 kB)
Collecting filetype (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1))
  Using cached https://repo.huaweicloud.com/repository/pypi/packages/18/79/1b8fa1bb3568781e84c9200f951c735f3f157429f44be0495da55894d620/filetype-1.2.0-py2.py3-none-any.whl (19 kB)
Requirement already satisfied: jieba in /usr/local/python3.11.10/lib/python3.11/site-packages (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1)) (0.42.1)
Requirement already satisfied: jinja2 in /usr/local/python3.11.10/lib/python3.11/site-packages (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1)) (3.1.6)
Requirement already satisfied: jsonlines in /usr/local/python3.11.10/lib/python3.11/site-packages (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1)) (4.0.0)
Requirement already satisfied: jsonschema in /usr/local/python3.11.10/lib/python3.11/site-packages (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1)) (4.26.0)
Requirement already satisfied: latex2sympy2_extended[antlr4_9_3] in /usr/local/python3.11.10/lib/python3.11/site-packages (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1)) (1.0.6)
Collecting litellm<2.0,>=1.55 (from evalscope==1.12.0->-r tools/tests/requirements-evalscope.txt (line 1))
  Downloading https://repo.huaweicloud.com/repository/pypi/packages/af/20/d305f1243712131a79c7f069cdaad8be9f5a3746f09440576933ec55b6a9/litellm-1.109.1-cp310-abi3-manylinux_2_28_aarch64.whl (40.4 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━╸━━━━━━━━━━━ 29.0/40.4 MB 466.1 kB/s eta 0:00:25
ERROR: Exception:
Traceback (most recent call last):
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/urllib3/response.py", line 438, in _error_catcher
    yield
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/urllib3/response.py", line 561, in read
    data = self._fp_read(amt) if not fp_closed else b""
           ^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/urllib3/response.py", line 527, in _fp_read
    return self._fp.read(amt) if amt is not None else self._fp.read()
           ^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/cachecontrol/filewrapper.py", line 98, in read
    data: bytes = self.__fp.read(amt)
                  ^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/http/client.py", line 473, in read
    s = self.fp.read(amt)
        ^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/socket.py", line 718, in readinto
    return self._sock.recv_into(b)
           ^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/ssl.py", line 1314, in recv_into
    return self.read(nbytes, buffer)
           ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/ssl.py", line 1166, in read
    return self._sslobj.read(len, buffer)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
ssl.SSLError: [SYS] unknown error (_ssl.c:2580)

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/cli/base_command.py", line 180, in exc_logging_wrapper
    status = run_func(*args)
             ^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/cli/req_command.py", line 245, in wrapper
    return func(self, options, args)
           ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/commands/install.py", line 377, in run
    requirement_set = resolver.resolve(
                      ^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/resolution/resolvelib/resolver.py", line 95, in resolve
    result = self._result = resolver.resolve(
                            ^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/resolvelib/resolvers.py", line 546, in resolve
    state = resolution.resolve(requirements, max_rounds=max_rounds)
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/resolvelib/resolvers.py", line 427, in resolve
    failure_causes = self._attempt_to_pin_criterion(name)
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/resolvelib/resolvers.py", line 239, in _attempt_to_pin_criterion
    criteria = self._get_updated_criteria(candidate)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/resolvelib/resolvers.py", line 230, in _get_updated_criteria
    self._add_to_criteria(criteria, requirement, parent=candidate)
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/resolvelib/resolvers.py", line 173, in _add_to_criteria
    if not criterion.candidates:
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/resolvelib/structs.py", line 156, in __bool__
    return bool(self._sequence)
           ^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/resolution/resolvelib/found_candidates.py", line 155, in __bool__
    return any(self)
           ^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/resolution/resolvelib/found_candidates.py", line 143, in <genexpr>
    return (c for c in iterator if id(c) not in self._incompatible_ids)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/resolution/resolvelib/found_candidates.py", line 47, in _iter_built
    candidate = func()
                ^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/resolution/resolvelib/factory.py", line 182, in _make_candidate_from_link
    base: Optional[BaseCandidate] = self._make_base_candidate_from_link(
                                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/resolution/resolvelib/factory.py", line 228, in _make_base_candidate_from_link
    self._link_candidate_cache[link] = LinkCandidate(
                                       ^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/resolution/resolvelib/candidates.py", line 290, in __init__
    super().__init__(
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/resolution/resolvelib/candidates.py", line 156, in __init__
    self.dist = self._prepare()
                ^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/resolution/resolvelib/candidates.py", line 222, in _prepare
    dist = self._prepare_distribution()
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/resolution/resolvelib/candidates.py", line 301, in _prepare_distribution
    return preparer.prepare_linked_requirement(self._ireq, parallel_builds=True)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/operations/prepare.py", line 525, in prepare_linked_requirement
    return self._prepare_linked_requirement(req, parallel_builds)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/operations/prepare.py", line 596, in _prepare_linked_requirement
    local_file = unpack_url(
                 ^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/operations/prepare.py", line 168, in unpack_url
    file = get_http_url(
           ^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/operations/prepare.py", line 109, in get_http_url
    from_path, content_type = download(link, temp_dir.path)
                              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/network/download.py", line 147, in __call__
    for chunk in chunks:
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/cli/progress_bars.py", line 53, in _rich_progress_bar
    for chunk in iterable:
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_internal/network/utils.py", line 63, in response_chunks
    for chunk in response.raw.stream(
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/urllib3/response.py", line 622, in stream
    data = self.read(amt=amt, decode_content=decode_content)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/urllib3/response.py", line 560, in read
    with self._error_catcher():
  File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 158, in __exit__
    self.gen.throw(typ, value, traceback)
  File "/usr/local/python3.11.10/lib/python3.11/site-packages/pip/_vendor/urllib3/response.py", line 449, in _error_catcher
    raise SSLError(e)
pip._vendor.urllib3.exceptions.SSLError: [SYS] unknown error (_ssl.c:2580)
