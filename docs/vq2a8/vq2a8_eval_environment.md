# VQ2A8 精度评测：环境安装

导航：[VQ2A8 精度评测](vq2a8_accuracy.md) · [baseline 精度评测](baseline_accuracy.md)

本页集中说明评测客户端的 EvalScope、PyArrow、LiteLLM 和可选 τ-bench 任务环境安装，供 VQ2A8 与 baseline 共用。
所有命令从仓库根目录执行；已完成安装并通过导入检查的环境可直接复用。仅测 GPQA/AIME25 时无需安装 τ-bench。
推理服务的算子构建与启动见对应精度文档；[离线数据准备](vq2a8_accuracy.md#内网离线数据)仍在主文中。

## EvalScope 安装

以下命令适用于当前 Ascend 推理容器的 Python 3.11，在仓库根目录执行。
先下载并校验 PyArrow wheel，再从本地安装，避免 pip 24.0 在大文件 HTTPS 传输中断后重新下载。
以下下载块使用官方地址，保留 TLS 校验；每次重试通过 `curl -C -` 从现有 `.part` 文件续传。
服务器不能访问官方地址时，在可联网的 Linux 机器执行下载块，再将完整 wheel 传入服务器的 `wheelhouse/`。
下载块不安装任何包；安装块仅适用于 Python 3.11 / Linux aarch64。

```bash
(
set -euo pipefail
mkdir -p wheelhouse
WHEEL=pyarrow-25.0.1-cp311-cp311-manylinux_2_28_aarch64.whl
BASE_URL=https://files.pythonhosted.org/packages/c1/b2/cdc98ecf1a6408280bc3a6a07054cdd99a3f4670acc0545d383ce113e87d
SHA256=880523be3d29efcf83d3998835d206118ccf35e3871dbd2fb60408cf6b007a80
PART="wheelhouse/${WHEEL}.part"

downloaded=0
for attempt in 1 2 3 4 5; do
  if curl --fail --location --continue-at - --connect-timeout 30 \
    --speed-limit 1024 --speed-time 120 \
    --output "$PART" "${BASE_URL}/${WHEEL}"; then
    downloaded=1
    break
  fi
  echo "下载中断（第 ${attempt} 次），保留 ${PART} 以便续传。" >&2
  sleep 3
done
if [ "$downloaded" -ne 1 ]; then
  echo "下载未完成；检查网络后重跑本段，或从联网机器传入 wheel。" >&2
  exit 1
fi
printf '%s  %s\n' "$SHA256" "$PART" | sha256sum --check
mv -- "$PART" "wheelhouse/$WHEEL"
)
```

下载成功后执行安装块。会再次校验本地文件；校验失败则停止。
显式固定 NumPy 1.26.4，避免 EvalScope 的依赖解析将其升级到 2.x。

```bash
(
set -euo pipefail
WHEEL=wheelhouse/pyarrow-25.0.1-cp311-cp311-manylinux_2_28_aarch64.whl
SHA256=880523be3d29efcf83d3998835d206118ccf35e3871dbd2fb60408cf6b007a80
printf '%s  %s\n' "$SHA256" "$WHEEL" | sha256sum --check
python -m pip install --no-index --no-deps "$WHEEL"

python -m pip install --timeout 120 --retries 5 \
  -r tools/tests/requirements-evalscope.txt \
  "numpy==1.26.4" "pyarrow==25.0.1"

python - <<'PY'
from importlib.metadata import version
import numpy
import pyarrow
import datasets
from evalscope.config import TaskConfig

for package in ("evalscope", "numpy", "pyarrow", "datasets"):
    print(f"{package}=={version(package)}")
PY
python -m pip check
)
```

EvalScope 版本应为 `1.12.0`。也可以在独立虚拟环境或能够访问推理服务的其他机器上安装。
独立客户端支持 Python 3.10+；上面的 NumPy 1.26.4 固定值用于当前 Python 3.11 推理环境，
不要直接套用于 Python 3.13+ 客户端。
离线机器需要提前准备对应 Python/操作系统的依赖安装包。
脚本不会自动安装依赖；已安装的 EvalScope 版本必须与固定版本一致。

依赖文件同时限制 `pyarrow<26`，兼容仍需 NumPy 1.x 的 Ascend 环境。
PyArrow 26 在导入时要求 NumPy 2；仅检查包版本或运行 `pip check`
不一定能发现这一运行时限制，因此上面也实际导入数据集和 EvalScope。

如果已有环境报 `pyarrow requires NumPy 2.0 or newer, found 1.26.4`，
使用上述已校验的本地 wheel 替换 PyArrow，保留 NumPy 1.26.4。
单包安装的 `--no-deps` 仅替换 PyArrow；后续 EvalScope 安装仍执行依赖解析。
[PyArrow 25.0.1](https://github.com/apache/arrow/blob/apache-arrow-25.0.1/docs/source/python/install.rst)
支持 NumPy 1.x，且有 Python 3.11 Linux aarch64 wheel；
[PyArrow 26 的导入检查](https://github.com/apache/arrow/blob/apache-arrow-26.0.0/python/pyarrow/lib.pyx)
要求 NumPy 2。无需重新下载离线数据或重新构建 GS32 算子。
若 `pip check` 仍报告其他包冲突，应按对应包的约束处理，不要为消除本条错误直接升级 NumPy。

### 下载中断或哈希不一致

下载中途出现 `ssl.SSLError: [SYS] unknown error` 表示 HTTPS/TLS 读取失败，
发生在安装之前；该信息不足以区分远端连接、代理、网络或本机 TLS 栈的问题。
这不是 `CERTIFICATE_VERIFY_FAILED`，不要通过 `--trusted-host` 或 `curl -k` 关闭证书校验。
增加 pip 的 `--timeout` 不能修复所有 TLS 错误，`--retries` 也不保证恢复中途读失败。
pip 25.2 才默认启用下载续传；本节用独立下载避免必须先升级当前 pip。
参见 [pip 25.2 变更](https://pip.pypa.io/en/stable/news/#v25-2)
和 [curl 续传参数](https://curl.se/docs/manpage.html#--continue-at)。

`requirements-evalscope.txt` 没有写入 wheel 哈希。pip 也会校验下载 URL 中的 `#sha256=...`，
所以错误中的 “requirements file” 不代表应该修改仓库依赖文件。
本次 Python 3.11 / Linux aarch64 wheel 的官方 SHA256 与日志中的 Expected 一致：
`880523be3d29efcf83d3998835d206118ccf35e3871dbd2fb60408cf6b007a80`。
已核对 [PyPI 发布元数据](https://pypi.org/pypi/pyarrow/25.0.1/json)；
校验机制见 [pip 文档](https://pip.pypa.io/en/stable/topics/secure-installs/#using-hashes-from-pypi-or-other-index-servers)。
这说明取得的文件不完整或内容不一致，不能仅据此认定被篡改，也不要将 Got 值当作新的正确哈希。

若 `.part` 文件下载完成但哈希仍不一致，不要继续使用或续传该文件；换一个下载目录重新取得完整文件，
或从可联网机器传入已校验的 wheel。传入后执行本节的安装块，会在内网服务器再次校验。
上述流程仅处理 PyArrow 文件传输；其他 EvalScope 依赖仍需可用的包源或相应离线安装包。

### PyArrow 已安装，但下载 LiteLLM 时发生 SSL 错误

若日志显示 PyArrow 已安装，而 `litellm-1.109.1` 在 `29.0/40.4 MB` 处出现
`ssl.SSLError: [SYS] unknown error`，本次失败是 LiteLLM wheel 的 HTTPS 读取中断。
日志尚未报告依赖解析冲突或编译错误；root 用户警告也不是中断原因。
`set -e` 会在 pip 返回失败后退出，因此后面的导入检查和 `pip check` 尚未执行。

无需重装 PyArrow。下面下载本次失败的 Linux aarch64 wheel，按
[PyPI 1.109.1 元数据](https://pypi.org/pypi/litellm/1.109.1/json)校验，再与 EvalScope 一起解析依赖安装。
本地 wheel 显式固定本轮 LiteLLM 版本；这不是跳过依赖的 `--no-deps` 安装。
如果官方地址不可达，可将 `BASE_URL` 的域名改为 `repo.huaweicloud.com/repository/pypi`，保留 `/packages/...` 路径和 SHA256；
也可在联网机器下载校验后，将完整 wheel 传入同名 `wheelhouse/` 路径，再执行此块。

```bash
(
set -euo pipefail
mkdir -p wheelhouse
WHEEL=wheelhouse/litellm-1.109.1-cp310-abi3-manylinux_2_28_aarch64.whl
BASE_URL=https://files.pythonhosted.org/packages/af/20/d305f1243712131a79c7f069cdaad8be9f5a3746f09440576933ec55b6a9
SHA256=1dcf31166d385e6eaaef7f5840ba88c4eac319d1aa2d3ec2787de981e07fcf11

if [ ! -f "$WHEEL" ] || ! printf '%s  %s\n' "$SHA256" "$WHEEL" | sha256sum --check --status; then
  for attempt in {1..10}; do
    if curl --fail --location --continue-at - --connect-timeout 30 \
      --speed-limit 1024 --speed-time 120 \
      --output "${WHEEL}.part" "${BASE_URL}/${WHEEL##*/}"; then
      break
    fi
    echo "下载中断（第 ${attempt} 次），保留 .part 文件以便续传。" >&2
    sleep 3
  done
  printf '%s  %s\n' "$SHA256" "${WHEEL}.part" | sha256sum --check
  mv -- "${WHEEL}.part" "$WHEEL"
fi
printf '%s  %s\n' "$SHA256" "$WHEEL" | sha256sum --check

python -m pip install --timeout 120 --retries 5 \
  -r tools/tests/requirements-evalscope.txt \
  "numpy==1.26.4" "pyarrow==25.0.1" "$WHEEL"

python - <<'PY'
from importlib.metadata import version
import numpy
import pyarrow
import datasets
from evalscope.config import TaskConfig

for package in ("evalscope", "numpy", "pyarrow", "datasets", "litellm"):
    print(f"{package}=={version(package)}")
PY
python -m pip check
)
```

已完成且校验通过的 wheel 会复用；未完成的 `.part` 可跨命令重跑续传，但无法接续 pip 临时目录中先前的 29 MB。
若 `.part` 哈希不一致，换一个下载目录重新取得文件，不要改 SHA256 或关闭 TLS 校验。
其他缺失依赖仍由 pip 下载；如果继续在其他包下载中断，应在同平台联网环境准备完整依赖包后离线安装，
而不是反复重装已成功的 PyArrow。已安装版本能否满足全部依赖，仍以完整安装和实际导入检查为准。

`--retries` 控制建立连接的重试次数，不等同于所有中途读取异常都能恢复。
新版 pip 的续传支持有帮助，但不能保证恢复本日志中的 SSL 异常；例如
[pip 25.3 下载实现](https://github.com/pypa/pip/blob/25.3/src/pip/_internal/network/download.py)
对读取超时提供恢复处理，并未在该处捕获一般 `SSLError`。因此不将升级 pip 作为本问题的确定修复。
如果安装和导入均成功、仅最后的 `pip check` 返回非零，应另看具体包冲突；它检查整个环境，和本次 TLS 下载失败是不同问题。

## τ-bench 任务环境

先完成本页 EvalScope 安装，再在评测客户端安装固定提交的 τ-bench；该包包含任务、规则、数据库和工具代码。
无需重新下载 GPQA/AIME25 离线包，τ-bench 单独运行也不需要 `--offline-data-dir`。

```bash
python -m pip install --timeout 120 --retries 5 \
  -r tools/tests/requirements-evalscope.txt \
  -r tools/tests/requirements-tau-bench.txt \
  "numpy==1.26.4" "pyarrow==25.0.1"
```

内网不能访问 GitHub 时，在联网 Linux 机器将固定版本打成 wheel，复制到内网安装。
这里的 `--no-deps` 只用于制作 τ-bench 自身 wheel；安装时仍由 pip 解析依赖。全离线环境还需提前准备匹配平台的依赖 wheel。

```bash
# 联网机器：生成可携带的任务环境包（无需 NPU）
python -m pip wheel --no-deps -w wheelhouse -r tools/tests/requirements-tau-bench.txt

# 内网：复制 wheelhouse/tau_bench-0.1.0-py3-none-any.whl 后安装
python -m pip install --timeout 120 --retries 5 \
  wheelhouse/tau_bench-0.1.0-py3-none-any.whl \
  -r tools/tests/requirements-evalscope.txt \
  "numpy==1.26.4" "pyarrow==25.0.1"
```

## 安装后

按 [VQ2A8 服务启动](vq2a8_accuracy.md#指定-npu-卡并启动精度评测服务)或 [baseline 精度评测](baseline_accuracy.md)继续执行。
τ-bench 还需准备固定的 baseline 用户模拟服务，见[交互评测](vq2a8_accuracy.md#τ-bench-交互评测)。
