#!/usr/bin/env bash
# 读取正在使用的 L3C 模块文件，供无模块 BTF 的环境定位 EINVAL。
# 不加载/卸载驱动，不执行 mmap/ioctl，不修改系统配置；仅写独立临时目录。
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
  echo "请在运行 hisi_soc_l3c 的 Linux 服务器上执行。" >&2
  exit 1
fi
command -v modinfo >/dev/null
command -v objdump >/dev/null

L3_MODULE=$(modinfo -n hisi_soc_l3c)
if [[ ! -f "$L3_MODULE" ]]; then
  echo "模块文件不可读或驱动内建于内核：$L3_MODULE" >&2
  exit 1
fi
L3_DIAG_DIR=$(mktemp -d "${TMPDIR:-/tmp}/hisi-l3c-diag.XXXXXX")
printf 'module=%s\noutput=%s\n' "$L3_MODULE" "$L3_DIAG_DIR"

{
  uname -a
  modinfo hisi_soc_l3c
} > "$L3_DIAG_DIR/module.txt"

case "$L3_MODULE" in
  *.ko.xz)  xz -dc "$L3_MODULE" > "$L3_DIAG_DIR/driver.ko" ;;
  *.ko.zst) zstd -dc "$L3_MODULE" > "$L3_DIAG_DIR/driver.ko" ;;
  *.ko.gz)  gzip -dc "$L3_MODULE" > "$L3_DIAG_DIR/driver.ko" ;;
  *.ko)     cp "$L3_MODULE" "$L3_DIAG_DIR/driver.ko" ;;
  *) echo "不支持的模块文件格式：$L3_MODULE" >&2; exit 1 ;;
esac

LC_ALL=C objdump -dr --disassemble=hisi_soc_l3c_do_lock \
  "$L3_DIAG_DIR/driver.ko" > "$L3_DIAG_DIR/do_lock.asm"
if ! awk '/<hisi_soc_l3c_do_lock>:/ {found=1} END {exit !found}' "$L3_DIAG_DIR/do_lock.asm"; then
  echo "未找到 do_lock 函数反汇编，请提供 module.txt 和 do_lock.asm。" >&2
  exit 1
fi

printf 'L3_DISASSEMBLY_OK\n请回传：\n  %s/do_lock.asm\n  %s/module.txt\n' \
  "$L3_DIAG_DIR" "$L3_DIAG_DIR"
