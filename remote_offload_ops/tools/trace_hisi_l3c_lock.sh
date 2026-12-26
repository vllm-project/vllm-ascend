#!/usr/bin/env bash
# 用法：sudo bash tools/trace_hisi_l3c_lock.sh
# 在另一终端运行绑核后的 L3 mmap 测试，完成后 Ctrl-C 停止探针。
# 无需模块 BTF；只读取驱动字段，不修改寄存器、锁定策略或内存。
# 偏移来自 hisi_l3c.md（399d132af）的实际 do_lock 反汇编。
# 兼容 bpftrace 0.19.1：kprobe/kretprobe 仅指定函数名，不带模块限定。
set -euo pipefail

if [[ "$(uname -r)" != "6.6.0-159.4.13.167.oe2403sp4.aarch64" ]]; then
  echo "内核版本不匹配，请先重新核对 do_lock 反汇编中的字段偏移。" >&2
  exit 1
fi
if [[ "$(modinfo -F srcversion hisi_soc_l3c)" != "73DC26D554B9B5EDD84CDE3" ]]; then
  echo "L3C 模块版本不匹配，请先重新核对字段偏移。" >&2
  exit 1
fi
command -v bpftrace >/dev/null

exec bpftrace -e '
BEGIN
{
    printf("L3_LOCK_TRACE_READY: 在另一终端运行 L3 mmap 测试；大小单位为字节。\n");
}

kprobe:hisi_soc_l3c_do_lock
{
    $p = (uint64)arg0;
    $pa = (uint64)arg1;
    $size = (uint64)arg2;

    $max = *(uint64 *)($p + 1064);
    $min = *(uint64 *)($p + 1072);
    $used = *(uint64 *)($p + 1080);
    $num = *(int32 *)($p + 1088);

    printf("ENTER tid=%d cpu=%d instance=0x%lx pa=0x%lx bytes=%lu\n",
           tid, cpu, $p, $pa, $size);
    printf("  min=%lu max=%lu locked=%lu max_regions=%d\n",
           $min, $max, $used, $num);

    if ($size > 0) {
        printf("  alignment_bad=%d below_min=%d over_capacity=%d\n",
               $num == 1 && $pa % $size != 0,
               $size < $min,
               $size > $max - $used);
    }
}

kretprobe:hisi_soc_l3c_do_lock
{
    printf("RETURN tid=%d ret=%d\n", tid, (int32)retval);
}
'
